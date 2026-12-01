import json
import logging
import os
from typing import Dict, Any

from langchain_core.prompts import ChatPromptTemplate

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.prompts.loader import prompt_loader

logger = logging.getLogger(__name__)


class ValidatorNode(BaseAgentNode):
    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    def validate(self, state: AgentState) -> Dict[str, Any]:
        if not state["qa_answer"]:
            step_id = len(state["execution_history"]) + 1
            new_step = self._create_step("Validator", "failed", {}, {"error": "没有可验证的回答"}, step_id)
            return {
                "validation_result": {
                    "is_valid": False,
                    "confidence_score": 0.0,
                    "issues": ["QAAgent未能生成回答"],
                    "corrected_answer": None,
                    "needs_correction": False
                },
                "execution_history": state["execution_history"] + [new_step]
            }

        input_data = {
            "query": state["user_query"],
            "answer": state["qa_answer"]["content"]
        }
        step_id = len(state["execution_history"]) + 1

        # ===== 快速预检查：答案看起来充分就直接跳过 LLM 校验 =====
        answer_text = state["qa_answer"]["content"] or ""
        trigger_threshold = float(os.getenv('VALIDATION_TRIGGER_CONFIDENCE', '0.70'))
        quick_pass = self._quick_validation(answer_text)

        if quick_pass and trigger_threshold < 1.0:
            # 快速通过 → 不调 LLM，直接返回有效结果
            logger.info(f"[Validator] 快速预检查通过（{len(answer_text)}字符），跳过 LLM 校验")
            validation_result = {
                "is_valid": True,
                "confidence_score": 0.85,
                "issues": [],
                "corrected_answer": None,
                "needs_correction": False,
                "skipped": True  # 标记为跳过，前端/日志可识别
            }
            new_step = self._create_step("Validator", "completed(quick)", input_data,
                                         {"skipped": True, "reason": "quick_pass"}, step_id)
            return {
                "validation_result": validation_result,
                "current_step": state["current_step"] + 1,
                "requires_human_review": False,
                "execution_history": state["execution_history"] + [new_step]
            }

        logger.info(f"[Validator] 答案可疑或触发校验，进入 LLM 深度校验")

        if state["retrieval_result"] and state["retrieval_result"].get("chunks"):
            # chunks 是 List[DocumentChunk] 对象，用属性访问
            context = "\n\n".join([f"[来源: {c.source if hasattr(c,'source') else c.get('source','?')}] {c.content if hasattr(c,'content') else c.get('content','')}"
                                  for c in state["retrieval_result"]["chunks"]])
        else:
            context = "暂无相关文档"

        # Validator 用更短的上下文（只做"有没有依据"的判断，不需要全部文档）
        _max_ctx_v = int(os.getenv('MAX_CONTEXT_CHARS', '3000')) // 2
        if len(context) > _max_ctx_v:
            context = context[:_max_ctx_v] + "\n\n...（参考文档已截断）"

        input_data["context"] = context

        try:
            logger.info(f"[Validator] 开始验证回答，查询: {state['user_query'][:80]}...")
            
            system_prompt, human_prompt = prompt_loader.get_prompt_pair("validator", "validation")
            
            # ========== 预格式化占位符 ==========
            formatted_human_prompt = human_prompt.format(
                query=state["user_query"],
                answer=state["qa_answer"]["content"],
                context=context
            )
            
            prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", formatted_human_prompt)])
            chain = prompt | self.llm
            response = chain.invoke({})

            try:
                result = json.loads(response.content)
                logger.info(f"[Validator] JSON 解析成功，验证结果: 有效={result.get('is_valid', True)}, 置信度={result.get('confidence_score', 0.8):.2f}")
            except json.JSONDecodeError:
                result = {
                    "is_valid": True,
                    "confidence_score": 0.8,
                    "issues": [],
                    "corrected_answer": None
                }
                logger.warning(f"[Validator] JSON 解析失败，使用默认验证结果")

            # ValidationResult 现在是 TypedDict，直接返回字典
            threshold = float(os.getenv('VALIDATION_CONFIDENCE_THRESHOLD', '0.80'))
            validation_result = {
                "is_valid": result.get("is_valid", True),
                "confidence_score": result.get("confidence_score", 0.8),
                "issues": result.get("issues", []),
                "corrected_answer": result.get("corrected_answer")
            }
            # 决定是否需要进入纠错流程（工作流条件边依赖此字段）
            validation_result["needs_correction"] = (
                not validation_result["is_valid"]
                or validation_result["confidence_score"] < threshold
                or bool(validation_result["issues"])
            )

            requires_review = validation_result["confidence_score"] < threshold
            if validation_result["needs_correction"]:
                logger.info(
                    f"[Validator] 需要纠错，有效={validation_result['is_valid']}, "
                    f"置信度={validation_result['confidence_score']:.2f}, "
                    f"问题数={len(validation_result['issues'])}"
                )
            else:
                logger.info(f"[Validator] 验证通过，置信度 {validation_result['confidence_score']:.2f} >= 阈值 {threshold:.2f}")

            new_step = self._create_step("Validator", "completed", input_data, result, step_id)

            return {
                "validation_result": validation_result,
                "current_step": state["current_step"] + 1,
                "requires_human_review": requires_review,
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            logger.error(f"[Validator] 验证异常: {e}", exc_info=True)
            new_step = self._create_step("Validator", "failed", input_data, {"error": str(e)}, step_id)
            return {
                "execution_history": state["execution_history"] + [new_step]
            }

    @staticmethod
    def _quick_validation(answer: str) -> bool:
        """零成本启发式快速校验：答案看起来充分就返回 True，触发跳过 LLM。

        返回 False 不代表答案一定错误，只是不足以信任，交给 LLM 深度分析。
        """
        if not answer or len(answer.strip()) < 100:
            return False

        # 明显拒答 → 需要 LLM 仔细看
        negative_patterns = (
            "无法回答", "无法提供", "无法确定", "无法知道", "不知道",
            "没有相关", "未找到相关", "没有找到", "暂无相关",
            "根据提供的文档", "文档中未提及", "文档中没有",
        )
        answer_lower = answer.lower()
        hits = sum(1 for p in negative_patterns if p in answer)
        if hits >= 2:
            return False  # 命中两个以上拒答词 → 大概率答偏了

        # 太短或结构简单 → 也交给 LLM
        if len(answer) < 200 and hits >= 1:
            return False

        return True
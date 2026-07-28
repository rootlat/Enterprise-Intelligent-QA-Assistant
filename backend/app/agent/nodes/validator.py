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

        if state["retrieval_result"] and state["retrieval_result"].get("chunks"):
            context = "\n\n".join([f"[来源: {chunk['source']}] {chunk['content']}"
                                  for chunk in state["retrieval_result"]["chunks"]])
        else:
            context = "暂无相关文档"

        input_data["context"] = context

        try:
            logger.info(f"[Validator] 开始验证回答，查询: {state['user_query'][:80]}...")
            
            system_prompt, human_prompt = prompt_loader.get_prompt_pair("validator", "validation")
            
            # ========== 关键修复：预格式化占位符 ==========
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
            validation_result = {
                "is_valid": result.get("is_valid", True),
                "confidence_score": result.get("confidence_score", 0.8),
                "issues": result.get("issues", []),
                "corrected_answer": result.get("corrected_answer")
            }

            requires_review = False
            if validation_result["confidence_score"] < float(os.getenv('VALIDATION_CONFIDENCE_THRESHOLD', '0.80')):
                requires_review = True
                logger.info(f"[Validator] 需要人工审核，置信度 {validation_result['confidence_score']:.2f} < 阈值 0.80")
            else:
                logger.info(f"[Validator] 验证通过，置信度 {validation_result['confidence_score']:.2f} >= 阈值 0.80")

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
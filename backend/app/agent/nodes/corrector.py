import json
import logging
from typing import Dict, Any

from langchain_core.prompts import ChatPromptTemplate

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.prompts.loader import prompt_loader

logger = logging.getLogger(__name__)


class CorrectorNode(BaseAgentNode):
    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    async def correct_answer(self, state: AgentState) -> Dict[str, Any]:
        if not state["qa_answer"] or not state["validation_result"]:
            step_id = len(state["execution_history"]) + 1
            new_step = self._create_step("Corrector", "failed", {}, {"error": "缺少回答或验证结果"}, step_id)
            return {
                "correction_attempts": state.get("correction_attempts", 0) + 1,
                "execution_history": state["execution_history"] + [new_step]
            }

        input_data = {
            "query": state["user_query"],
            "original_answer": state["qa_answer"]["content"],
            "issues": state["validation_result"]["issues"],
            "corrected_answer": state["validation_result"].get("corrected_answer") or ""
        }
        step_id = len(state["execution_history"]) + 1

        if state["retrieval_result"] and state["retrieval_result"].get("chunks"):
            # chunks 是 List[DocumentChunk] 对象，用属性访问
            context = "\n\n".join([f"[来源: {c.source if hasattr(c,'source') else c.get('source','?')}] {c.content if hasattr(c,'content') else c.get('content','')}"
                                  for c in state["retrieval_result"]["chunks"]])
        else:
            context = "暂无相关文档"

        # Corrector 也用较短上下文（纠错只看问题段落，不需要全量）
        _max_ctx_c = int(os.getenv('MAX_CONTEXT_CHARS', '3000')) // 2
        if len(context) > _max_ctx_c:
            context = context[:_max_ctx_c] + "\n\n...（参考文档已截断）"

        input_data["context"] = context

        try:
            system_prompt, human_prompt = prompt_loader.get_prompt_pair("corrector", "correction")
            
            # ========== 预格式化占位符 ==========
            formatted_human_prompt = human_prompt.format(
                query=state["user_query"],
                original_answer=state["qa_answer"]["content"],
                issues=str(state["validation_result"]["issues"]),
                corrected_answer=state["validation_result"].get("corrected_answer") or "",
                context=context
            )
            
            prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", formatted_human_prompt)])
            chain = prompt | self.llm
            response = await chain.ainvoke({})

            try:
                result = json.loads(response.content)
            except json.JSONDecodeError:
                result = {
                    "content": response.content,
                    "confidence": 0.85,
                    "sources": [],
                    "reasoning": "修正后生成回答"
                }

            corrected_qa_answer = {
                "content": result.get("content", ""),
                "confidence": result.get("confidence", 0.85),
                "sources": result.get("sources", []),
                "reasoning": result.get("reasoning", "")
            }

            new_step = self._create_step("Corrector", "completed", input_data, result, step_id)

            return {
                "qa_answer": corrected_qa_answer,
                "current_step": state["current_step"] + 1,
                "correction_attempts": state.get("correction_attempts", 0) + 1,
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            new_step = self._create_step("Corrector", "failed", input_data, {"error": str(e)}, step_id)
            return {
                "correction_attempts": state.get("correction_attempts", 0) + 1,
                "execution_history": state["execution_history"] + [new_step]
            }
from typing import Dict, Any

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.utils.logger import logger


class SynthesizerNode(BaseAgentNode):
    """最终合成节点 - 从各路径汇聚结果，生成最终响应"""

    def __init__(self, llm=None):
        super().__init__()
        self.llm = llm

    def final_synthesis(self, state: AgentState) -> Dict[str, Any]:
        """
        检查 state 中已有的 final_response（来自 tool_synthesizer 或 supervisor 的结果整合），
        如果已有则直接返回，否则从 qa_answer 等字段中提取生成。
        """
        # 如果 tool_synthesizer 已经生成了 final_response，直接使用
        if state.get("tool_synthesized_answer"):
            return {
                "final_response": state["tool_synthesized_answer"],
                "requires_human_review": state.get("requires_human_review", False),
            }

        # 如果已有 final_response（来自 supervisor 的结果整合），直接使用
        if state.get("final_response"):
            return {
                "final_response": state["final_response"],
                "requires_human_review": state.get("requires_human_review", False),
            }

        # 从 qa_answer 中提取（retrieval 路径）
        qa_answer = state.get("qa_answer")
        if qa_answer:
            if isinstance(qa_answer, dict):
                final_response = qa_answer.get("content", qa_answer.get("answer", ""))
            else:
                final_response = str(qa_answer)
            return {
                "final_response": final_response,
                "requires_human_review": False,
            }

        # 兜底：无法生成回答
        return {
            "final_response": "抱歉，无法生成回答。请稍后重试或换个问题描述。",
            "requires_human_review": False,
        }

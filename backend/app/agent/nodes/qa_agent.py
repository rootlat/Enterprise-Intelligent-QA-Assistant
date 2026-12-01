import json
import os
import logging
from typing import Dict, Any, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.prompts.loader import prompt_loader

logger = logging.getLogger(__name__)


class QAAgentNode(BaseAgentNode):
    def __init__(self, llm, complex_llm=None):
        super().__init__()
        self.llm = llm
        self.complex_llm = complex_llm

    def _select_llm(self, state: AgentState):
        if state.get("task_type") == "complex" and self.complex_llm is not None:
            return self.complex_llm
        return self.llm

    async def generate_answer(self, state: AgentState) -> Dict[str, Any]:
        input_data = {"query": state["user_query"]}
        step_id = len(state["execution_history"]) + 1

        if state["retrieval_result"] and state["retrieval_result"].get("chunks"):
            # chunks 是 List[DocumentChunk] 对象，用属性访问
            def _src(c):
                return c.source if hasattr(c, 'source') else c.get('source', 'unknown')
            def _content(c):
                return c.content if hasattr(c, 'content') else c.get('content', '')
            context = "\n\n".join([f"[来源: {_src(chunk)}] {_content(chunk)}"
                                  for chunk in state["retrieval_result"]["chunks"]])
        else:
            context = "暂无相关文档"

        # Context 硬截断：避免 prompt 膨胀拖慢 LLM 首字等待
        _max_ctx = int(os.getenv('MAX_CONTEXT_CHARS', '3000'))
        if len(context) > _max_ctx:
            context = context[:_max_ctx] + "\n\n...（参考文档已截断）"

        input_data["context"] = context

        chat_messages: List[Dict[str, str]] = []
        # 寒暄/身份类回答不需要历史上下文；带上历史反而容易被上一轮内容带偏
        if state.get("task_type") != "chat" and state.get("messages"):
            for msg in state["messages"]:
                if isinstance(msg, HumanMessage):
                    chat_messages.append({"role": "user", "content": msg.content})
                elif isinstance(msg, AIMessage):
                    chat_messages.append({"role": "assistant", "content": msg.content})
                elif isinstance(msg, SystemMessage):
                    chat_messages.append({"role": "system", "content": msg.content})

        input_data["history"] = chat_messages

        try:
            logger.info(f"[QAAgent] 开始生成回答，查询: {state['user_query'][:80]}...")
            logger.info(f"[QAAgent] 上下文长度: {len(context)} 字符，对话历史: {len(chat_messages)} 条")

            system_prompt, human_prompt = prompt_loader.get_prompt_pair("qa_agent", "answer_generation")

            # 将 Supervisor 拆解的子任务作为补充提示（可为空）
            subtasks = state.get("task_subtasks") or []
            subtasks_hint = "\n".join(f"- {s}" for s in subtasks) if subtasks else "（无）"

            # ========== 预格式化 human prompt 中的占位符 ==========
            formatted_human_prompt = human_prompt.format(
                query=state["user_query"],
                context=context,
                subtasks=subtasks_hint
            )

            messages = [("system", system_prompt)]
            for msg in chat_messages[:-1]:
                messages.append((msg["role"], msg["content"]))
            messages.append(("human", formatted_human_prompt))

            prompt = ChatPromptTemplate.from_messages(messages)
            selected_llm = self._select_llm(state)
            chain = prompt | selected_llm
            # async ainvoke：LangGraph 在 async 上下文中会正确把 LLM 的 stream 事件抛给 astream_events，
            # 这样前端能实时收到 token，而不是等整个同步块返回
            response = await chain.ainvoke({})

            # 直接使用 LLM 原始输出作为回答内容（不再要求 JSON 格式）
            answer_text = response.content
            logger.info(f"[QAAgent] 回答生成完成，长度: {len(answer_text)} 字符")

            qa_answer = {
                "content": answer_text,
                "confidence": 0.8,
                "sources": [],
                "reasoning": "基于参考文档生成"
            }

            new_step = self._create_step("QAAgent", "completed", input_data, {"content": answer_text}, step_id)

            return {
                "qa_answer": qa_answer,
                "current_step": state["current_step"] + 1,
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            logger.error(f"[QAAgent] generate_answer 异常: {e}")
            new_step = self._create_step("QAAgent", "failed", input_data, {"error": str(e)}, step_id)
            return {
                "execution_history": state["execution_history"] + [new_step]
            }

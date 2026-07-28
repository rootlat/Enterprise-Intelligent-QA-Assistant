import json
import logging
from typing import Dict, Any, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.prompts.loader import prompt_loader

logger = logging.getLogger(__name__)


class QAAgentNode(BaseAgentNode):
    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    def generate_answer(self, state: AgentState) -> Dict[str, Any]:
        input_data = {"query": state["user_query"]}
        step_id = len(state["execution_history"]) + 1

        if state["retrieval_result"] and state["retrieval_result"].get("chunks"):
            context = "\n\n".join([f"[来源: {chunk['source']}] {chunk['content']}"
                                  for chunk in state["retrieval_result"]["chunks"]])
        else:
            context = "暂无相关文档"

        input_data["context"] = context

        chat_messages: List[Dict[str, str]] = []
        if state.get("messages"):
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

            # ========== 关键修复：预格式化 human prompt 中的占位符 ==========
            formatted_human_prompt = human_prompt.format(query=state["user_query"], context=context)

            messages = [("system", system_prompt)]
            for msg in chat_messages[:-1]:
                messages.append((msg["role"], msg["content"]))
            messages.append(("human", formatted_human_prompt))

            prompt = ChatPromptTemplate.from_messages(messages)
            chain = prompt | self.llm
            response = chain.invoke({})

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
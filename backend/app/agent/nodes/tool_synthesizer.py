import json
from typing import Dict, Any, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.prompts.loader import prompt_loader
from app.utils.logger import logger


class ToolSynthesizeNode(BaseAgentNode):
    """工具结果合成节点 - 将工具返回的原始数据转化为自然语言回答"""

    def __init__(self, llm):
        super().__init__()
        self.llm = llm

    async def synthesize(self, state: AgentState) -> Dict[str, Any]:
        """
        基于工具调用结果生成自然语言回答。
        
        Args:
            state: 当前工作流状态
        
        Returns:
            更新后的状态字典
        """
        input_data = {
            "query": state["user_query"],
            "tool_results": state.get("tool_results", [])
        }
        step_id = len(state["execution_history"]) + 1

        # 获取最近一次工具调用结果
        tool_results = state.get("tool_results", [])
        if not tool_results:
            # 没有工具结果，直接返回提示
            final_response = "工具调用未返回结果，请稍后重试。"
            logger.warning(f"[ToolSynthesizer] 无工具结果，返回默认回复")
            new_step = self._create_step(
                "ToolSynthesizer", "completed", input_data,
                {"final_response": final_response}, step_id
            )
            return {
                "final_response": final_response,
                "tool_synthesized_answer": final_response,
                "execution_history": state["execution_history"] + [new_step]
            }

        # 取最后一次工具调用结果
        last_tool_result = tool_results[-1]
        tool_name = last_tool_result.get("tool_name", "unknown")
        tool_args = last_tool_result.get("arguments", {})
        tool_result = last_tool_result.get("result")
        tool_error = last_tool_result.get("error")

        logger.info(f"[ToolSynthesizer] 开始合成工具结果: {tool_name} with args: {tool_args}")

        # 准备工具结果文本
        if tool_error:
            tool_result_text = f"错误: {tool_error}"
            logger.warning(f"[ToolSynthesizer] 工具调用有错误: {tool_error}")
        else:
            # 格式化结果
            if isinstance(tool_result, (dict, list)):
                tool_result_text = json.dumps(tool_result, ensure_ascii=False, indent=2)
            else:
                tool_result_text = str(tool_result)
            logger.info(f"[ToolSynthesizer] 工具原始结果长度: {len(tool_result_text)} 字符")

        # 格式化参数
        if isinstance(tool_args, dict):
            tool_args_text = json.dumps(tool_args, ensure_ascii=False)
        else:
            tool_args_text = str(tool_args)

        try:
            system_prompt, human_prompt = prompt_loader.get_prompt_pair("supervisor", "tool_synthesis")

            # 构建消息
            messages = [("system", system_prompt)]
            
            # 添加历史对话（如果有）
            if state.get("messages"):
                for msg in state["messages"]:
                    if isinstance(msg, HumanMessage):
                        messages.append(("human", msg.content))
                    elif isinstance(msg, AIMessage):
                        messages.append(("ai", msg.content))
                    elif isinstance(msg, SystemMessage):
                        messages.append(("system", msg.content))

            # 添加工具结果相关的 human prompt
            messages.append(("human", human_prompt))

            prompt = ChatPromptTemplate.from_messages(messages)
            chain = prompt | self.llm
            
            response = await chain.ainvoke({
                "query": state["user_query"],
                "tool_name": tool_name,
                "tool_args": tool_args_text,
                "tool_result": tool_result_text
            })
            
            final_response = response.content
            logger.info(f"[ToolSynthesizer] 合成成功，生成回答长度: {len(final_response)} 字符")

            new_step = self._create_step(
                "ToolSynthesizer", "completed", input_data,
                {"final_response": final_response}, step_id
            )

            return {
                "final_response": final_response,
                "tool_synthesized_answer": final_response,
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            # 如果 LLM 合成失败，直接返回原始工具结果
            logger.error(f"[ToolSynthesizer] LLM 合成异常: {e}", exc_info=True)
            if tool_error:
                final_response = f"工具调用失败: {tool_error}"
            else:
                final_response = f"工具返回结果: {tool_result_text}"
            
            new_step = self._create_step(
                "ToolSynthesizer", "failed", input_data,
                {"error": str(e), "final_response": final_response}, step_id
            )
            return {
                "final_response": final_response,
                "tool_synthesized_answer": final_response,
                "execution_history": state["execution_history"] + [new_step]
            }

import asyncio
from typing import Dict, Any, List, Optional

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.mcp.client import MCPManager
from app.utils.logger import logger


class ToolAgentNode(BaseAgentNode):
    def __init__(self, mcp_manager: Optional[MCPManager] = None):
        super().__init__()
        self.mcp_manager = mcp_manager

    async def call_tool(self, state: AgentState) -> Dict[str, Any]:
        """
        LangGraph 同步节点方法：从 state 中读取 tool_name 和 tool_args，
        然后调用 MCP 工具并返回结果。
        """
        # 从 state 中读取 Supervisor 分类后的工具信息
        tool_name = state.get("tool_name")
        tool_args = state.get("tool_args") or {}

        input_data = {"tool_name": tool_name, "arguments": tool_args}
        step_id = len(state["execution_history"]) + 1

        # 空值防御：检查工具名
        if not tool_name:
            error_msg = "No tool_name provided by Supervisor"
            logger.warning(error_msg)
            new_step = self._create_step("ToolAgent", "failed", input_data, {"error": error_msg}, step_id)
            return {
                "tool_results": state["tool_results"] + [{"tool_name": None, "arguments": {}, "result": None, "error": error_msg}],
                "execution_history": state["execution_history"] + [new_step]
            }

        # 空值防御：检查 MCPManager 是否可用
        if not self.mcp_manager:
            error_msg = "MCP client not initialized, cannot call tools"
            logger.warning(error_msg)
            new_step = self._create_step("ToolAgent", "failed", input_data, {"error": error_msg}, step_id)
            return {
                "tool_results": state["tool_results"] + [{"tool_name": tool_name, "arguments": tool_args, "result": None, "error": error_msg}],
                "execution_history": state["execution_history"] + [new_step]
            }

        # 检查工具是否存在
        try:
            available_tools = self.mcp_manager.get_tools()
            tool_dict = {t.name: t for t in available_tools}  # 创建工具字典便于查找
            if tool_name not in tool_dict:
                error_msg = f"Tool '{tool_name}' not found. Available: {', '.join(tool_dict.keys())}"
                logger.warning(error_msg)
                new_step = self._create_step("ToolAgent", "failed", input_data, {"error": error_msg}, step_id)
                return {
                    "tool_results": state["tool_results"] + [{"tool_name": tool_name, "arguments": tool_args, "result": None, "error": error_msg}],
                    "execution_history": state["execution_history"] + [new_step]
                }
        except Exception as e:
            logger.warning(f"Failed to get tool list: {e}")
            error_msg = f"Failed to get tool list: {e}"
            new_step = self._create_step("ToolAgent", "failed", input_data, {"error": error_msg}, step_id)
            return {
                "tool_results": state["tool_results"] + [{"tool_name": tool_name, "arguments": tool_args, "result": None, "error": error_msg}],
                "execution_history": state["execution_history"] + [new_step]
            }

        # 获取工具对象并调用（将 async 调用适配为同步）
        try:
            tool = tool_dict[tool_name]
            result = await tool.ainvoke(tool_args)
            
            # 截断过大的结果（防止 token 超限）
            result_str = str(result)
            if len(result_str) > 4000:
                result_str = result_str[:4000] + "... (result truncated)"
                result = result_str
            
            tool_result = {
                "tool_name": tool_name,
                "arguments": tool_args,
                "result": result,
                "error": None
            }

            # 只输出调用了哪个工具，原始结果仅记录到 debug
            logger.info(f"[ToolAgent] 调用工具: {tool_name}")
            logger.debug(f"[ToolAgent] 参数: {tool_args} | 结果: {result_str[:200]}...")
            new_step = self._create_step("ToolAgent", "completed", input_data, {"result": result}, step_id)

            return {
                "tool_results": state["tool_results"] + [tool_result],
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            error_msg = f"Tool call failed: {str(e)}"
            logger.error(f"Tool call exception: {error_msg}", exc_info=True)
            new_step = self._create_step("ToolAgent", "failed", input_data, {"error": error_msg}, step_id)
            return {
                "tool_results": state["tool_results"] + [{"tool_name": tool_name, "arguments": tool_args, "result": None, "error": error_msg}],
                "execution_history": state["execution_history"] + [new_step]
            }

    def get_available_tools(self) -> List[str]:
        """获取可用工具名称列表"""
        if self.mcp_manager:
            try:
                tools = self.mcp_manager.get_tools()
                return [t.name for t in tools]
            except Exception as e:
                logger.warning(f"Failed to get tool list: {e}")
        return []

from typing import Dict, Any, Optional, List
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.agent.state import AgentState
from app.agent.nodes.supervisor import SupervisorNode
from app.agent.nodes.retriever import RetrieverNode
from app.agent.nodes.qa_agent import QAAgentNode
from app.agent.nodes.validator import ValidatorNode
from app.agent.nodes.corrector import CorrectorNode
from app.agent.nodes.tool_agent import ToolAgentNode
from app.agent.nodes.tool_synthesizer import ToolSynthesizeNode
from app.agent.nodes.synthesizer import SynthesizerNode
from app.retrieval.index_manager import IndexManager
from app.mcp.client import MCPManager
from app.utils.logger import logger


def create_workflow(llm, index_manager: IndexManager, mcp_manager: Optional[MCPManager] = None) -> StateGraph:
    workflow = StateGraph(AgentState)

    # 构建 tools_json（含参数定义），传递给 Supervisor prompt
    tools_json = "[]"
    if mcp_manager and hasattr(mcp_manager, 'tools') and mcp_manager.tools:
        import json
        tools_info = []
        for tool in mcp_manager.tools:
            tool_info = {
                "name": tool.name if hasattr(tool, 'name') else str(tool),
                "description": tool.description if hasattr(tool, 'description') else "",
                "parameters": {}
            }
            # 提取参数定义（inputSchema 优先）
            if hasattr(tool, 'inputSchema') and tool.inputSchema:
                tool_info["parameters"] = tool.inputSchema.get("properties", {})
            elif hasattr(tool, 'args_schema') and tool.args_schema:
                # args_schema 可能是 dict 或 Pydantic 类
                if isinstance(tool.args_schema, dict):
                    tool_info["parameters"] = tool.args_schema.get("properties", {})
                elif hasattr(tool.args_schema, 'schema'):
                    schema = tool.args_schema.schema()
                    tool_info["parameters"] = schema.get("properties", {})
            tools_info.append(tool_info)
        tools_json = json.dumps(tools_info, ensure_ascii=False, indent=2) if tools_info else "[]"
    
    logger.info(f"Tools JSON for Supervisor (first 500 chars): {tools_json[:500]}")
    logger.info(f"Total tools count: {len(mcp_manager.tools) if mcp_manager and hasattr(mcp_manager, 'tools') else 0}")

    # 创建节点实例
    supervisor_node = SupervisorNode(llm, tools_json)
    retriever_node = RetrieverNode(index_manager)
    qa_agent_node = QAAgentNode(llm)
    validator_node = ValidatorNode(llm)
    corrector_node = CorrectorNode(llm)
    tool_agent_node = ToolAgentNode(mcp_manager)
    tool_synthesizer_node = ToolSynthesizeNode(llm)
    synthesizer_node = SynthesizerNode(llm)

    # 添加节点
    workflow.add_node("supervisor", supervisor_node.route_query)
    workflow.add_node("retriever", retriever_node.retrieve)
    workflow.add_node("qa_agent", qa_agent_node.generate_answer)
    workflow.add_node("validator", validator_node.validate)
    workflow.add_node("corrector", corrector_node.correct_answer)
    workflow.add_node("tool_agent", tool_agent_node.call_tool)
    workflow.add_node("tool_synthesizer", tool_synthesizer_node.synthesize)
    workflow.add_node("synthesizer", synthesizer_node.final_synthesis)

    # 添加边
    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state.get("task_type", "simple"),
        {
            "simple": "retriever",
            "retrieval": "retriever",
            "complex": "retriever",
            "tool": "tool_agent",
        }
    )

    workflow.add_edge("retriever", "qa_agent")
    workflow.add_edge("qa_agent", "validator")
    workflow.add_conditional_edges(
        "validator",
        lambda state: "correct" if (state.get("validation_result") or {}).get("needs_correction", False) else "synth",
        {
            "correct": "corrector",
            "synth": "synthesizer",
        }
    )
    workflow.add_edge("corrector", "synthesizer")
    
    # 工具调用路径
    workflow.add_edge("tool_agent", "tool_synthesizer")
    workflow.add_edge("tool_synthesizer", "synthesizer")

    # 所有路径最终汇聚到 synthesizer
    workflow.add_edge("synthesizer", END)

    # 设置入口点
    workflow.set_entry_point("supervisor")

    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)

    return app


async def execute_workflow(app, user_query: str, thread_id: Optional[str] = None,
                     user_id: Optional[int] = None, is_admin: bool = False,
                     context_messages: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

    langchain_messages = []
    if context_messages:
        for msg in context_messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                langchain_messages.append(HumanMessage(content=content))
            elif role == "assistant":
                langchain_messages.append(AIMessage(content=content))
            elif role == "system":
                langchain_messages.append(SystemMessage(content=content))

    langchain_messages.append(HumanMessage(content=user_query))

    initial_state: AgentState = {
        "messages": langchain_messages,
        "user_query": user_query,
        "task_type": "",
        "task_subtasks": [],
        "current_step": 0,
        "retrieval_result": None,
        "qa_answer": None,
        "validation_result": None,
        "tool_results": [],
        "execution_history": [],
        "final_response": None,
        "requires_human_review": False,
        "user_id": user_id,
        "is_admin": is_admin,
        "correction_attempts": 0,
        "tool_name": None,
        "tool_args": {},
        "tool_synthesized_answer": None
    }

    config = {"configurable": {"thread_id": thread_id or "default_thread"}}

    try:
        result = await app.ainvoke(initial_state, config)
    except Exception as e:
        import traceback
        tb_str = traceback.format_exc()
        logger.error(f"工作流执行失败:\n{tb_str}")
        return {
            "final_response": f"工作流执行失败：{str(e)}",
            "user_query": user_query,
            "task_type": "simple",
            "retrieval_result": None,
            "qa_answer": None,
            "validation_result": None,
            "requires_human_review": False,
            "execution_history": []
        }

    # 确保返回结果中的所有字段都是可序列化的（TypedDict 已经是字典）
    return {
        "final_response": result.get("final_response"),
        "user_query": result.get("user_query", user_query),
        "task_type": result.get("task_type", "simple"),
        "retrieval_result": result.get("retrieval_result"),
        "qa_answer": result.get("qa_answer"),
        "validation_result": result.get("validation_result"),
        "requires_human_review": result.get("requires_human_review", False),
        "execution_history": result.get("execution_history", [])
    }

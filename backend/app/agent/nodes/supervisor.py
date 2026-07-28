import json
import logging
import re
from typing import Dict, Any, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agent.state import AgentState
from app.agent.nodes.base import BaseAgentNode
from app.prompts.loader import prompt_loader

logger = logging.getLogger(__name__)


class SupervisorNode(BaseAgentNode):
    def __init__(self, llm, tool_descriptions: str = ""):
        super().__init__()
        self.llm = llm
        self.tool_descriptions = tool_descriptions or "（无可用工具）"

    def route_query(self, state: AgentState) -> Dict[str, Any]:
        """路由查询到合适的处理节点"""
        classification_result = self.classify_task(state)
        return classification_result

    def classify_task(self, state: AgentState) -> Dict[str, Any]:
        input_data = {"query": state["user_query"]}
        step_id = len(state["execution_history"]) + 1

        # 直接使用顶部导入的 HumanMessage, AIMessage, SystemMessage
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
            system_prompt, human_prompt = prompt_loader.get_prompt_pair("supervisor", "task_classification")

            # 转义 tool_descriptions 中的 {}
            escaped_tool_descriptions = self.tool_descriptions.replace('{', '{{').replace('}', '}}')
            system_prompt = system_prompt.replace("{tools_json}", escaped_tool_descriptions)

            formatted_human_prompt = human_prompt.format(
                query=state["user_query"],
                tools_json=escaped_tool_descriptions
            )

            logger.info(f"[Supervisor] 用户查询: {state['user_query'][:80]}... | 工具数: {self._count_tools()}")
            logger.debug(f"[Supervisor] system_prompt 长度: {len(system_prompt)} chars | human_prompt: {formatted_human_prompt[:200]}")

            # 构建消息列表（直接使用 SystemMessage, HumanMessage, AIMessage）
            messages = [SystemMessage(content=system_prompt)]
            for msg in chat_messages[:-1]:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))
            messages.append(HumanMessage(content=formatted_human_prompt))

            prompt = ChatPromptTemplate.from_messages(messages)
            chain = prompt | self.llm
            response = chain.invoke({})  # 所有变量已预格式化

            logger.debug(f"[Supervisor] LLM 原始响应: {response.content[:500]}...")

            result_content = response.content
            try:
                result = json.loads(result_content)
            except json.JSONDecodeError:
                cleaned = result_content.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.split('\n')
                    if lines[0].startswith('```'):
                        lines = lines[1:]
                    if lines[-1].strip() == '```':
                        lines = lines[:-1]
                    cleaned = '\n'.join(lines)
                    try:
                        result = json.loads(cleaned)
                    except json.JSONDecodeError:
                        result = self._extract_json_fallback(cleaned, result_content)
                else:
                    result = self._extract_json_fallback(cleaned, result_content)

            task_type = result.get("task_type", "simple")
            logger.info(f"[Supervisor] 分类结果: task_type={task_type}, tool_name={result.get('tool_name', 'N/A')}")

            new_step = self._create_step("Supervisor", "completed", input_data, result, step_id)

            return {
                "task_type": task_type,
                "task_subtasks": result.get("subtasks", []),
                "current_step": 1,
                "tool_name": result.get("tool_name"),
                "tool_args": result.get("tool_args", {}),
                "messages": [AIMessage(content=f"任务分类: {task_type}")],
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            logger.error(f"[Supervisor] classify_task 异常: {e}\n{tb_str}")
            new_step = self._create_step("Supervisor", "failed", input_data, {"error": str(e)}, step_id)
            return {
                "task_type": "simple",
                "current_step": 1,
                "execution_history": state["execution_history"] + [new_step]
            }

    def _count_tools(self) -> int:
        """统计可用工具数量"""
        if "[]" in self.tool_descriptions:
            return 0
        try:
            tools = json.loads(self.tool_descriptions)
            return len(tools) if isinstance(tools, list) else 0
        except:
            return 0

    def _extract_json_fallback(self, cleaned: str, original: str) -> Dict[str, Any]:
        """多级 JSON 提取兜底策略"""
        json_pattern = re.compile(r'\{[\s\S]*\}')
        matches = json_pattern.findall(original)
        for match in reversed(matches):
            try:
                return json.loads(match)
            except:
                continue

        key_indicators = ['"task_type"', '"next_agent"', '"tool_name"']
        for indicator in key_indicators:
            start_idx = original.find(indicator)
            if start_idx >= 0:
                partial = original[start_idx:]
                brace_count = 0
                end_idx = -1
                for i, ch in enumerate(partial):
                    if ch == '{':
                        brace_count += 1
                    elif ch == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i + 1
                            break
                if end_idx > 0:
                    try:
                        return json.loads(partial[:end_idx])
                    except:
                        continue

        logger.warning(f"[Supervisor] JSON 解析完全失败，使用兜底默认值。原始响应: {original[:300]}")
        return {"task_type": "simple", "subtasks": []}

    def synthesize_final_response(self, state: AgentState) -> Dict[str, Any]:
        retrieval_result = state["retrieval_result"] if state["retrieval_result"] else {}
        qa_answer = state["qa_answer"] if state["qa_answer"] else {}
        validation_result = state["validation_result"] if state["validation_result"] else {}

        input_data = {
            "query": state["user_query"],
            "retrieval_result": retrieval_result,
            "qa_answer": qa_answer,
            "validation_result": validation_result
        }
        step_id = len(state["execution_history"]) + 1

        try:
            system_prompt, human_prompt = prompt_loader.get_prompt_pair("supervisor", "result_synthesis")
            formatted_human = human_prompt.format(**input_data)

            prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", formatted_human)])
            chain = prompt | self.llm
            response = chain.invoke({})
            final_response = response.content

            requires_review = False
            if state["validation_result"] and not state["validation_result"].get("is_valid", True):
                requires_review = True

            new_step = self._create_step("Supervisor", "completed", input_data,
                                         {"final_response": final_response}, step_id)

            return {
                "final_response": final_response,
                "requires_human_review": requires_review,
                "execution_history": state["execution_history"] + [new_step]
            }
        except Exception as e:
            error_message = str(e)[:500]
            if "Free quota exhausted" in error_message:
                final_response = f"无法生成最终回答：LLM API 配额已用尽。请检查 API 配置或充值。错误详情：{error_message}"
            else:
                final_response = f"生成最终回答时出错：{error_message}"

            new_step = self._create_step("Supervisor", "failed", input_data,
                                         {"error": error_message}, step_id)

            return {
                "final_response": final_response,
                "requires_human_review": False,
                "execution_history": state["execution_history"] + [new_step]
            }
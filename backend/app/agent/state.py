from typing import List, Dict, Any, Optional, TypedDict, Annotated
from datetime import datetime
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages


class DocumentChunk:
    content: str
    source: str
    score: float
    metadata: Dict[str, Any]

    def __init__(self, content: str, source: str, score: float, metadata: Optional[Dict[str, Any]] = None):
        self.content = content
        self.source = source
        self.score = score
        self.metadata = metadata or {}


class RetrievalResult(TypedDict):
    chunks: List[Dict[str, Any]]
    total_count: int
    query: str


class QAAnswer(TypedDict):
    content: str
    confidence: float
    sources: List[str]
    reasoning: str


class ValidationResult(TypedDict):
    is_valid: bool
    confidence_score: float
    issues: List[str]
    corrected_answer: Optional[str]
    needs_correction: bool


class TaskStep(TypedDict):
    step_id: str
    agent_name: str
    status: str
    input: Dict[str, Any]
    output: Dict[str, Any]
    timestamp: str



def create_task_step(step_id: str, agent_name: str, status: str,
                     input_data: Dict[str, Any], output_data: Dict[str, Any], 
                     timestamp: Optional[str] = None) -> TaskStep:
    """创建 TaskStep 字典"""
    # Windows 兼容的时间格式
    now_utc = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "step_id": step_id,
        "agent_name": agent_name,
        "status": status,
        "input": input_data,
        "output": output_data,
        "timestamp": timestamp or now_utc
    }


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]  # 对话历史（使用 add_messages 归约器累加）
    user_query: str                         # 用户原始查询
    task_type: str                          # 任务类型: simple/retrieval/complex/tool
    task_subtasks: List[str]                 # 子任务列表
    current_step: int                       # 当前步骤编号
    retrieval_result: Optional[RetrievalResult]  # 检索结果
    qa_answer: Optional[QAAnswer]           # QA生成的回答
    validation_result: Optional[ValidationResult] # 验证结果
    tool_results: List[Dict[str, Any]]       # 工具调用结果
    execution_history: List[TaskStep]       # 执行历史轨迹
    final_response: Optional[str]           # 最终响应
    requires_human_review: bool             # 是否需要人工审核
    user_id: Optional[int]                   # 用户ID
    is_admin: bool                          # 是否管理员
    correction_attempts: int                 # 纠错尝试次数
    tool_name: Optional[str]                # 工具名称
    tool_args: Dict[str, Any]               # 工具参数
    tool_synthesized_answer: Optional[str]  # 工具合成后的回答



def serialize_state(state: AgentState) -> Dict[str, Any]:
    """将 AgentState 转换为可序列化的字典（现在已经是字典了）"""
    return state
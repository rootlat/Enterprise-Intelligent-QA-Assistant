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
    messages: Annotated[List[BaseMessage], add_messages]
    user_query: str
    task_type: str
    task_subtasks: List[str]
    current_step: int
    retrieval_result: Optional[RetrievalResult]
    qa_answer: Optional[QAAnswer]
    validation_result: Optional[ValidationResult]
    tool_results: List[Dict[str, Any]]
    execution_history: List[TaskStep]
    final_response: Optional[str]
    requires_human_review: bool
    user_id: Optional[int]
    is_admin: bool
    correction_attempts: int
    tool_name: Optional[str]
    tool_args: Dict[str, Any]
    tool_synthesized_answer: Optional[str]


def serialize_state(state: AgentState) -> Dict[str, Any]:
    """将 AgentState 转换为可序列化的字典（现在已经是字典了）"""
    return state
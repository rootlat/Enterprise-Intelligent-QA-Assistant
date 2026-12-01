from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.agent.nodes.qa_agent import QAAgentNode
from app.models.conversation import Message, MessageRole
from app.services.conversation_service import ConversationService
from app.services.qa_service import QAService, qa_service


def test_qa_service_uses_fast_default_and_strong_complex_model(monkeypatch):
    created = []

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setenv("LLM_MODEL_NAME", "qwen-plus")
    monkeypatch.setenv("LLM_MAX_TOKENS", "1024")
    monkeypatch.setenv("COMPLEX_LLM_MODEL_NAME", "qwen3.8-max")
    monkeypatch.setenv("COMPLEX_LLM_MAX_TOKENS", "2048")

    service = QAService()
    service._init_llm()
    service._init_complex_llm()

    assert created[0]["model"] == "qwen-plus"
    assert created[0]["max_tokens"] == 1024
    assert created[1]["model"] == "qwen3.8-max"
    assert created[1]["max_tokens"] == 2048


def test_qa_agent_selects_complex_model_only_for_complex_tasks():
    normal = object()
    complex_model = object()
    agent = QAAgentNode(normal, complex_llm=complex_model)

    assert agent._select_llm({"task_type": "retrieval"}) is normal
    assert agent._select_llm({"task_type": "complex"}) is complex_model


def test_summary_uses_fast_model(monkeypatch):
    fast_model = FakeListChatModel(responses=["更新后的摘要"])
    monkeypatch.setattr(qa_service, "_init_fast_llm", lambda: fast_model)
    service = ConversationService()

    summary = service._generate_summary(
        [
            {"role": "user", "content": "问题一"},
            {"role": "assistant", "content": "回答一"},
            {"role": "user", "content": "问题二"},
        ]
    )

    assert summary == "更新后的摘要"


def test_summary_cache_is_incremental(monkeypatch):
    service = ConversationService()
    state = {}
    generate_calls = []

    def fake_generate(messages, previous_summary=None):
        generate_calls.append((messages, previous_summary))
        return f"summary-{len(generate_calls)}"

    monkeypatch.setattr(service, "_get_summary_state", lambda session_uuid: dict(state))
    monkeypatch.setattr(
        service,
        "_cache_summary_state",
        lambda session_uuid, summary, up_to_id: state.update(
            {"summary": summary, "up_to_id": up_to_id}
        ),
    )
    monkeypatch.setattr(service, "_generate_summary", fake_generate)

    def make_messages(count):
        messages = []
        for message_id in range(1, count + 1):
            messages.append(
                Message(
                    id=message_id,
                    role=(
                        MessageRole.USER
                        if message_id % 2
                        else MessageRole.ASSISTANT
                    ),
                    content=f"消息 {message_id}",
                )
            )
        return messages

    monkeypatch.setattr(service, "get_messages", lambda *args: make_messages(16))
    service.get_context_window(SimpleNamespace(), "session-1", 1)
    assert len(generate_calls[0][0]) == 6
    assert generate_calls[0][1] is None
    assert state["up_to_id"] == 6

    monkeypatch.setattr(service, "get_messages", lambda *args: make_messages(18))
    service.get_context_window(SimpleNamespace(), "session-1", 1)
    assert [item["content"] for item in generate_calls[1][0]] == ["消息 7", "消息 8"]
    assert generate_calls[1][1] == "summary-1"
    assert state["up_to_id"] == 8

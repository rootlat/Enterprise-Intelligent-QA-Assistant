from types import SimpleNamespace
import json

import pytest

import app.routers.qa as qa_router
from app.services.conversation_service import conversation_service
from app.services.qa_service import qa_service


@pytest.mark.asyncio
async def test_stream_uses_final_state_without_rerunning_workflow(monkeypatch):
    class FakeWorkflow:
        def __init__(self):
            self.calls = 0

        async def astream_events(self, initial_state, config, version):
            self.calls += 1
            yield {
                "event": "on_chain_end",
                "name": "synthesizer",
                "metadata": {"langgraph_node": "synthesizer"},
                "data": {"output": {"final_response": "一次性最终回答"}},
            }

    workflow = FakeWorkflow()
    monkeypatch.setattr(qa_service, "_get_workflow_app", lambda: workflow)
    monkeypatch.setattr(qa_service, "list_tools", lambda: {"tools": []})
    monkeypatch.setattr(conversation_service, "add_message", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        conversation_service,
        "get_context_window",
        lambda *args, **kwargs: [],
    )

    async def forbidden_rerun(*args, **kwargs):
        raise AssertionError("SSE 不应重新执行工作流")

    monkeypatch.setattr("app.agent.workflow.execute_workflow", forbidden_rerun)

    user = SimpleNamespace(id=1, role="user")
    chunks = [
        chunk
        async for chunk in qa_router._stream_ask(
            "测试问题",
            "session-1",
            user,
            object(),
        )
    ]

    events = []
    for chunk in chunks:
        payload = chunk.removeprefix("data: ").strip()
        if payload and payload != "[DONE]":
            events.append(json.loads(payload))

    token_text = "".join(
        event.get("content", "")
        for event in events
        if event.get("type") == "token"
    )
    assert token_text == "一次性最终回答"
    assert workflow.calls == 1
    assert events[-2]["type"] == "answer_complete"
    assert events[-1]["type"] == "done"

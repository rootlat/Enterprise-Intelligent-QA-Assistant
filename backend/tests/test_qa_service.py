from types import SimpleNamespace

import pytest

from app.services.qa_service import QAService


@pytest.mark.asyncio
async def test_ask_question_awaits_workflow(monkeypatch):
    service = QAService()
    workflow_app = object()
    calls = {}

    async def fake_execute_workflow(app, query, thread_id=None, **kwargs):
        calls.update(
            {
                "app": app,
                "query": query,
                "thread_id": thread_id,
                **kwargs,
            }
        )
        return {
            "final_response": "工作流结果",
            "user_query": query,
            "task_type": "simple",
            "requires_human_review": False,
            "execution_history": [],
        }

    monkeypatch.setattr(service, "_get_workflow_app", lambda: workflow_app)
    monkeypatch.setattr(
        "app.agent.workflow.execute_workflow",
        fake_execute_workflow,
    )

    result = await service.ask_question("测试问题", session_uuid="session-1")

    assert result["final_response"] == "工作流结果"
    assert calls["app"] is workflow_app
    assert calls["query"] == "测试问题"
    assert calls["thread_id"] == "session-1"


def test_qa_service_ask_question_is_coroutine():
    service = QAService()
    coroutine = service.ask_question("测试")
    assert hasattr(coroutine, "__await__")
    coroutine.close()

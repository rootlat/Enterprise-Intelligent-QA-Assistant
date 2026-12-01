import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import app.main as main_module
from app.services.qa_service import QAService, qa_service


def test_index_manager_initialization_is_serialized(monkeypatch):
    created = []

    class SlowIndexManager:
        def __init__(self):
            time.sleep(0.1)
            created.append(self)
            self.index = SimpleNamespace(docstore=SimpleNamespace(docs={}))

    monkeypatch.setattr(
        "app.retrieval.index_manager.IndexManager",
        SlowIndexManager,
    )
    service = QAService()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: service._init_index_manager(), range(4)))

    assert len(created) == 1
    assert all(result is results[0] for result in results)


@pytest.mark.asyncio
async def test_startup_prewarm_calls_index_warmup(monkeypatch):
    calls = []

    def fake_prewarm():
        calls.append(threading.get_ident())
        return {"status": "success", "docstore_nodes": 199}

    monkeypatch.setattr(qa_service, "prewarm_index", fake_prewarm)
    await main_module.prewarm_index_on_startup()

    assert len(calls) == 1

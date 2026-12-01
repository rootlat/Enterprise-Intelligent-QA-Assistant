import os
from types import SimpleNamespace

import pytest
from llama_index.core.schema import TextNode

from app.retrieval.index_manager import IndexManager


def _manager() -> IndexManager:
    return IndexManager.__new__(IndexManager)


def test_allowed_path_rejects_directory_escape(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    inside = allowed / "ok.txt"
    outside = tmp_path / "outside.txt"
    inside.write_text("ok", encoding="utf-8")
    outside.write_text("no", encoding="utf-8")
    monkeypatch.setenv("INDEX_ALLOWED_ROOTS", str(allowed))

    manager = _manager()
    assert manager.resolve_allowed_index_path(str(inside)) == os.path.realpath(inside)
    with pytest.raises(ValueError, match="不在允许索引"):
        manager.resolve_allowed_index_path(str(outside))


def test_delete_vector_entries_uses_metadata_filter(monkeypatch):
    manager = _manager()
    query_calls = []
    delete_calls = []

    class FakeClient:
        def has_collection(self, name):
            return True

        def query(self, **kwargs):
            query_calls.append(kwargs)
            if len(query_calls) == 1:
                return [{"id": "node-1"}, {"id": "node-2"}]
            return []

        def delete(self, **kwargs):
            delete_calls.append(kwargs)

        def flush(self, name):
            return None

        def close(self):
            return None

    monkeypatch.setattr(manager, "_open_milvus_client", lambda: FakeClient())

    deleted = manager._delete_vector_entries(file_paths=["/tmp/sample.txt"])

    assert deleted == 2
    assert "file_path in" in query_calls[0]["filter"]
    assert delete_calls[0]["ids"] == ["node-1", "node-2"]


def test_docstore_delete_uses_supported_api(monkeypatch):
    manager = _manager()
    deleted_ids = []

    class FakeDocstore:
        docs = {
            "node-a": SimpleNamespace(
                metadata={"file_path": "/allowed/a.txt", "owner_id": 1, "is_global": False},
                ref_doc_id="doc:a",
            ),
            "node-b": SimpleNamespace(
                metadata={"file_path": "/allowed/b.txt", "owner_id": 2, "is_global": False},
                ref_doc_id="doc:b",
            ),
        }

        def delete_document(self, node_id, raise_error=True):
            assert raise_error is False
            deleted_ids.append(node_id)

    manager.index = SimpleNamespace(docstore=FakeDocstore())
    monkeypatch.setattr(manager, "_resolve_path", lambda path: os.path.realpath(path))
    monkeypatch.setattr(manager, "_delete_vector_entries", lambda **kwargs: 0)

    deleted = manager._remove_index_entries(
        file_paths=["/allowed/a.txt"],
        document_keys=[],
    )

    assert deleted["docstore_deleted"] == 1
    assert deleted_ids == ["node-a"]


def test_assign_document_identity_uses_relationship_api(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text("文档内容", encoding="utf-8")
    manager = _manager()
    monkeypatch.setattr(manager, "_resolve_path", lambda path: os.path.realpath(path))
    monkeypatch.setattr(
        manager,
        "_document_key",
        lambda path: ("doc:stable-id", "stable-id"),
    )
    node = TextNode(text="片段", metadata={"file_path": str(source)})

    manager._assign_document_identity([node])

    assert node.ref_doc_id == "doc:stable-id"
    assert node.metadata["document_key"] == "doc:stable-id"

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers.qa import router


def test_index_and_tool_endpoints_require_authentication():
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        assert client.get("/api/qa/index/stats").status_code == 401
        assert client.get("/api/qa/tools/list").status_code == 401
        assert client.post("/api/qa/index/build").status_code == 401

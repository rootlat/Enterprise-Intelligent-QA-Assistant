from fastapi import FastAPI
from fastapi.testclient import TestClient

import app.routers.auth as auth_router_module
from app.core.database import get_db
from app.routers.auth import router


def test_refresh_accepts_json_request_model(monkeypatch):
    fake_app = FastAPI()
    fake_app.include_router(router)
    fake_app.dependency_overrides[get_db] = lambda: object()
    monkeypatch.setattr(
        auth_router_module,
        "refresh_user_token",
        lambda db, refresh_token: {
            "access_token": "new-access",
            "refresh_token": refresh_token,
            "token_type": "bearer",
        },
    )

    with TestClient(fake_app) as client:
        response = client.post(
            "/api/auth/refresh",
            json={"refresh_token": "refresh-value"},
        )

    assert response.status_code == 200
    assert response.json()["access_token"] == "new-access"
    assert response.json()["refresh_token"] == "refresh-value"

"""写操作鉴权测试。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.server import create_app
from rag.container import Container


@pytest.fixture
def client_with_token(app_settings) -> TestClient:
    """token 已配置的应用客户端。"""
    settings = app_settings.model_copy(
        update={"api": app_settings.api.model_copy(update={"auth_token": "test-token"})}
    )
    return TestClient(create_app(Container(settings)))


def test_ingest_requires_token(client_with_token: TestClient) -> None:
    response = client_with_token.post("/v1/ingest", json={"path": "/tmp/nonexistent"})
    assert response.status_code == 401


def test_ingest_rejects_wrong_token(client_with_token: TestClient) -> None:
    response = client_with_token.post(
        "/v1/ingest",
        json={"path": "/tmp/nonexistent"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401


def test_delete_requires_token(client_with_token: TestClient) -> None:
    response = client_with_token.delete("/v1/documents/doc1")
    assert response.status_code == 401


def test_read_endpoints_are_open(client_with_token: TestClient) -> None:
    """读操作不要求 token——鉴权只覆盖写操作。"""
    response = client_with_token.get("/healthz")
    assert response.status_code == 200

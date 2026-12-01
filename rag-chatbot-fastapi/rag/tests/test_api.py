import json
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_LLM", "1")
    monkeypatch.setenv("USAGE_DB", str(tmp_path / "u.db"))
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["mock_mode"] is True


def test_chat(client):
    r = client.post("/chat", json={"question": "How long do I have to request a refund?"}).json()
    assert r["answer"] and r["sources"][0]["source"] == "refund_policy.md"
    assert "groundedness" in r["hallucination"] and r["usage"]["input_tokens"] > 0


def test_stream_events(client):
    with client.stream("POST", "/chat/stream", json={"question": "express shipping cost"}) as r:
        body = "".join(r.iter_text())
    assert "event: sources" in body and "event: token" in body and "event: final" in body


def test_metrics_after_chat(client):
    client.post("/chat", json={"question": "support hours"})
    assert client.get("/metrics").json()["requests"] >= 1


def test_validation(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422

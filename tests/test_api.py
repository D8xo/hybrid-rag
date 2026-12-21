import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from hybrid_rag.api import create_app


def test_missing_index(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert not client.get("/health").json()["ready"]
        assert client.post("/search", json={"query": "SQL"}).status_code == 503


def test_search_api(engine):
    with TestClient(create_app(engine.home)) as client:
        assert client.get("/health").json()["chunks"] == 2
        data = client.post("/search", json={"query": "SQL JOIN"}).json()
        assert data["results"][0]["url"].endswith("sqlite3.html#example")
        for payload in [{"query": "  "}, {"query": "SQL", "k": 21}, {"query": "SQL", "mode": "typo"}]:
            assert client.post("/search", json=payload).status_code == 422
        answer = client.post("/ask", json={"query": "nonexistent"}).json()
        assert answer["status"] == "abstained"
        missing = client.post("/ask", json={"query": "SQL JOIN", "rewrite": True}).json()
        assert missing["status"] == "model_unavailable"
        assert missing["expansion"] is None and missing["results"][0]["title"] == "sqlite3"
        assert client.post("/search", json={"query": "SQL", "mode": "dense"}).status_code == 503

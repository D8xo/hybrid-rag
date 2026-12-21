"""Integration checks that stay offline and use local models only when explicitly requested."""

import os
from pathlib import Path

import pytest


@pytest.mark.skipif(os.getenv("HYBRID_RAG_TEST_ML") != "1", reason="requires downloaded models")
def test_real_models():
    import numpy as np

    from hybrid_rag.config import data_dir
    from hybrid_rag.models import compatibility
    from hybrid_rag.retrieval import Engine
    from hybrid_rag.index import encode

    home = data_dir()
    assert compatibility(home)["shape"] == (3, 384)
    engine = Engine(home)
    q = "How can I join two SQL tables?"
    vector = encode(engine.encoder, [q])
    scores, ids = engine.dense.search(vector, 5)
    matrix = engine.dense.reconstruct_n(0, len(engine.chunks))
    expected = matrix @ vector[0]
    np.testing.assert_allclose(scores[0], np.sort(expected)[::-1][:5], atol=1e-5)
    np.testing.assert_allclose(scores[0], expected[ids[0]], atol=1e-5)
    assert len(engine.search(q, "rerank", k=3, depth=5)[0]) == 3


def test_streamlit_api_round_trip(engine, monkeypatch):
    import socket
    import time
    from threading import Thread

    uvicorn = pytest.importorskip("uvicorn")
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    from hybrid_rag.api import create_app

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        monkeypatch.setenv("HYBRID_RAG_API", f"http://127.0.0.1:{sock.getsockname()[1]}")
        server = uvicorn.Server(uvicorn.Config(create_app(engine.home), log_level="error",
                                               loop="asyncio", ws="none"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
            ui = AppTest.from_file(str(app), default_timeout=30).run()
            assert not ui.exception and not ui.error
            ui.text_input[0].input("SQL JOIN")
            ui.button[0].click().run()
            assert not ui.exception and not ui.error
            assert any(h.value == "sqlite3" for h in ui.subheader)
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def test_rerank_with_stub(engine, monkeypatch):
    np = pytest.importorskip("numpy")
    from hybrid_rag import index

    class FakeIndex:
        def search(self, vector, k):
            return np.array([[0.9, 0.2]]), np.array([[0, 1]])

    class FakeReranker:
        def predict(self, pairs, **kwargs):
            return [0.1, 0.9]

    monkeypatch.setattr(index, "encode", lambda model, texts: np.ones((1, 2)))
    engine.__dict__.update(encoder=object(), dense=FakeIndex(), reranker=FakeReranker())
    assert engine.search("SQL JOIN", "dense")[0][0].chunk.document.title == "sqlite3"
    assert engine.search("SQL JOIN", "hybrid")[0][0].chunk.document.title == "sqlite3"
    assert engine.search("SQL JOIN", "rerank")[0][0].chunk.document.title == "asyncio"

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
            ui.text_input[0].input("   ")
            ui.button[0].click().run()
            assert ui.warning[0].value == "Enter a question or search terms."
            ui.text_input[0].input("SQL JOIN")
            ui.button[0].click().run()
            assert not ui.exception and not ui.error
            assert any(h.value == "sqlite3" for h in ui.subheader)
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def test_streamlit_cites_the_exact_passage_in_a_comparison(monkeypatch):
    import httpx

    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    health = {"ready": True, "chunks": 2, "ml_installed": True, "dense_file": True,
              "weight_files": {"encoder": True, "reranker": False, "generator": True}}
    page = {"source": "python", "version": "3.12", "title": "SQL\u00a0queries",
            "url": "https://docs.python.org/3.12/library/sqlite3.html#tutorial"}
    code = 'if rows:\n    # Preserve indentation\n    print("<row>")'
    first = {**page, "chunk_id": "a", "section": "SQL queries", "score": 0.5, "text": code}
    second = {**page, "chunk_id": "b", "section": "SQL queries / Tutorial",
              "score": 0.4, "text": "Use placeholders to bind values."}
    citation = {key: second[key] for key in ("chunk_id", "title", "section", "url")}
    calls = []

    def get(url, **kwargs):
        return httpx.Response(200, json=health, request=httpx.Request("GET", url))

    def post(url, json, **kwargs):
        calls.append((url.rsplit("/", 1)[-1], json))
        data = {"results": [first, second], "expansion": None}
        if url.endswith("/ask"):
            data.update(status="quoted", answer=second["text"], citations=[citation])
        return httpx.Response(200, json=data, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    ui = AppTest.from_file(str(app), default_timeout=30).run()
    ui.text_input[0].input("Bind values")
    ui.selectbox[1].select("Answer with sources")
    ui.selectbox[2].select(3)
    ui.checkbox[0].check()
    ui.checkbox[1].check()
    ui.button[0].click().run()

    assert not ui.exception and not ui.error
    assert calls == [
        ("ask", {"mode": "hybrid", "query": "Bind values", "k": 3, "rewrite": True}),
        ("search", {"mode": "bm25", "query": "Bind values", "k": 3, "rewrite": False}),
    ]
    link = ui.get("link_button")[0].proto
    assert link.label.startswith("Hybrid result 02") and link.url == page["url"]
    assert ui.text[0].value == second["text"] and ui.text[1].value == code
    badges = [item.value for item in ui.markdown if " · Cited" in item.value]
    assert len(badges) == 1 and "02 · Python" in badges[0]
    captions = [item.value for item in ui.caption]
    assert captions.count("Tutorial") == 2 and not any("SQL queries" in c for c in captions)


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

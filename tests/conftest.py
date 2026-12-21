import json
from datetime import date

import pytest

from hybrid_rag.corpus import digest
from hybrid_rag.index import build
from hybrid_rag.ingestion import ingest, load_chunks
from hybrid_rag.retrieval import Engine

SQL = "Use the SQL JOIN clause to match rows across tables on a common key."


@pytest.fixture
def corpus(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    manifest = tmp_path / "sources.txt"
    manifest.write_text("python sqlite3\npython asyncio\n", encoding="utf-8")
    for page, text in [("sqlite3", SQL), ("asyncio", "Schedule a coroutine on an event loop.")]:
        url = f"https://docs.python.org/3.12/library/{page}.html"
        key = digest(url.encode())
        html = (f'<div class="body" role="main"><h1>{page}</h1>'
                f'<section id="example"><h2>Example</h2><p>{text}</p></section></div>').encode()
        (raw / f"{key}.html").write_bytes(html)
        (raw / f"{key}.json").write_text(json.dumps({
            "url": url, "sha256": digest(html), "retrieved": date(2026, 1, 2).isoformat()
        }), encoding="utf-8")
    ingest(tmp_path, manifest, offline=True)
    return tmp_path


@pytest.fixture
def chunk(corpus):
    return load_chunks(corpus)[0]


@pytest.fixture
def engine(corpus):
    build(corpus)
    return Engine(corpus)

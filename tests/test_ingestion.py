import json

import pytest
from pydantic import ValidationError

from hybrid_rag.config import data_dir
from hybrid_rag.corpus import acquire, pages
from hybrid_rag.ingestion import extract, ingest, load_chunks, pack
from hybrid_rag.schemas import Chunk, SearchResult


def test_models_round_trip(chunk):
    row = SearchResult(chunk=chunk, score=0.75)
    for model in [row, chunk, chunk.document]:
        assert type(model).model_validate_json(model.model_dump_json()) == model
    assert chunk.link.endswith("sqlite3.html#example")
    with pytest.raises(ValidationError):
        SearchResult(chunk=chunk, score=float("nan"))


@pytest.mark.parametrize("key,value", [("position", -1), ("token_count", 0), ("text", "  "),
                                       ("chunk_id", ""), ("typo", "oops")])
def test_bad_chunk(chunk, key, value):
    with pytest.raises(ValidationError):
        Chunk.model_validate({**chunk.model_dump(), key: value})


def test_home_override(tmp_path, monkeypatch):
    monkeypatch.setenv("HYBRID_RAG_HOME", str(tmp_path))
    assert data_dir() == tmp_path
    monkeypatch.setenv("HYBRID_RAG_HOME", "relative")
    with pytest.raises(ValueError):
        data_dir()
    path = tmp_path / "file"
    path.touch()
    monkeypatch.setenv("HYBRID_RAG_HOME", str(path))
    with pytest.raises(ValueError):
        data_dir()


@pytest.mark.parametrize("source,wrapper", [
    ("pandas", 'article class="bd-article"'), ("spark", 'div id="content"'),
    ("postgres", 'div id="docContent"'), ("python", 'div class="body" role="main"'),
    ("airflow", 'div class="body" role="main"'),
])
def test_extraction(source, wrapper):
    markup = f"""<{wrapper}><nav><p>remove</p></nav>
    <section id="api"><h2>API<a class="headerlink">#</a></h2>
    <p>Bind parameters</p><p>Bind parameters</p><pre>if ready:
    run()</pre><table><tr><td>option</td><td>true</td></tr></table></section>
    </{wrapper.split()[0]}>"""
    title, sections = extract(source, markup.encode())
    assert title == "API"
    assert sections == [("API", "api", ["Bind parameters", "if ready:\n    run()", "option | true"])]
    with pytest.raises(ValueError):
        extract(source, b"<html>unexpected layout</html>")


def test_long_block():
    original = " ".join(map(str, range(361)))
    rows = list(pack([original]))
    assert " ".join(t for t, _ in rows) == original
    assert all(100 <= n <= 180 for _, n in rows)
    with pytest.raises(ValueError):
        list(pack(["a"], 0))


def test_rebuild_and_corruption(corpus):
    manifest = corpus / "sources.txt"
    before = load_chunks(corpus)
    lock = corpus / "snapshot.json"
    assert ingest(corpus, manifest, offline=True, lock=lock)["documents"] == 2
    assert before == load_chunks(corpus)
    lock.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="Snapshot"):
        ingest(corpus, manifest, offline=True, lock=lock)
    next((corpus / "raw").glob("*.html")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed cache"):
        ingest(corpus, manifest, offline=True)
    assert before == load_chunks(corpus)


def test_source_validation(tmp_path):
    path = tmp_path / "manifest"
    for invalid in ["invalid foo", "python ../foo", "python re\npython re"]:
        path.write_text(invalid)
        with pytest.raises(ValueError):
            list(pages(path))
    with pytest.raises(FileNotFoundError):
        acquire(tmp_path, "https://docs.python.org/3.12/library/re.html", offline=True)
    with pytest.raises(ValueError):
        acquire(tmp_path, "https://example.org/page")

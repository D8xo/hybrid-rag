from pathlib import Path

import pytest

from hybrid_rag.evaluation import benchmark, metrics, paired, questions
from hybrid_rag.lexical import rrf, tokens
from hybrid_rag.retrieval import Engine
from hybrid_rag.report import export

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"


def test_technical_tokens():
    words = tokens("pandas.DataFrame.merge user_id SQL error 23505!")
    assert {"pandas.dataframe.merge", "dataframe", "merge", "user_id", "user", "id",
            "sql", "23505"} <= set(words)


def test_search(engine):
    for query in ("", "    ", "unmatched-token-781"):
        assert engine.search(query)[0] == []
    row = engine.search("SQL JOIN")[0][0]
    assert row.score > 0 and row.chunk.document.title == "sqlite3"
    assert Engine(engine.home).search("SQL JOIN")[0][0] == row
    with pytest.raises(ValueError):
        engine.search("match", k=0)
    with pytest.raises(ValueError):
        engine.rank("query", "unsupported")


def test_stale_index(engine):
    path = engine.home / "chunks.jsonl"
    path.write_text("\n".join(reversed(path.read_text().splitlines())), encoding="utf-8")
    with pytest.raises(ValueError, match="Rebuild"):
        Engine(engine.home)


def test_fusion():
    out = rrf([(1, 17), (1, 2), (2, 1)], [(2, 0.4), (3, 0.3)], constant=1)
    assert [i for i, _ in out] == [2, 1, 3]
    assert out[0][1] == pytest.approx(1/2 + 1/3)
    assert rrf([], []) == []
    assert rrf([(2, 5)], [(1, 2)])[0][0] == 1


def test_metrics():
    result = metrics(["wrong", "a", "a", "b"], {"a": 2, "b": 1, "c": 1})
    assert result["recall@5"] == pytest.approx(2/3)
    assert result["precision@5"] == pytest.approx(0.4)
    assert result["hit@5"] == 1 and result["mrr@10"] == 0.5
    assert result["ndcg@10"] == pytest.approx((3/1.5849625 + 1/2.321928) / (3 + 1/1.5849625 + 0.5))
    assert metrics([], {"a": 1})["recall@20"] == 0
    with pytest.raises(ValueError):
        metrics([], {})


def test_benchmark_files():
    data = questions(FOLDER)
    assert [len(v) for v in data.values()] == [50, 200, 20]
    dev = {q.page for q in data["development"]}
    assert not dev.intersection(q.page for q in data["evaluation"])


def test_small_run(engine, tmp_path):
    for split, page in [("development", "python/sqlite3"), ("evaluation", "python/asyncio"),
                        ("unanswerable", "-")]:
        (tmp_path / f"{split}.tsv").write_text(f"{split}\t{page}\tSQL JOIN {split}")
    target = tmp_path / "runs" / "result.json"
    out = benchmark(engine, tmp_path, target, "development", ["bm25"], repeats=2)
    assert out["bm25"]["requests"] == 2 and out["bm25"]["mrr@10"] == 1
    with pytest.raises(FileExistsError):
        benchmark(engine, tmp_path, target, "development", ["bm25"])
    report = export(tmp_path, "result", tmp_path)
    assert report["by_source"]["bm25"]["python"]["hit@5"] == 1.0
    with pytest.raises(FileExistsError):
        export(tmp_path, "result", tmp_path)
    with pytest.raises(ValueError, match="development"):
        benchmark(engine, tmp_path, tmp_path / "invalid.json", "evaluation", ["bm25"], per_source=1)
    a = [{"id": "a", "metrics": {"mrr@10": 0.5}}]
    b = [{"id": "a", "metrics": {"mrr@10": 1.0}}]
    assert paired(a, b)["relative_percent"] == 100

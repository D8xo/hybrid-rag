"""Check reported scores from per-question ranks without loading models or indexes."""

import csv
import json
from pathlib import Path
from statistics import mean

import pytest

from hybrid_rag.corpus import digest, pages
from hybrid_rag.evaluation import questions

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "benchmarks"


def test_snapshot_and_reference_scores():
    record = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))
    snapshot = ROOT / "configs" / "snapshot.json"
    assert set(json.loads(snapshot.read_text())) == {url for _, _, url in pages(ROOT / "configs/sources.txt")}
    # Normalize line endings to allow a Windows working copy.
    for name, expected in [(snapshot, record["snapshot_sha256"]),
                           (FOLDER / "evaluation.tsv", record["experiments"]["evaluation-core"]["dataset"])]:
        assert digest(name.read_bytes().replace(b"\r\n", b"\n")) == expected

    data = questions(FOLDER)
    with (FOLDER / "page_ranks.tsv").open(encoding="utf-8", newline="") as f:
        ranks = list(csv.DictReader(f, delimiter="\t"))
    assert [row["query_id"] for row in ranks] == [q.id for q in data["evaluation"]]
    for method in ["bm25", "dense", "hybrid", "rerank"]:
        run = "evaluation-rerank10" if method == "rerank" else "evaluation-core"
        field = "reranked_top10" if method == "rerank" else f"{method}_top20"
        scores = record["experiments"][run]["summary"][method]
        values = [int(row[field]) if row[field] != "-" else None for row in ranks]
        assert all(x is None or 1 <= x <= (10 if method == "rerank" else 20) for x in values)
        assert scores["hit@5"] == mean(x is not None and x <= 5 for x in values)
        assert scores["mrr@10"] == pytest.approx(mean(1/x if x and x <= 10 else 0 for x in values))

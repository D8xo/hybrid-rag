"""Verify the portable comparison without a corpus, models or machine-local logs."""

import csv
import json
import math
import random
from pathlib import Path
from statistics import mean, median

import pytest

from hybrid_rag.comparison import CONTRASTS, check_rows, check_run, compare, export, session_boundary
from hybrid_rag.evaluation import EXPERIMENTS, metrics, paired, questions, summary

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "benchmarks"


def test_portable_comparison():
    directory = FOLDER / "comparison"
    reference = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    items = {q.id: q.page for q in questions(FOLDER)["evaluation"]}
    assert report["dataset"] == reference["experiments"]["evaluation-core"]["dataset"]
    assert report["corpus"] == reference["environment"]["corpus"]
    assert report["models"] == reference["environment"]["models"]
    assert report["queries"] == 200 and report["repeats"] == 1 and report["depth"] == 10
    with (directory / "requests.tsv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream, delimiter="\t"))
    assert [(r["query_id"], r["method"]) for r in records] == [
        (key, mode) for key in items for mode in EXPERIMENTS
    ]
    order = list(items)
    random.Random(42).shuffle(order)
    scheduled = [(key, mode) for mode in EXPERIMENTS for key in order]
    chronological = sorted(records, key=lambda r: int(r["request_number"]))
    assert session_boundary(report) == 907
    assert chronological[906]["query_id"] == "spark-22"
    assert chronological[907]["query_id"] == "spark-15"
    for number, r in enumerate(chronological, 1):
        assert int(r["request_number"]) == number
        assert r["session"] == ("1" if number <= 907 else "2")
        assert (r["query_id"], r["method"]) == scheduled[number - 1]
    scores, misses = {}, {}
    for mode in EXPERIMENTS:
        rows = [r for r in records if r["method"] == mode]
        cutoff = 10 if mode.startswith("rerank") else 20
        allowed = {"yes", "no"} if "+rewrite" in mode else {"-"}
        times = sorted(float(r["ms"]) for r in rows)
        assert all(math.isfinite(t) and t >= 0 for t in times)
        ranks = {}
        for r in rows:
            key = r["query_id"]
            assert r["rewrite_used"] in allowed
            rank = int(r["page_rank"]) if r["page_rank"] != "-" else None
            assert rank is None or 1 <= rank <= cutoff
            assert (r["first_page"] == items[key]) == (rank == 1)
            ranks[key] = rank

        misses[mode] = {key for key, rank in ranks.items() if rank is None or rank > 5}
        assert sorted(misses[mode]) == report["misses_at_5"][mode]
        scores[mode] = [{"id": key, "metrics": {"mrr@10": 1 / rank if rank and rank <= 10 else 0}}
                        for key, rank in ranks.items()]
        result = report["summary"][mode]
        assert result["requests"] == len(items)
        assert result["rewrites_used"] == sum(r["rewrite_used"] == "yes" for r in rows)
        assert result["hit@5"] == (len(items) - len(misses[mode])) / len(items)
        assert result[f"candidate_hit@{cutoff}"] == sum(bool(x) for x in ranks.values()) / len(items)
        assert result["mrr@10"] == pytest.approx(mean(r["metrics"]["mrr@10"] for r in scores[mode]))
        assert (result["mean_ms"], result["median_ms"]) == (mean(times), median(times))
        assert (result["p95_ms"], result["p99_ms"]) == (
            times[math.ceil(len(times) * 0.95) - 1], times[math.ceil(len(times) * 0.99) - 1]
        )
        if mode != "bm25":
            for name, value in paired(scores["bm25"], scores[mode]).items():
                assert result[name] == value

    for before, after in CONTRASTS:
        assert report["comparisons"][f"{after} vs {before}"] == {
            **paired(scores[before], scores[after]),
            "gained_at_5": sorted(misses[before] - misses[after]),
            "lost_at_5": sorted(misses[after] - misses[before]),
        }


def test_incomplete_or_different_run_is_rejected(tmp_path):
    path = tmp_path / "run.partial"
    path.touch()
    for run in (path, path.with_suffix(".json")):
        with pytest.raises(ValueError, match="partial"):
            export(ROOT, tmp_path, run, tmp_path / "out")
    with pytest.raises(ValueError, match="split"):
        check_run({"split": "development"}, {}, "corpus", "dataset", {})


def test_session_boundary():
    assert session_boundary({"queries": 200}) == 1200
    resume = {"prefix_requests": 907, "continued_requests": 293, "completed_in_method": 107,
              "interrupted_method": "hybrid+rewrite", "warmup_repeated": True}
    assert session_boundary({"queries": 200, "resumption": resume}) == 907
    for change in ({"prefix_requests": -1}, {"continued_requests": 292}, {"completed_in_method": 106},
                   {"interrupted_method": "hybrid"}, {"warmup_repeated": False}):
        with pytest.raises(ValueError, match="boundary"):
            session_boundary({"queries": 200, "resumption": {**resume, **change}})


def test_comparison_checks_scores_and_candidate_identity():
    pages = {str(i): "target" if i == 0 else "other" for i in range(20)}
    items = {"q": "target"}
    report = {"queries": 1, "results": {}, "summary": {}}
    for mode in EXPERIMENTS:
        ids = list(pages)[:10 if mode.startswith("rerank") else 20]
        rows = [{"id": "q", "pass": 0, "ms": 10, "rewrite": None, "ranked": ids,
                 "metrics": metrics([pages[i] for i in ids], {"target": 1})}]
        report["results"][mode] = rows
        scores = summary(rows)
        if mode != "bm25":
            scores.update(paired(report["results"]["bm25"], rows))
        report["summary"][mode] = scores

    records, details = compare(report, items, pages)
    assert [row[-2:] for row in records] == [(n, 1) for n in range(1, 7)]
    assert not details["different_rewrites"]
    # Same page and score, but an eleventh candidate was silently substituted.
    report["results"]["rerank"][0]["ranked"][-1] = "10"
    with pytest.raises(ValueError, match="candidates"):
        compare(report, items, pages)
    report["summary"]["bm25"]["mean_ms"] = 0
    with pytest.raises(ValueError, match="summary"):
        compare(report, items, pages)


def test_rank_validation():
    pages = {str(i): "target" if i == 5 else "other" for i in range(10)}
    row = {"id": "q", "pass": 0, "ms": 12.5, "rewrite": None, "ranked": list(pages),
           "metrics": metrics(list(pages.values()), {"target": 1})}

    def check(*rows):
        return check_rows("rerank", rows, {"q": "target"}, pages)

    assert check(row)["q"] == ("q", "rerank", 6, "other", "-", 12.5)
    for bad in ({"ms": float("nan")}, {"ms": -1}, {"pass": 1}, {"metrics": {}},
                {"rewrite": "unexpected"}, {"ranked": ["1"] * 10},
                {"ranked": list(pages)[1:]}, {"ranked": ["unknown", *list(pages)[1:]]}):
        with pytest.raises(ValueError):
            check({**row, **bad})
    with pytest.raises(ValueError, match="duplicate"):
        check(row, row)

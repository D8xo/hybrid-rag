"""Validate one six-method evaluation run and export ranks without passage text."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

from .benchmark_audit import PASSAGES_SHA256, check_manifest, passage_digest
from .config import data_dir
from .corpus import digest
from .evaluation import EXPERIMENTS, metrics, paired, questions, summary
from .index import fingerprint
from .ingestion import load_chunks

# Compare each optional stage with the same pipeline before that stage.
CONTRASTS = (
    ("dense", "hybrid"),
    ("hybrid", "rerank"),
    ("hybrid", "hybrid+rewrite"),
    ("rerank", "rerank+rewrite"),
    ("hybrid+rewrite", "rerank+rewrite"),
)
COLUMNS = ("query_id", "method", "page_rank", "first_page", "rewrite_used", "ms",
           "request_number", "session")


def check_run(report, items, corpus, dataset, models):
    expected = {"split": "evaluation", "dataset": dataset, "corpus": corpus, "models": models,
                "queries": len(items), "per_source": None, "repeats": 1, "depth": 10, "seed": 42}
    for key, value in expected.items():
        if key not in report or report[key] != value:
            raise ValueError(f"Unexpected {key} for the frozen comparison")
    if tuple(report["results"]) != EXPERIMENTS or set(report["summary"]) != set(EXPERIMENTS):
        raise ValueError("Expected all six methods in the recorded order")


def check_rows(mode, rows, items, pages):
    """Reconstruct first-page ranks from the actual chunk IDs in seeded request order."""
    order = list(items)
    random.Random(42).shuffle(order)
    if [r["id"] for r in rows] != order:
        raise ValueError(f"Missing, duplicate or unordered question in {mode}")
    ranks = {}
    cutoff = 10 if mode.startswith("rerank") else 20
    for row in rows:
        key = row["id"]
        ids = row["ranked"]
        if (row["pass"] != 0 or type(row["ms"]) not in (int, float)
                or not math.isfinite(row["ms"]) or row["ms"] < 0
                or len(ids) != cutoff or len(set(ids)) != cutoff or any(i not in pages for i in ids)):
            raise ValueError(f"Invalid timing, pass or ranking for {mode} {key}")
        expansion = row["rewrite"]
        if expansion is not None and ("+rewrite" not in mode or not isinstance(expansion, str)
                                      or not expansion.strip()):
            raise ValueError(f"Unexpected rewrite for {mode} {key}")
        ranked = [pages[i] for i in ids]
        target = items[key]
        if row["metrics"] != metrics(ranked, {target: 1}):
            raise ValueError(f"Incorrect metrics for {mode} {key}")
        rank = ranked.index(target) + 1 if target in ranked else "-"
        used = ("yes" if expansion else "no") if "+rewrite" in mode else "-"
        ranks[key] = (key, mode, rank, ranked[0], used, row["ms"])
    return ranks


def session_boundary(report):
    """Count requests in the first session, or all requests for an uninterrupted pass."""
    size = report["queries"]
    total = size * len(EXPERIMENTS)
    if "resumption" not in report:
        return total
    resume = report["resumption"]
    prefix = resume["prefix_requests"]
    if (type(prefix) is not int or not 0 < prefix < total
            or resume["continued_requests"] != total - prefix
            or resume["interrupted_method"] != EXPERIMENTS[prefix // size]
            or resume["completed_in_method"] != prefix % size
            or resume["warmup_repeated"] is not True):
        raise ValueError("Inconsistent session boundary")
    return prefix


def compare(report, items, pages):
    results = report["results"]
    boundary = session_boundary(report)
    ranks, misses = {}, {}
    for index, (mode, rows) in enumerate(results.items()):
        ranks[mode] = check_rows(mode, rows, items, pages)
        for number, row in enumerate(rows, start=index * len(items) + 1):
            ranks[mode][row["id"]] += (number, 1 if number <= boundary else 2)
        scores = summary(rows)
        if mode != "bm25":
            scores.update(paired(results["bm25"], rows))
        if scores != report["summary"][mode]:
            raise ValueError(f"Incorrect summary for {mode}")
        misses[mode] = sorted(r["id"] for r in rows if not r["metrics"]["hit@5"])

    changes = {}
    for before, after in CONTRASTS:
        a, b = set(misses[before]), set(misses[after])
        changes[f"{after} vs {before}"] = {
            **paired(results[before], results[after]),
            "gained_at_5": sorted(a - b), "lost_at_5": sorted(b - a),
        }
    # Both rewrite arms generate independently. Only identical inputs share a shortlist.
    differences = []
    for suffix in ("", "+rewrite"):
        for a, b in zip(results["hybrid" + suffix], results["rerank" + suffix], strict=True):
            if a["rewrite"] != b["rewrite"]:
                differences.append(a["id"])
            elif set(a["ranked"][:10]) != set(b["ranked"]):
                raise ValueError(f"Rerank candidates differ for {a['id']}")
    records = [ranks[mode][key] for key in items for mode in EXPERIMENTS]
    return records, {"misses_at_5": misses, "comparisons": changes,
                     "different_rewrites": differences}


def export(root: Path, home: Path, run: Path, output: Path):
    if run.suffix != ".json" or run.with_suffix(".partial").exists():
        raise ValueError("Use a completed JSON run without a partial log")
    check_manifest(root)
    folder = root / "benchmarks"
    reference = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    items = {q.id: q.page for q in questions(folder)["evaluation"]}
    chunks = load_chunks(home)
    if passage_digest(chunks) != PASSAGES_SHA256:
        raise ValueError("Use the reference corpus")
    raw = run.read_bytes()
    report = json.loads(raw)
    check_run(report, items, fingerprint(chunks), reference["experiments"]["evaluation-core"]["dataset"],
              reference["environment"]["models"])
    pages = {c.chunk_id: c.document.document_id for c in chunks}
    records, details = compare(report, items, pages)
    del report["results"]
    # The benchmark stores coverage under recall@20 even when the shortlist stops at ten.
    for mode, scores in report["summary"].items():
        limit = 10 if mode.startswith("rerank") else 20
        scores[f"candidate_hit@{limit}"] = scores.pop("recall@20")
    report.update(details, run_sha256=digest(raw))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "requests.tsv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(records)
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed benchmark JSON")
    parser.add_argument("--output", required=True, type=Path, help="New directory for both files")
    args = parser.parse_args()
    export(Path.cwd(), data_dir(), args.run, args.output)

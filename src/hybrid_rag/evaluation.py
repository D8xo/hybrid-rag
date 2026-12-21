"""Repeatable, single-request benchmarks. No tuning on evaluation questions."""

import importlib.metadata as metadata
import json
import math
import os
import platform
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .corpus import digest
from .generation import grounded_answer
from .models import MODELS
from .retrieval import MODES

EXPERIMENTS = (*MODES, "hybrid+rewrite", "rerank+rewrite")


def answer_audit(engine, folder: Path, output: Path, mode="bm25"):
    """Record quoted answers for review. Exact support is weaker than correctness."""
    data = questions(folder)
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = {}
    with output.open("x", encoding="utf-8") as log:
        for split in ("development", "unanswerable"):
            counts = {"quoted": 0, "abstained": 0, "model_unavailable": 0}
            for q in data[split]:
                rows, _ = engine.search(q.text, mode)
                start = perf_counter()
                result = grounded_answer(q.text, rows, engine.generator.answer)
                elapsed = (perf_counter() - start) * 1000
                if result["status"] == "quoted":
                    cite = result["citations"][0]
                    if not any(r.chunk.chunk_id == cite["chunk_id"] and r.chunk.link == cite["url"]
                               and result["answer"] in " ".join(r.chunk.text.split()) for r in rows):
                        raise ValueError(f"Unverifiable quote for {q.id}")
                counts[result["status"]] += 1
                log.write(json.dumps({"id": q.id, "mode": mode, "split": split, "corpus": engine.key,
                                      "answer_ms": elapsed, **result}) + "\n")
                log.flush()
            totals[split] = counts
    return totals


@dataclass(frozen=True)
class Question:
    id: str
    page: str
    text: str


def questions(folder: Path):
    seen_ids, seen_queries, splits = set(), set(), {}
    for split in ("development", "evaluation", "unanswerable"):
        records = []
        for line in (folder / f"{split}.tsv").read_text(encoding="utf-8").splitlines():
            item = Question(*line.split("\t"))
            normalized = " ".join(item.text.casefold().split())
            if (not item.id or not normalized or not item.page or item.id in seen_ids
                    or normalized in seen_queries or (item.page == "-") != (split == "unanswerable")):
                raise ValueError(f"Duplicate or invalid question {item.id}")
            seen_queries.add(normalized)
            seen_ids.add(item.id)
            records.append(item)
        if not records:
            raise ValueError(f"Empty split {split}")
        splits[split] = records
    return splits


def metrics(ranked: list[str], relevant: dict[str, int]) -> dict[str, float]:
    """Repeated evidence receives no further credit and still occupies a rank."""
    if not relevant or min(relevant.values()) <= 0:
        raise ValueError("At least one positive judgment is required")
    seen, grades = set(), []
    for item in ranked[:20]:
        grades.append(0 if item in seen else relevant.get(item, 0))
        seen.add(item)
    hits = sum(g > 0 for g in grades[:5])
    rr = next((1 / rank for rank, g in enumerate(grades[:10], 1) if g), 0.0)

    def dcg(xs):
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(xs[:10]))

    return {"recall@5": hits / len(relevant), "hit@5": float(hits > 0),
            "precision@5": hits / 5, "mrr@10": rr,
            "ndcg@10": dcg(grades) / dcg(sorted(relevant.values(), reverse=True)),
            "recall@20": sum(g > 0 for g in grades) / len(relevant)}


def summary(rows):
    values = sorted(r["ms"] for r in rows)
    return {
        **{key: mean(r["metrics"][key] for r in rows) for key in rows[0]["metrics"]},
        "requests": len(rows), "mean_ms": mean(values), "median_ms": median(values),
        "p95_ms": values[math.ceil(len(values) * 0.95) - 1],
        "p99_ms": values[math.ceil(len(values) * 0.99) - 1],
        "rewrites_used": sum(bool(r["rewrite"]) for r in rows),
    }


def paired(baseline, candidate):
    def reciprocal(rows):
        values = {}
        for r in rows:
            values.setdefault(r["id"], []).append(r["metrics"]["mrr@10"])
        return {k: mean(v) for k, v in values.items()}

    left, right = reciprocal(baseline), reciprocal(candidate)
    if left.keys() != right.keys():
        raise ValueError("Comparison requires matched questions")
    delta = [right[k] - left[k] for k in sorted(left)]
    rng = random.Random(42)
    boot = sorted(mean(rng.choices(delta, k=len(delta))) for _ in range(2000))
    base = mean(left.values())
    return {"mrr_delta": mean(delta), "relative_percent": 100 * mean(delta) / base if base else None,
            "paired_95_interval": [boot[49], boot[1949]]}


def benchmark(engine, folder: Path, output: Path, split: str, modes, repeats=5, depth=20,
              per_source=None):
    if output.exists() or output.with_suffix(".partial").exists():
        raise FileExistsError("Choose a new run name to preserve previous evidence")
    if split not in {"development", "evaluation"} or repeats < 1:
        raise ValueError("Invalid retrieval evaluation settings")
    items = questions(folder)[split]
    if per_source is not None:
        if split != "development" or per_source < 1:
            raise ValueError("Subsets are restricted to development pilots")
        groups = {}
        for item in items:
            groups.setdefault(item.page.split("/")[0], []).append(item)
        items = [q for group in groups.values() for q in group[:per_source]]
    pages = {chunk.document.document_id for chunk in engine.chunks}
    if any(q.page not in pages for q in items):
        raise ValueError("Judgments refer to pages outside this snapshot")
    if not modes or len(set(modes)) != len(modes) or set(modes) - set(EXPERIMENTS):
        raise ValueError("Invalid experiment list")
    output.parent.mkdir(parents=True, exist_ok=True)
    packages = {}
    for name in ("hybrid-rag", "torch", "faiss-cpu", "sentence-transformers", "numpy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    report = {
        "unit": "single intended page in the top k passages, provisional labels",
        "split": split, "queries": len(items), "repeats": repeats, "depth": depth,
        "corpus": engine.key, "seed": 42, "platform": platform.platform(),
        "processor": platform.processor(), "python": platform.python_version(), "packages": packages,
        "threads": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "per_source": per_source,
        "dataset": digest((folder / f"{split}.tsv").read_text(encoding="utf-8").encode()),
        "models": {name: data[1] for name, data in MODELS.items()},
        "results": {}, "summary": {},
    }
    partial = output.with_suffix(".partial")
    with partial.open("x", encoding="utf-8") as log:
        for mode in modes:
            base, _, rewrite = mode.partition("+")
            settings = dict(mode=base, rewrite=bool(rewrite), depth=depth)
            engine.rank("How do I join SQL tables?", **settings)
            rows = []
            for run in range(repeats):
                ordered = items.copy()
                random.Random(42 + run).shuffle(ordered)
                for q in ordered:
                    start = perf_counter()
                    ranked, expanded = engine.rank(q.text, **settings)
                    ms = (perf_counter() - start) * 1000
                    chunks = [engine.chunks[i] for i, _ in ranked[:20]]
                    ids = [c.document.document_id for c in chunks]
                    row = {"id": q.id, "pass": run, "ms": ms, "rewrite": expanded,
                           "ranked": [c.chunk_id for c in chunks],
                           "metrics": metrics(ids, {q.page: 1})}
                    log.write(json.dumps({"mode": mode, **row}) + "\n")
                    log.flush()
                    rows.append(row)
                print(mode, run + 1, len(rows), flush=True)
            report["results"][mode] = rows
            scores = summary(rows)
            if mode != "bm25" and "bm25" in report["results"]:
                scores.update(paired(report["results"]["bm25"], rows))
            report["summary"][mode] = scores
    partial.write_text(json.dumps(report), encoding="utf-8")
    partial.replace(output)
    return report["summary"]

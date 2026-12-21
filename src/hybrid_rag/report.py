"""Export portable aggregates and a local review sheet from a completed retrieval run."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .config import data_dir
from .corpus import digest
from .evaluation import questions, summary
from .ingestion import load_chunks
from .index import fingerprint


def export(home: Path, name: str, folder: Path) -> dict:
    run = home / "runs" / name
    report = json.loads(run.with_suffix(".json").read_text(encoding="utf-8"))
    entries = report.pop("results")
    split = report["split"]
    chunks = load_chunks(home)
    if (fingerprint(chunks) != report["corpus"]
            or digest((folder / f"{split}.tsv").read_text(encoding="utf-8").encode()) != report["dataset"]):
        raise ValueError("Use the original corpus and questions for this run")
    by_id = {c.chunk_id: c for c in chunks}
    pages = {c.document.document_id: c.document.url for c in chunks}
    items = {q.id: q for q in questions(folder)[split]}
    report["by_source"] = {}
    with run.with_suffix(".review.tsv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["id", "method", "question", "intended_page", "first_page_rank_at_20",
                         "top_link", "top_chunk_id", "judgment", "other_relevant_sections"])
        for mode, rows in entries.items():
            groups = defaultdict(list)
            for row in rows:
                q = items[row["id"]]
                groups[q.page.split("/")[0]].append(row)
                if row["pass"] == 0:
                    hits = [by_id[key] for key in row["ranked"]]
                    rank = next((i for i, c in enumerate(hits, 1) if c.document.document_id == q.page), "")
                    writer.writerow([q.id, mode, q.text, pages[q.page], rank,
                                     hits[0].link if hits else "", hits[0].chunk_id if hits else "", "", ""])
            report["by_source"][mode] = {
                source: {k: v for k, v in summary(group).items() if k in {"hit@5", "mrr@10", "requests"}}
                for source, group in groups.items()
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Run name without the .json suffix")
    parser.add_argument("--folder", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("Invalid run name")
    print(json.dumps(export(data_dir(), args.name, args.folder), indent=2))

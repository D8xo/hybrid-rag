"""Review a batch of retrieval evidence from the frozen evaluation run."""

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path

from .config import data_dir
from .corpus import digest
from .evaluation import questions
from .index import fingerprint
from .ingestion import load_chunks
from .review_page import passage, reference_passages, write_review

GRADES = ("sufficient", "partial", "miss")
DEFAULT_BATCH = "python-pandas"


@dataclass(frozen=True)
class Batch:
    title: str
    sources: tuple[str, ...]
    top5_sha256: str


# Ordered question IDs and their five hybrid results, verified on all five passes.
BATCHES = {
    DEFAULT_BATCH: Batch(
        "Python and pandas", ("python", "pandas"),
        "3869511b07e96ee6a966a74d9bcccaebccba6a4dd7a6600656f7a69cb1ebc875",
    ),
    "postgres-spark-airflow": Batch(
        "PostgreSQL, Spark and Airflow", ("postgres", "spark", "airflow"),
        "9bd54923a09f76882892460e6578239d612cd5e54ff2fd7c1757d6cbe1abd0af",
    ),
}

# These pages supply facts missing from the original landing pages.
ALTERNATE_REFERENCES = {
    "postgres-14": "postgres/sql-explain",
    "spark-24": "spark/configuration",
    "airflow-17": "airflow/howto/connection",
}


def validate_row(row):
    reference = row["evidence_ids"].split(",")
    ranked = row["hybrid_top5"].split(",")
    grade = row["draft_support"]
    ranks = [] if row["support_ranks"] == "-" else row["support_ranks"].split(",")
    if (len(ranked) != 5 or len(set(ranked)) != 5 or len(set(reference)) != len(reference)
            or any(not re.fullmatch("[0-9a-f]{64}", key) for key in reference + ranked)
            or not row["expected_facts"].strip() or not row["source_urls"].strip()):
        raise ValueError(f"Invalid evidence for {row['query_id']}")
    if (grade not in GRADES or (grade == "miss") != (not ranks)
            or ranks != sorted(set(ranks)) or not set(ranks).issubset("12345")):
        raise ValueError(f"Invalid support ranks for {row['query_id']}")
    cited = {ranked[int(r) - 1] for r in ranks}
    if (grade != "sufficient" or cited != set(reference)) and not row["note"].strip():
        raise ValueError(f"Explain the evidence judgment for {row['query_id']}")


def read_review(folder: Path, batch: str = DEFAULT_BATCH):
    spec = BATCHES[batch]
    reference = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    dataset = digest((folder / "evaluation.tsv").read_text(encoding="utf-8").encode())
    if dataset != reference["experiments"]["evaluation-core"]["dataset"]:
        raise ValueError("Evaluation questions changed since the reference run")
    data = questions(folder)
    selected = [q for q in data["evaluation"] if q.id.split("-")[0] in spec.sources]
    pages = {q.page for q in selected}
    if (len(pages) != len(selected) or pages.intersection(q.page for q in data["development"])
            or Counter(q.page.split("/")[0] for q in selected) != {s: 40 for s in spec.sources}):
        raise ValueError("Unexpected source balance or page overlap")
    path = folder / f"{batch.replace('-', '_')}_review.tsv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [r["query_id"] for r in rows] != [q.id for q in selected]:
        raise ValueError("Missing, duplicate or out-of-order evaluation review")
    for q, row in zip(selected, rows):
        validate_row(row)
        if row.get("reference_page", q.page) != ALTERNATE_REFERENCES.get(q.id, q.page):
            raise ValueError(f"Unexpected reference page for {q.id}")
    rankings = "\n".join(r["query_id"] + "\t" + r["hybrid_top5"] for r in rows)
    if digest(rankings.encode()) != spec.top5_sha256:
        raise ValueError("Hybrid rankings differ from the reviewed run")
    return reference["environment"]["corpus"], list(zip(selected, rows))


def card(q, row, chunks):
    page = ALTERNATE_REFERENCES.get(q.id, q.page)
    reference = reference_passages(replace(q, page=page), row, chunks)
    source = ""
    if page != q.page:
        source = (f"<p>Benchmark page <code>{escape(q.page)}</code><br>"
                  f"Supporting page <code>{escape(page)}</code></p>")
    ranked = [chunks.get(key) for key in row["hybrid_top5"].split(",")]
    if any(c is None for c in ranked):
        raise ValueError(f"Missing retrieved passage for {q.id}")
    results = "".join(passage(c, f"Rank {n} · ") for n, c in enumerate(ranked, 1))
    examples = "".join(passage(c) for c in reference)
    choices = "".join(f"<option>{grade}</option>" for grade in GRADES)
    return f"""
    <article id="{escape(q.id)}">
      <small>{escape(q.id)}</small><h2>{escape(q.text)}</h2>
      <details><summary>Five retrieved passages</summary>{results}</details>
      <details><summary>Reference facts and examples</summary>
        {source}<p>{escape(row['expected_facts'])}</p>{examples}</details>
      <label>Your grade <select><option value="">Pending</option>{choices}</select></label>
      <label>Note <input placeholder="Supporting ranks, alternatives or concerns"></label>
      <details><summary>Assistant’s draft judgment</summary>
        <p><b>{escape(row['draft_support'])}</b> · Supporting ranks {escape(row['support_ranks'])}</p>
        <p>{escape(row['note'])}</p></details>
    </article>"""


def render(folder: Path, home: Path, output: Path, batch: str = DEFAULT_BATCH):
    corpus, rows = read_review(folder, batch)
    records = load_chunks(home)
    if fingerprint(records) != corpus:
        raise ValueError("The cached passages do not match this review")
    chunks = {c.chunk_id: c for c in records}
    cards = [card(q, row, chunks) for q, row in rows]
    write_review(
        output, cards, split="evaluation", name=batch, corpus=corpus,
        title=f"{BATCHES[batch].title} · Hybrid top five",
        heading="Could you answer from these passages?",
        instructions="""Read the five retrieved passages together. Any page can supply evidence.
Use <b>sufficient</b> for a usable answer, <b>partial</b> for a useful but incomplete fact
and <b>miss</b> if the necessary information is absent. Leave ambiguous cases pending with a note.
The reference examples are for checking your decision. Only the five results count.""",
    )
    return Counter(row["draft_support"] for _, row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=BATCHES, default=DEFAULT_BATCH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grades = render(Path("benchmarks"), data_dir(), args.output, args.batch)
    print(f"Verified {sum(grades.values())} rows. Draft support: {dict(grades)}")
    print(args.output.resolve())

"""Review Python and pandas retrieval evidence from the frozen evaluation run."""

import argparse
import csv
import json
import re
from collections import Counter
from html import escape
from pathlib import Path

from .config import data_dir
from .corpus import digest
from .evaluation import questions
from .index import fingerprint
from .ingestion import load_chunks
from .review_page import passage, reference_passages, write_review

GRADES = ("sufficient", "partial", "miss")
# Ordered question IDs and their five hybrid results, verified on all five passes.
TOP5_SHA256 = "3869511b07e96ee6a966a74d9bcccaebccba6a4dd7a6600656f7a69cb1ebc875"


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


def read_review(folder: Path):
    reference = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    dataset = digest((folder / "evaluation.tsv").read_text(encoding="utf-8").encode())
    if dataset != reference["experiments"]["evaluation-core"]["dataset"]:
        raise ValueError("Evaluation questions changed since the reference run")
    data = questions(folder)
    batch = [q for q in data["evaluation"] if q.id.startswith(("python-", "pandas-"))]
    pages = {q.page for q in batch}
    if (len(pages) != 80 or pages.intersection(q.page for q in data["development"])
            or Counter(q.page.split("/")[0] for q in batch) != {"python": 40, "pandas": 40}):
        raise ValueError("Unexpected source balance or page overlap")
    with (folder / "python_pandas_review.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [r["query_id"] for r in rows] != [q.id for q in batch]:
        raise ValueError("Missing, duplicate or out-of-order evaluation review")
    for row in rows:
        validate_row(row)
    rankings = "\n".join(r["query_id"] + "\t" + r["hybrid_top5"] for r in rows)
    if digest(rankings.encode()) != TOP5_SHA256:
        raise ValueError("Hybrid rankings differ from the reviewed run")
    return reference["environment"]["corpus"], list(zip(batch, rows))


def card(q, row, chunks):
    reference = reference_passages(q, row, chunks)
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
        <p>{escape(row['expected_facts'])}</p>{examples}</details>
      <label>Your grade <select><option value="">Pending</option>{choices}</select></label>
      <label>Note <input placeholder="Supporting ranks, alternatives or concerns"></label>
      <details><summary>Assistant’s draft judgment</summary>
        <p><b>{escape(row['draft_support'])}</b> · Supporting ranks {escape(row['support_ranks'])}</p>
        <p>{escape(row['note'])}</p></details>
    </article>"""


def render(folder: Path, home: Path, output: Path):
    corpus, rows = read_review(folder)
    records = load_chunks(home)
    if fingerprint(records) != corpus:
        raise ValueError("The cached passages do not match this review")
    chunks = {c.chunk_id: c for c in records}
    cards = [card(q, row, chunks) for q, row in rows]
    write_review(
        output, cards, split="evaluation", name="python-pandas", corpus=corpus,
        title="Python and pandas · Hybrid top five",
        heading="Could you answer from these passages?",
        instructions="""Read the five retrieved passages together. Any page can supply evidence.
Use <b>sufficient</b> for a usable answer, <b>partial</b> for a useful but incomplete fact
and <b>miss</b> if the necessary information is absent. Leave ambiguous cases pending with a note.
The reference examples are for checking your decision. Only the five results count.""",
    )
    return Counter(row["draft_support"] for _, row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grades = render(Path("benchmarks"), data_dir(), args.output)
    print(f"Verified {sum(grades.values())} rows. Draft support: {dict(grades)}")
    print(args.output.resolve())

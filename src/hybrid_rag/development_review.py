"""Validate the original development audit and build a private, offline review page."""

import argparse
import csv
import json
from collections import Counter
from html import escape
from pathlib import Path

from .config import SOURCES, data_dir
from .corpus import digest
from .evaluation import questions
from .index import fingerprint
from .ingestion import load_chunks
from .review_page import passage, reference_passages, write_review

GRADES = ("sufficient", "partial", "miss", "abstained")


def read_review(folder: Path):
    """Pair the provisional judgments with exactly the frozen development split."""
    reference = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    dataset = digest((folder / "development.tsv").read_text(encoding="utf-8").encode())
    if dataset != reference["experiments"]["dev-core"]["dataset"]:
        raise ValueError("Development questions changed since the reference run")
    data = questions(folder)
    dev = data["development"]
    pages = {q.page for q in dev}
    if (len(pages) != 50 or len(dev) != 50
            or Counter(q.page.split("/")[0] for q in dev) != {s: 10 for s in SOURCES}
            or pages.intersection(q.page for q in data["evaluation"])):
        raise ValueError("Unexpected source balance or page overlap")
    with (folder / "development_review.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [r["query_id"] for r in rows] != [q.id for q in dev]:
        raise ValueError("Missing, duplicate or out-of-order development review")
    for q, row in zip(dev, rows):
        if row["draft_grade"] not in GRADES or not all(
            row[field].strip() for field in ("expected_facts", "reason", "source_urls", "evidence_ids")
        ):
            raise ValueError(f"Incomplete review for {q.id}")
    return reference["environment"]["corpus"], list(zip(dev, rows))


def checked_evidence(q, row, answer, chunks, corpus):
    payload = [answer["id"], answer["status"], answer["answer"], answer["citations"]]
    checksum = digest(json.dumps(payload, sort_keys=True).encode())
    if (answer["id"] != q.id or answer["split"] != "development" or answer["mode"] != "bm25"
            or answer["corpus"] != corpus or checksum != row["answer_sha256"]):
        raise ValueError(f"Wrong audit record for {q.id}")
    if row["draft_grade"] == "abstained":
        if answer["status"] != "abstained" or answer["citations"]:
            raise ValueError(f"Unexpected abstention for {q.id}")
    else:
        if answer["status"] != "quoted" or len(answer["citations"]) != 1:
            raise ValueError(f"Expected one quotation for {q.id}")
        cite = answer["citations"][0]
        source = chunks.get(cite["chunk_id"])
        if (source is None or source.link != cite["url"]
                or answer["answer"] not in " ".join(source.text.split())):
            raise ValueError(f"Unverified quote for {q.id}")

    return reference_passages(q, row, chunks)


def card(q, row, answer, evidence):
    link = ""
    if answer["citations"]:
        url = escape(answer["citations"][0]["url"])
        link = f'<a href="{url}" target="_blank" rel="noreferrer">Check returned source ↗</a>'
    passages = "".join(passage(c) for c in evidence)
    choices = "".join(f"<option>{grade}</option>" for grade in GRADES)
    return f"""
    <article id="{escape(q.id)}">
      <small>{escape(q.id)}</small><h2>{escape(q.text)}</h2>
      <blockquote>{escape(answer['answer'])}</blockquote>{link}
      <details><summary>Reference facts and passages</summary>
        <p>{escape(row['expected_facts'])}</p>{passages}</details>
      <label>Your grade <select><option value="">Pending</option>{choices}</select></label>
      <label>Note <input placeholder="Corrections or other supporting sections"></label>
      <details><summary>Assistant’s draft grade</summary>
        <p><b>{escape(row['draft_grade'])}</b> — {escape(row['reason'])}</p></details>
    </article>"""


def render(folder: Path, home: Path, audit: Path, output: Path):
    corpus, rows = read_review(folder)
    records = load_chunks(home)
    if fingerprint(records) != corpus:
        raise ValueError("The cached passages do not match this review")
    chunks = {c.chunk_id: c for c in records}
    answers = {}
    with audit.open(encoding="utf-8") as stream:
        for answer in map(json.loads, stream):
            if answer["split"] != "development":
                continue
            if answer["id"] in answers:
                raise ValueError("Duplicate development answer")
            answers[answer["id"]] = answer
    if answers.keys() != {q.id for q, _ in rows}:
        raise ValueError("Expected exactly one answer per development question")
    cards = []
    for q, row in rows:
        answer = answers[q.id]
        evidence = checked_evidence(q, row, answer, chunks, corpus)
        cards.append(card(q, row, answer, evidence))
    write_review(
        output, cards, split="development", name="development", corpus=corpus,
        title="Development review", heading="Does the quote answer the question?",
        instructions="""Grade the displayed answer on its own. Check the reference for supporting facts.
Use <b>sufficient</b> for a usable answer, <b>partial</b> for missing steps, <b>miss</b> for an
unhelpful or wrong answer, and <b>abstained</b> when no quote was offered.""",
    )
    return Counter(row["draft_grade"] for _, row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    home = data_dir()
    grades = render(Path("benchmarks"), home, home / "runs" / "answers-native.jsonl", args.output)
    print(f"Verified {sum(grades.values())} rows. Draft grades: {dict(grades)}")
    print(args.output.resolve())

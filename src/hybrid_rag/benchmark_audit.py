"""Check the historical benchmark and review its unsupported questions offline."""

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import replace
from html import escape
from pathlib import Path

from . import development_review, evaluation_review
from .config import data_dir
from .corpus import digest
from .evaluation import questions
from .retrieval import Engine
from .review_page import passage, reference_passages, write_review

REFERENCE_FILES = {
    "benchmarks/development.tsv", "benchmarks/evaluation.tsv", "benchmarks/unanswerable.tsv",
    "benchmarks/page_ranks.tsv", "benchmarks/results.json", "configs/snapshot.json",
}
CATEGORIES = {"private_technical", "private_other", "external_event", "out_of_scope"}
GRADES = {"abstained": "correct_abstention", "quoted": "irrelevant_quote"}
PASSAGES_SHA256 = "4ab8418abf741a551d925bd970112cbc717db6e0fcd14af2b842431ba826dabf"


def passage_digest(chunks):
    """Bind the stored text and metadata after validation, excluding the acquisition date."""
    records = (c.model_dump_json(exclude={"document": {"retrieved"}}) for c in chunks)
    return digest("\n".join(records).encode())


def check_manifest(root: Path):
    manifest = json.loads((root / "benchmarks/reference_manifest.json").read_text(encoding="utf-8"))
    if manifest.keys() != REFERENCE_FILES:
        raise ValueError("Unexpected reference manifest membership")
    for name, checksum in manifest.items():
        # Match the experiment's UTF-8 hashes with LF line endings on all platforms.
        if digest((root / name).read_text(encoding="utf-8").encode()) != checksum:
            raise ValueError(f"Changed historical file {name}")


def read_reviews(root: Path):
    check_manifest(root)
    folder = root / "benchmarks"
    data = questions(folder)
    corpus, dev = development_review.read_review(folder)
    evaluation = []
    for batch in evaluation_review.BATCHES:
        _, rows = evaluation_review.read_review(folder, batch)
        evaluation.extend(rows)
    if [q for q, _ in evaluation] != data["evaluation"]:
        raise ValueError("Evaluation reviews must cover the split exactly once")
    with (folder / "unanswerable_review.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    unknown = data["unanswerable"]
    if len(unknown) != 20 or [r["query_id"] for r in rows] != [q.id for q in unknown]:
        raise ValueError("Missing, duplicate or out-of-order unsupported review")
    for row in rows:
        if (row["category"] not in CATEGORIES or row["draft_grade"] not in GRADES.values()
                or not row["reason"].strip() or not re.fullmatch("[0-9a-f]{64}", row["answer_sha256"])):
            raise ValueError(f"Invalid unsupported review for {row['query_id']}")
    return corpus, dev, evaluation, list(zip(unknown, rows))


def check_references(dev, evaluation, chunks):
    """Check explicit reference labels separately from passages exposed by retrieval."""
    dev_ids = {c.chunk_id for q, row in dev for c in reference_passages(q, row, chunks)}
    dev_pages = {q.page for q, _ in dev}
    eval_ids = {}
    for q, row in evaluation:
        page = row.get("reference_page", q.page)
        if page in dev_pages:
            raise ValueError(f"Development page used as evaluation evidence for {q.id}")
        for c in reference_passages(replace(q, page=page), row, chunks):
            if c.chunk_id in dev_ids:
                raise ValueError(f"Cross-split reference passage for {q.id}")
            eval_ids[c.chunk_id] = q.id
        if not set(row["hybrid_top5"].split(",")).issubset(chunks):
            raise ValueError(f"Missing hybrid passage for {q.id}")
    return eval_ids


def read_answers(path, dev, unknown):
    expected = {q.id: "development" for q, _ in dev}
    expected.update({q.id: "unanswerable" for q, _ in unknown})
    answers = {}
    with path.open(encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            key = record["id"]
            if key in answers or key not in expected or expected[key] != record["split"]:
                raise ValueError(f"Unexpected or duplicate answer for {key}")
            answers[key] = record
    if answers.keys() != expected.keys():
        raise ValueError("Incomplete answer audit")
    return answers


def check_unknown(q, row, answer, corpus):
    payload = [answer["id"], answer["status"], answer["answer"], answer["citations"]]
    if (answer["id"] != q.id or answer["split"] != "unanswerable" or answer["mode"] != "bm25"
            or answer["corpus"] != corpus or GRADES.get(answer["status"]) != row["draft_grade"]
            or digest(json.dumps(payload, sort_keys=True).encode()) != row["answer_sha256"]):
        raise ValueError(f"Wrong unsupported audit record for {q.id}")
    if answer["status"] == "abstained":
        if answer["citations"] or answer["answer"] != "Insufficient evidence in this collection.":
            raise ValueError(f"Invalid abstention for {q.id}")
    elif len(answer["citations"]) != 1:
        raise ValueError(f"Expected one quote for {q.id}")


def citation_rank(answer, retrieved):
    if not answer["citations"]:
        return None
    cite = answer["citations"][0]
    for i, c in enumerate(retrieved, 1):
        if (c.chunk_id == cite["chunk_id"] and c.link == cite["url"]
                and c.section == cite["section"] and c.document.title == cite["title"]
                and answer["answer"].strip() and answer["answer"] in " ".join(c.text.split())):
            return i
    raise ValueError(f"Unverified BM25 quotation for {answer['id']}")


def card(q, row, answer, retrieved, rank):
    sources = "".join(passage(c, f"Rank {i} · ") for i, c in enumerate(retrieved, 1))
    cite = f"<p>The saved quote came from rank {rank} in the replay.</p>" if rank else ""
    return f"""
    <article id="{escape(q.id)}">
      <small>{escape(q.id)}</small><h2>{escape(q.text)}</h2>
      <blockquote>{escape(answer['answer'])}</blockquote>{cite}
      <details><summary>BM25 replay passages</summary>{sources}</details>
      <label>Your grade <select><option value="">Pending</option>
        <option>correct_abstention</option><option>irrelevant_quote</option>
        <option>review_label</option></select></label>
      <label>Note <input placeholder="Missing evidence or a supporting source"></label>
      <details><summary>Assistant’s draft judgment</summary>
        <p><b>{escape(row['draft_grade'])}</b> · {escape(row['category'])}</p>
        <p>{escape(row['reason'])}</p></details>
    </article>"""


def audit(root: Path, home: Path, output: Path | None = None):
    corpus, dev, evaluation, unknown = read_reviews(root)
    engine = Engine(home)
    if engine.key != corpus or passage_digest(engine.chunks) != PASSAGES_SHA256:
        raise ValueError("Wrong benchmark corpus")
    chunks = {c.chunk_id: c for c in engine.chunks}
    snapshot = json.loads((root / "configs/snapshot.json").read_text(encoding="utf-8"))
    if ({q.page for q, _ in dev + evaluation} != {c.document.document_id for c in engine.chunks}
            or {c.document.url for c in engine.chunks} != snapshot.keys()):
        raise ValueError("Unexpected benchmark pages")
    if any(c.document.sha256 != snapshot[c.document.url] for c in engine.chunks):
        raise ValueError("Unexpected document checksum")
    eval_ids = check_references(dev, evaluation, chunks)
    answers = read_answers(home / "runs/answers-native.jsonl", dev, unknown)
    cards, shared_quotes = [], []
    for q, row in dev + unknown:
        answer = answers[q.id]
        if q.page == "-":
            check_unknown(q, row, answer, corpus)
        else:
            development_review.checked_evidence(q, row, answer, chunks, corpus)
        results, _ = engine.search(q.text, "bm25", k=5)
        retrieved = [r.chunk for r in results]
        rank = citation_rank(answer, retrieved)
        if q.page == "-":
            cards.append(card(q, row, answer, retrieved, rank))
        elif rank and (key := retrieved[rank - 1].chunk_id) in eval_ids:
            shared_quotes.append((q.id, eval_ids[key]))

    counts = {name: dict(Counter(a["status"] for a in answers.values() if a["split"] == name))
              for name in ("development", "unanswerable")}
    results = json.loads((root / "benchmarks/results.json").read_text(encoding="utf-8"))
    if counts != results["answer_status"]:
        raise ValueError("Answer totals disagree with the reference run")
    if output:
        write_review(
            output, cards, split="unanswerable", name="unanswerable", corpus=corpus,
            title="Unsupported questions", heading="Should the system have abstained?",
            instructions="""Judge the saved response against the question. Choose
<b>correct_abstention</b> for a justified refusal to answer, <b>irrelevant_quote</b>
for a quotation that does not establish the requested fact or <b>review_label</b>
if the collection might support the question. Cite supporting evidence in the note.""",
        )
    return {"questions": len(dev) + len(evaluation) + len(unknown), "answer_status": counts,
            "development_quotes_in_evaluation_references": shared_quotes,
            "unsupported_by_category": dict(Counter(r["category"] for _, r in unknown))}


def screen(root: Path, home: Path):
    """Return candidates for reading. Similarity alone cannot determine duplicate intent."""
    import numpy as np

    from .index import encode, encoder

    _, dev, evaluation, unknown = read_reviews(root)
    rows = dev + evaluation + unknown
    model = encoder(home)
    vectors = encode(model, [q.text for q, _ in rows])
    scores = vectors @ vectors.T
    pairs = [(rows[i][0].id, rows[j][0].id, round(float(scores[i, j]), 3))
             for i, j in zip(*np.triu_indices(len(rows), 1)) if scores[i, j] >= 0.55]
    facts = encode(model, [r["expected_facts"] for _, r in dev + evaluation])
    cross = facts[:len(dev)] @ facts[len(dev):].T
    candidates = [(dev[i][0].id, evaluation[j][0].id, round(float(cross[i, j]), 3))
                  for i, j in zip(*np.where(cross >= 0.55))]
    return {"question_pairs": pairs, "cross_split_fact_pairs": candidates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Create a private unsupported-question review page")
    parser.add_argument("--screen", action="store_true", help="Compare intents with the cached encoder")
    args = parser.parse_args()
    root, home = Path.cwd(), data_dir()
    report = audit(root, home, args.output)
    if args.screen:
        report["screen"] = screen(root, home)
    print(json.dumps(report, indent=2))

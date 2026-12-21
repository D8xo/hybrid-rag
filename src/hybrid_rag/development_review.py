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

    ids = row["evidence_ids"].split(",")
    evidence = [chunks.get(key) for key in ids]
    if len(ids) != len(set(ids)) or any(c is None or c.document.document_id != q.page for c in evidence):
        raise ValueError(f"Missing, duplicate or wrong-page evidence for {q.id}")
    if list(dict.fromkeys(c.link for c in evidence)) != row["source_urls"].split():
        raise ValueError(f"Source mismatch for {q.id}")
    return evidence


def card(q, row, answer, evidence):
    link = ""
    if answer["citations"]:
        url = escape(answer["citations"][0]["url"])
        link = f'<a href="{url}" target="_blank" rel="noreferrer">Check returned source ↗</a>'
    passages = "".join(
        f'<h4><a href="{escape(c.link)}" target="_blank" rel="noreferrer">'
        f'{escape(c.section)} · {c.position}</a></h4><pre>{escape(c.text)}</pre>'
        for c in evidence
    )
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
    with output.open("x", encoding="utf-8") as file:
        file.write(PAGE.replace("CORPUS_ID", corpus) + "".join(cards) + "</main></body></html>")
    return Counter(row["draft_grade"] for _, row in rows)


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hybrid RAG · Development review</title>
<style>
body{margin:0;background:#eef4f4;color:#142d36;font:16px/1.55 system-ui}
main{max-width:850px;margin:auto;padding:18px} h1,h2{line-height:1.2}
article{padding:24px;background:white;margin:20px 0;border:1px solid #cededc;border-radius:14px}
small,summary,a{color:#09665d;font-weight:600} details{margin:16px 0}
button,summary{cursor:pointer} blockquote{margin:10px 0;padding:14px;background:#f0f5fa}
pre,blockquote{white-space:pre-wrap;overflow-wrap:anywhere} pre{font-size:14px}
nav{position:sticky;top:0;padding:12px 0;background:#eef4f4;border-bottom:1px solid #afc9c7}
input,select,button{padding:8px;font:inherit;max-width:90%;border:1px solid #90afad;border-radius:6px}
label{display:inline-block;margin:6px 10px 6px 0} button{background:#09665d;color:white}
</style>
<body><main><small>HYBRID RAG / DEVELOPMENT</small><h1>Does the quote answer the question?</h1>
<p>Grade the displayed answer on its own. Check the reference for supporting facts.
Use <b>sufficient</b> for a usable answer, <b>partial</b> for missing steps, <b>miss</b> for an
unhelpful or wrong answer, and <b>abstained</b> when no quote was offered.</p>
<p>Selections stay on this page. Save your review before closing or refreshing.
The export includes your decisions only. Pending rows stay pending.</p>
<nav><button type="button" onclick="saveReview()">Save review as JSON</button>
<span id="count">0 of 50 graded</span></nav>
<script>
function decisions() {
  return Array.from(document.querySelectorAll('article'), a => ({
    id:a.id, grade:a.querySelector('select').value || null, note:a.querySelector('input').value
  }));
}
document.addEventListener('change', () => {
  const rows=decisions();
  document.getElementById('count').textContent=rows.filter(r=>r.grade).length+' of '+rows.length+' graded';
});
function saveReview() {
  const data=JSON.stringify({split:'development',corpus:'CORPUS_ID',rows:decisions()},null,2);
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([data],{type:'application/json'}));
  a.download='development-decisions.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    home = data_dir()
    grades = render(Path("benchmarks"), home, home / "runs" / "answers-native.jsonl", args.output)
    print(f"Verified {sum(grades.values())} rows. Draft grades: {dict(grades)}")
    print(args.output.resolve())

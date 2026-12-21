import csv
from collections import Counter
from pathlib import Path
from shutil import copyfile

import pytest
from bs4 import BeautifulSoup

from hybrid_rag.evaluation import Question
from hybrid_rag.evaluation_review import card, read_review, render, validate_row
from hybrid_rag.review_page import write_review

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"


def test_reference_batch_and_draft_support():
    corpus, rows = read_review(FOLDER)
    assert len(corpus) == 64 and len(rows) == 80
    assert sum(len(r["evidence_ids"].split(",")) for _, r in rows) == 114
    assert Counter(r["draft_support"] for _, r in rows) == {
        "sufficient": 73, "partial": 3, "miss": 4,
    }
    with (FOLDER / "page_ranks.tsv").open(encoding="utf-8") as stream:
        ranks = {r["query_id"]: r["hybrid_top20"] for r in csv.DictReader(stream, delimiter="\t")}
    misses = {q.id: r["draft_support"] for q, r in rows if ranks[q.id] not in {"1", "2", "3", "4", "5"}}
    assert misses == {"python-36": "miss", "pandas-26": "partial", "pandas-40": "miss"}
    assert {q.id for q, r in rows if r["draft_support"] == "miss"} - misses.keys() == {
        "python-27", "pandas-12",
    }


@pytest.mark.parametrize("change", [
    {"support_ranks": "0"}, {"support_ranks": "6"}, {"support_ranks": "1,1"},
    {"support_ranks": "2,1"}, {"support_ranks": "-"}, {"draft_support": "miss"},
    {"draft_support": "partial", "note": ""}, {"draft_support": "abstained"},
    {"hybrid_top5": ",".join(["a" * 64] * 5)}, {"evidence_ids": "unknown"},
])
def test_invalid_support_or_evidence(change):
    _, rows = read_review(FOLDER)
    with pytest.raises(ValueError):
        validate_row({**rows[0][1], **change})


@pytest.mark.parametrize("change", ["questions", "row", "order"])
def test_review_rejects_changed_inputs(tmp_path, change):
    for name in ("development.tsv", "evaluation.tsv", "unanswerable.tsv",
                 "results.json", "python_pandas_review.tsv"):
        copyfile(FOLDER / name, tmp_path / name)
    review = tmp_path / "python_pandas_review.tsv"
    lines = review.read_text(encoding="utf-8").splitlines()
    if change == "questions":
        with (tmp_path / "evaluation.tsv").open("a", encoding="utf-8") as file:
            file.write("\n")
        message = "Evaluation questions"
    elif change == "row":
        lines[1] = lines[2]
        message = "duplicate"
    else:
        fields = lines[1].split("\t")
        ids = fields[-1].split(",")
        ids[3], ids[4] = ids[4], ids[3]
        fields[-1] = ",".join(ids)
        lines[1] = "\t".join(fields)
        message = "Hybrid rankings"
    review.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_review(tmp_path)


def test_review_rejects_wrong_corpus_before_writing(corpus):
    output = corpus / "review.html"
    with pytest.raises(ValueError, match="cached passages"):
        render(FOLDER, corpus, output)
    assert not output.exists()


def test_independent_grades_and_alternative_evidence(chunk, tmp_path):
    q = Question("python-11", chunk.document.document_id, "<script>unsafe()</script>")
    row = read_review(FOLDER)[1][0][1]
    row = {**row, "source_urls": chunk.link, "evidence_ids": chunk.chunk_id}
    chunks = {chunk.chunk_id: chunk}
    with pytest.raises(ValueError, match="Missing retrieved"):
        card(q, row, chunks)
    for key in row["hybrid_top5"].split(","):
        doc = chunk.document.model_copy(update={"document_id": "python/asyncio"})
        chunks[key] = chunk.model_copy(update={"chunk_id": key, "document": doc, "text": "<img>"})
    output = tmp_path / "review.html"
    options = dict(split="evaluation", name="python-pandas", corpus="a" * 64,
                   title="Review", heading="Question", instructions="Read all five.")
    cards = [card(q, row, chunks)]
    write_review(output, cards, **options)
    page = BeautifulSoup(output.read_text(encoding="utf-8"), "html.parser")
    assert page.h2.text == q.text and not page.find("img") and len(page.find_all("script")) == 1
    assert len(page.article.details.select("pre")) == 5
    assert page.select_one("select option")["value"] == ""
    assert not page.select("option[selected], details[open]")
    assert "0 of 1 graded" in page.nav.text
    with pytest.raises(FileExistsError):
        write_review(output, [], **options)

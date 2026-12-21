import csv
from collections import Counter
from pathlib import Path
from shutil import copyfile

import pytest
from bs4 import BeautifulSoup

from hybrid_rag.evaluation import Question, questions
from hybrid_rag.evaluation_review import card, read_review, render, validate_row
from hybrid_rag.review_page import write_review

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"
SECOND_BATCH = "postgres-spark-airflow"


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


def test_two_batches_cover_evaluation_once():
    corpus, first = read_review(FOLDER)
    other_corpus, second = read_review(FOLDER, SECOND_BATCH)
    assert corpus == other_corpus
    assert [q for q, _ in first + second] == questions(FOLDER)["evaluation"]
    assert len(second) == 120
    assert sum(len(r["evidence_ids"].split(",")) for _, r in second) == 153
    assert Counter(r["draft_support"] for _, r in second) == {
        "sufficient": 102, "partial": 13, "miss": 5,
    }
    assert {q.id: r["reference_page"] for q, r in second if r["reference_page"] != q.page} == {
        "postgres-14": "postgres/sql-explain",
        "spark-24": "spark/configuration",
        "airflow-17": "airflow/howto/connection",
    }


def test_page_misses_can_still_supply_evidence():
    _, rows = read_review(FOLDER, SECOND_BATCH)
    with (FOLDER / "page_ranks.tsv").open(encoding="utf-8") as stream:
        ranks = {r["query_id"]: r["hybrid_top20"] for r in csv.DictReader(stream, delimiter="\t")}
    assert {q.id: (r["draft_support"], r["support_ranks"]) for q, r in rows
            if ranks[q.id] not in {"1", "2", "3", "4", "5"}} == {
        "postgres-17": ("miss", "-"), "postgres-37": ("sufficient", "1"),
        "spark-18": ("miss", "-"), "spark-22": ("partial", "2"),
        "airflow-29": ("partial", "3"),
    }


def test_alternate_reference_does_not_change_benchmark_page(chunk):
    q, row = next((q, r) for q, r in read_review(FOLDER, SECOND_BATCH)[1] if q.id == "spark-24")
    key = row["evidence_ids"]
    doc = chunk.document.model_copy(update={"document_id": row["reference_page"]})
    reference = chunk.model_copy(update={"document": doc, "chunk_id": key})
    row = {**row, "source_urls": reference.link}
    chunks = {z: chunk for z in row["hybrid_top5"].split(",")}
    page = BeautifulSoup(card(q, row, {**chunks, key: reference}), "html.parser")
    assert [tag.text for tag in page.select("code")] == [q.page, "spark/configuration"]
    assert q.page == "spark/sql-pyspark-pandas-with-arrow"
    with pytest.raises(ValueError, match="wrong-page"):
        card(q, row, {**chunks, key: chunk})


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


@pytest.mark.parametrize("batch,change", [
    ("python-pandas", "questions"), ("python-pandas", "row"), ("python-pandas", "order"),
    (SECOND_BATCH, "row"), (SECOND_BATCH, "order"), (SECOND_BATCH, "reference"),
])
def test_review_rejects_changed_inputs(tmp_path, batch, change):
    filename = f"{batch.replace('-', '_')}_review.tsv"
    for name in ("development.tsv", "evaluation.tsv", "unanswerable.tsv",
                 "results.json", filename):
        copyfile(FOLDER / name, tmp_path / name)
    review = tmp_path / filename
    lines = review.read_text(encoding="utf-8").splitlines()
    if change == "questions":
        with (tmp_path / "evaluation.tsv").open("a", encoding="utf-8") as file:
            file.write("\n")
        message = "Evaluation questions"
    elif change == "row":
        lines[1] = lines[2]
        message = "duplicate"
    elif change == "reference":
        lines = [line.replace("spark/configuration", "spark/monitoring") for line in lines]
        message = "Unexpected reference"
    else:
        fields = lines[1].split("\t")
        ids = fields[-1].split(",")
        ids[3], ids[4] = ids[4], ids[3]
        fields[-1] = ",".join(ids)
        lines[1] = "\t".join(fields)
        message = "Hybrid rankings"
    review.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_review(tmp_path, batch)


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

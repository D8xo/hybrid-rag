import json
from collections import Counter
from datetime import date
from pathlib import Path
from shutil import copyfile

import pytest
from bs4 import BeautifulSoup

from hybrid_rag import benchmark_audit as audit
from hybrid_rag.corpus import digest
from hybrid_rag.evaluation import Question

ROOT = Path(__file__).resolve().parents[1]


def test_historical_sets_and_unsupported_drafts():
    _, dev, evaluation, unknown = audit.read_reviews(ROOT)
    assert [len(rows) for rows in (dev, evaluation, unknown)] == [50, 200, 20]
    assert len({q.page for q, _ in dev + evaluation}) == 250
    assert all(q.page == "-" for q, _ in unknown)
    assert Counter(r["category"] for _, r in unknown) == {
        "private_technical": 7, "private_other": 3, "external_event": 8, "out_of_scope": 2,
    }
    assert [q.id for q, r in unknown if r["draft_grade"] == "irrelevant_quote"] == [
        "unknown-2", "unknown-3", "unknown-8",
    ]


@pytest.fixture
def archive(tmp_path):
    for name in (*audit.REFERENCE_FILES, "benchmarks/reference_manifest.json",
                 "benchmarks/development_review.tsv", "benchmarks/python_pandas_review.tsv",
                 "benchmarks/postgres_spark_airflow_review.tsv", "benchmarks/unanswerable_review.tsv"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def test_manifest_normalizes_newlines_and_rejects_changed_question(archive):
    path = archive / "benchmarks/unanswerable.tsv"
    text = path.read_text(encoding="utf-8")
    path.write_bytes(text.replace("\n", "\r\n").encode())
    audit.check_manifest(archive)
    path.write_bytes(text.replace("laptop", "desktop").encode())
    with pytest.raises(ValueError, match="Changed historical"):
        audit.check_manifest(archive)


def test_manifest_must_list_all_files(archive):
    (archive / "benchmarks/reference_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="membership"):
        audit.check_manifest(archive)


@pytest.mark.parametrize("before,after", [
    ("unknown-1\t", "unknown-2\t"), ("private_technical", "typo"),
    ("correct_abstention", "approved"),
])
def test_unsupported_review_validation(archive, before, after):
    path = archive / "benchmarks/unanswerable_review.tsv"
    path.write_text(path.read_text(encoding="utf-8").replace(before, after, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported review"):
        audit.read_reviews(archive)


def test_passage_hash_binds_text_but_ignores_download_date(chunk):
    later = chunk.document.model_copy(update={"retrieved": date(2026, 12, 21)})
    changed = chunk.model_copy(update={"text": "changed"})
    original = audit.passage_digest([chunk])
    assert audit.passage_digest([chunk.model_copy(update={"document": later})]) == original
    assert changed.chunk_id == chunk.chunk_id and audit.passage_digest([changed]) != original


def test_reference_page_leakage_is_rejected(chunk):
    q = Question("dev", chunk.document.document_id, "Why?")
    row = {"evidence_ids": chunk.chunk_id, "source_urls": chunk.link}
    target = Question("eval", "python/asyncio", "How?")
    with pytest.raises(ValueError, match="Development page"):
        audit.check_references([(q, row)], [(target, {"reference_page": q.page})],
                               {chunk.chunk_id: chunk})


@pytest.fixture
def sample(chunk):
    q = Question("unknown", "-", "Which <script> is running?")
    cite = {"chunk_id": chunk.chunk_id, "url": chunk.link, "section": chunk.section,
            "title": chunk.document.title}
    result = {"id": q.id, "status": "quoted", "answer": chunk.text, "citations": [cite],
              "split": "unanswerable", "mode": "bm25", "corpus": "test"}
    payload = [q.id, "quoted", chunk.text, [cite]]
    row = {"answer_sha256": digest(json.dumps(payload, sort_keys=True).encode()),
           "draft_grade": "irrelevant_quote", "category": "private_technical", "reason": "No logs"}
    return q, row, result


@pytest.mark.parametrize("field", ["id", "status", "mode", "split", "corpus", "answer"])
def test_wrong_unsupported_answer_is_rejected(sample, field):
    q, row, result = sample
    with pytest.raises(ValueError, match="Wrong unsupported"):
        audit.check_unknown(q, row, {**result, field: "changed"}, "test")


def test_malformed_abstention_even_with_matching_checksum(sample):
    q, row, result = sample
    result["status"] = "abstained"
    payload = [q.id, "abstained", result["answer"], result["citations"]]
    row.update(draft_grade="correct_abstention",
               answer_sha256=digest(json.dumps(payload, sort_keys=True).encode()))
    with pytest.raises(ValueError, match="Invalid abstention"):
        audit.check_unknown(q, row, result, "test")


def test_quote_must_come_from_replayed_results(sample, chunk):
    q, row, result = sample
    audit.check_unknown(q, row, result, "test")
    assert audit.citation_rank(result, [chunk]) == 1
    with pytest.raises(ValueError, match="Unverified"):
        audit.citation_rank(result, [])
    with pytest.raises(ValueError, match="Unverified"):
        audit.citation_rank({**result, "answer": "Unsupported text"}, [chunk])
    html = BeautifulSoup(audit.card(q, row, result, [chunk], 1), "html.parser")
    assert html.h2.text == q.text and not html.select("script, option[selected], details[open]")
    assert html.select_one("select option")["value"] == ""
    assert html.pre.text == chunk.text


def test_duplicate_or_incomplete_logs_are_rejected(tmp_path, sample):
    q, row, result = sample
    path = tmp_path / "audit.jsonl"
    for count in (0, 2):
        path.write_text((json.dumps(result) + "\n") * count, encoding="utf-8")
        with pytest.raises(ValueError, match="duplicate|Incomplete"):
            audit.read_answers(path, [], [(q, row)])

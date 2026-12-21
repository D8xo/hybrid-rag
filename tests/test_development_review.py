import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

from hybrid_rag.corpus import digest
from hybrid_rag.development_review import card, checked_evidence, read_review
from hybrid_rag.evaluation import Question

FOLDER = Path(__file__).resolve().parents[1] / "benchmarks"


def test_frozen_development_review():
    corpus, rows = read_review(FOLDER)
    assert len(corpus) == 64
    assert Counter(r["draft_grade"] for _, r in rows) == {
        "sufficient": 11, "partial": 11, "miss": 22, "abstained": 6,
    }
    assert sum(len(row["evidence_ids"].split(",")) for _, row in rows) == 70
    for _, row in rows:
        for key in [row["answer_sha256"], *row["evidence_ids"].split(",")]:
            assert len(key) == 64 and int(key, 16) > 0
        assert all(url.startswith("https://") for url in row["source_urls"].split())


@pytest.fixture
def sample(chunk):
    q = Question("demo", chunk.document.document_id, "What is a join? <script>bad()</script>")
    citations = [{"chunk_id": chunk.chunk_id, "url": chunk.link}]
    answer = {"id": q.id, "split": "development", "mode": "bm25", "corpus": "demo",
              "status": "quoted", "answer": chunk.text, "citations": citations}
    payload = [q.id, "quoted", chunk.text, citations]
    row = {"draft_grade": "partial", "evidence_ids": chunk.chunk_id, "source_urls": chunk.link,
           "answer_sha256": digest(json.dumps(payload, sort_keys=True).encode()),
           "expected_facts": "Match rows", "reason": "Example"}
    return q, row, answer, {chunk.chunk_id: chunk}


def test_review_escapes_content_and_does_not_pregrade(sample):
    q, row, answer, chunks = sample
    evidence = checked_evidence(*sample, "demo")
    html = BeautifulSoup(card(q, row, answer, evidence), "html.parser")
    assert html.h2.get_text() == q.text and not html.find("script")
    assert html.select_one("select option")["value"] == ""
    assert not html.select("option[selected], details[open]")
    assert html.find("blockquote").get_text() == answer["answer"]
    assert [a["href"] for a in html.find_all("a")] == [evidence[0].link] * 2


@pytest.mark.parametrize("field", ["split", "mode", "corpus", "id", "answer", "status"])
def test_changed_audit_is_rejected(sample, field):
    q, row, answer, chunks = sample
    with pytest.raises(ValueError, match="Wrong audit"):
        checked_evidence(q, row, {**answer, field: "changed"}, chunks, "demo")


def test_reference_page_and_anchor_must_match(sample):
    q, row, answer, chunks = sample
    with pytest.raises(ValueError, match="wrong-page"):
        checked_evidence(replace(q, page="python/asyncio"), row, answer, chunks, "demo")
    with pytest.raises(ValueError, match="Source mismatch"):
        checked_evidence(q, {**row, "source_urls": "https://example.org/"}, answer, chunks, "demo")
    with pytest.raises(ValueError, match="Unverified quote"):
        checked_evidence(q, row, answer, {}, "demo")

"""A shared retrieval pipeline. The keyword path never imports the ML stack."""

import json
from functools import cached_property
from pathlib import Path

from . import index, lexical
from .generation import LocalGenerator, safe_rewrite
from .ingestion import load_chunks
from .models import model_dir
from .schemas import SearchResult

MODES = ("bm25", "dense", "hybrid", "rerank")


class Engine:
    def __init__(self, home: Path):
        self.home = home
        self.chunks = load_chunks(home)
        self.key = index.fingerprint(self.chunks)
        data = json.loads((home / "bm25.json").read_text(encoding="utf-8"))
        if not self.chunks or data["key"] != self.key:
            raise ValueError("Rebuild BM25 after changing the corpus")
        self.postings = data["postings"]

    @cached_property
    def encoder(self):
        return index.encoder(self.home)

    @cached_property
    def dense(self):
        return index.load_dense(self.home, self.key, len(self.chunks))

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(str(model_dir(self.home, "reranker")), device="cpu",
                            local_files_only=True, max_length=384)

    @cached_property
    def generator(self):
        return LocalGenerator(model_dir(self.home, "generator"))

    def rank(self, query: str, mode: str = "bm25", depth: int = 20, rewrite: bool = False):
        query = query.strip()
        if mode not in MODES or not 1 <= depth <= 50:
            raise ValueError("Invalid retrieval mode or depth")
        if not query:
            return [], None
        expansion = safe_rewrite(query, lambda: self.generator.rewrite(query)) if rewrite else None
        searches = [query] + ([expansion] if expansion else [])
        rankings = []
        for text in searches:
            if mode != "dense":
                rankings.append(lexical.search(self.postings, text, 50))
            if mode != "bm25":
                dense = self.dense
                vector = index.encode(self.encoder, [text])
                scores, ids = dense.search(vector, min(50, len(self.chunks)))
                rankings.append([(int(i), float(s)) for i, s in zip(ids[0], scores[0])])
        ranked = rankings[0] if len(rankings) == 1 else lexical.rrf(*rankings)
        if mode == "rerank":
            candidates = [i for i, _ in ranked[:depth]]
            pairs = [(query, lexical.passage(self.chunks[i])) for i in candidates]
            scores = self.reranker.predict(pairs, batch_size=8, show_progress_bar=False)
            ranked = sorted(zip(candidates, map(float, scores)), key=lambda x: (-x[1], x[0]))
        return ranked, expansion

    def search(self, query: str, mode="bm25", k=5, **kwargs):
        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")
        ranked, expansion = self.rank(query, mode, **kwargs)
        return [SearchResult(chunk=self.chunks[i], score=s) for i, s in ranked[:k]], expansion

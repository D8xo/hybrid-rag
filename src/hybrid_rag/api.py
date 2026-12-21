"""Local HTTP interface. Load one immutable snapshot per process."""

from contextlib import asynccontextmanager
from importlib.util import find_spec
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .config import data_dir
from .generation import grounded_answer
from .models import MODELS, model_dir
from .retrieval import Engine


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["bm25", "dense", "hybrid", "rerank"] = "bm25"
    k: int = Field(default=5, ge=1, le=20)
    rewrite: bool = False


class Hit(BaseModel):
    chunk_id: str
    title: str
    section: str
    source: str
    version: str
    url: str
    text: str
    score: float


class Results(BaseModel):
    results: list[Hit]
    expansion: str | None


class Citation(BaseModel):
    chunk_id: str
    title: str
    section: str
    url: str


class Answer(Results):
    answer: str
    status: Literal["quoted", "abstained", "model_unavailable"]
    citations: list[Citation]


def create_app(home=None):
    folder = data_dir() if home is None else home
    lock = Lock()

    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.engine = Engine(folder)
        except (OSError, KeyError, ValueError):
            app.state.engine = None
        yield

    app = FastAPI(title="Hybrid RAG", lifespan=lifespan)

    @app.get("/health")
    def health():
        engine = app.state.engine
        return {
            "ready": engine is not None,
            "chunks": len(engine.chunks) if engine else 0,
            "corpus": engine.key if engine else None,
            "ml_installed": all(find_spec(m) is not None for m in
                                ("torch", "transformers", "sentence_transformers", "faiss")),
            "dense_file": (folder / "dense.npz").is_file(),
            "weight_files": {m: (model_dir(folder, m) / "model.safetensors").is_file()
                             for m in MODELS},
        }

    def run(request, answer=False):
        engine = app.state.engine
        if engine is None:
            raise HTTPException(503, "Build the corpus and BM25 index, then restart the API.")
        try:
            # One CPU inference at a time avoids duplicate model loads and thread contention.
            with lock:
                rows, expansion = engine.search(request.query, request.mode, request.k,
                                                rewrite=request.rewrite)
                hits = []
                for result in rows:
                    chunk = result.chunk
                    hits.append(Hit(chunk_id=chunk.chunk_id, source=chunk.document.source,
                                    title=chunk.document.title, version=chunk.document.version,
                                    url=chunk.link, section=chunk.section, text=chunk.text,
                                    score=result.score))
                if answer:
                    output = grounded_answer(request.query, rows, engine.generator.answer)
                    return Answer(results=hits, expansion=expansion, **output)
                return Results(results=hits, expansion=expansion)
        except (OSError, ImportError, RuntimeError, ValueError, KeyError) as exc:
            raise HTTPException(503, "Requested index or model unavailable. Check local assets.") from exc

    @app.post("/search", response_model=Results)
    def search(request: Request):
        return run(request)

    @app.post("/ask", response_model=Answer)
    def ask(request: Request):
        return run(request, answer=True)

    return app


app = create_app()

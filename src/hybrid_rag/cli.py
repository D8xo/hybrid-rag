"""Explicit commands keep downloading, indexing and serving separate."""

import argparse
import json
from pathlib import Path

from . import index, models
from .config import data_dir
from .evaluation import EXPERIMENTS, answer_audit, benchmark
from .generation import grounded_answer
from .ingestion import ingest
from .retrieval import MODES, Engine


def main():
    parser = argparse.ArgumentParser(prog="hybrid-rag")
    parser.add_argument("--home", type=Path, help="Local artifacts directory")
    tasks = parser.add_subparsers(dest="task", required=True)
    fetch = tasks.add_parser("ingest", help="Acquire and parse versioned documentation")
    fetch.add_argument("--sources", type=Path, default=Path("configs/sources.txt"))
    fetch.add_argument("--lock", type=Path, help="Require matching page checksums")
    fetch.add_argument("--offline", action="store_true")
    build = tasks.add_parser("index")
    build.add_argument("--dense", action="store_true", help="Build embeddings instead of BM25")
    assets = tasks.add_parser("models")
    assets.add_argument("names", nargs="+", choices=list(models.MODELS))
    tasks.add_parser("compat")
    for command in ("search", "ask"):
        search = tasks.add_parser(command)
        search.add_argument("query")
        search.add_argument("--mode", choices=MODES, default="bm25")
        search.add_argument("-k", type=int, default=5, choices=range(1, 21))
        search.add_argument("--rewrite", action="store_true")
    run = tasks.add_parser("benchmark")
    run.add_argument("--split", choices=("development", "evaluation"), default="development")
    run.add_argument("--modes", choices=EXPERIMENTS, nargs="+", default=["bm25"])
    run.add_argument("--repeats", type=int, default=5)
    run.add_argument("--per-source", type=int, help="Restrict a development pilot to N per source")
    run.add_argument("--depth", type=int, choices=range(1, 51), default=20)
    run.add_argument("--name", required=True)
    run.add_argument("--folder", type=Path, default=Path("benchmarks"))
    audit = tasks.add_parser("audit")
    audit.add_argument("--mode", choices=MODES, default="bm25")
    audit.add_argument("--name", required=True)
    audit.add_argument("--folder", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    home = args.home.resolve() if args.home else data_dir()
    match args.task:
        case "ingest":
            result = ingest(home, args.sources, args.offline, args.lock)
        case "index":
            result = index.build(home, args.dense)
        case "models":
            result = {name: str(models.download(home, name)) for name in args.names}
        case "compat":
            result = models.compatibility(home)
        case "search" | "ask":
            engine = Engine(home)
            rows, expansion = engine.search(args.query, args.mode, args.k, rewrite=args.rewrite)
            result = {"expansion": expansion, "results": [
                {"url": r.chunk.link, "score": r.score, "text": r.chunk.text}
                for r in rows]}
            if args.task == "ask":
                result.update(grounded_answer(args.query, rows, engine.generator.answer))
        case "benchmark" | "audit":
            if not args.name.replace("-", "").replace("_", "").isalnum():
                parser.error("Use letters, numbers, hyphens or underscores for --name")
            if args.task == "benchmark":
                result = benchmark(Engine(home), args.folder, home / "runs" / f"{args.name}.json",
                                   args.split, args.modes, args.repeats, args.depth, args.per_source)
            else:
                result = answer_audit(Engine(home), args.folder, home / "runs" / f"{args.name}.jsonl",
                                      args.mode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

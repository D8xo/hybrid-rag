"""Extract sections, pack related blocks and write a deterministic JSONL corpus."""

import json
from math import ceil
import re
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from .config import SOURCES
from .corpus import acquire, digest, pages
from .schemas import Chunk, Document

CONTENT = {
    "python": "div.body[role=main]",
    "pandas": "article.bd-article",
    "spark": "#content",
    "airflow": "div.body[role=main]",
    "postgres": "#docContent",
}
TOKEN = re.compile(r"\w+|[^\w\s]")
HEADINGS = {f"h{i}" for i in range(1, 7)}


def extract(source: str, html: bytes):
    soup = BeautifulSoup(html.decode("utf-8"), "html.parser")
    main = soup.select_one(CONTENT[source])
    if main is None:
        raise ValueError(f"Missing {source} content container")
    for elem in main.select(
        "script, style, nav, footer, .headerlink, .toctree-wrapper, .sphinxsidebar, "
        ".navheader, .navfooter, .toc, .indexterm, .idlink, .viewcode-link, a.link[href^='#'] > span.icon"
    ):
        elem.decompose()
    heading = main.find(["h1", "h2"])
    if heading is None:
        raise ValueError(f"Missing {source} heading")
    title = heading.get_text(" ", strip=True).rstrip("# ").strip()
    path, sections, blocks = {}, [], []
    anchor = ""
    for tag in main.find_all([*HEADINGS, "p", "pre", "li", "dt", "tr"]):
        if tag.find_parent(["pre", "tr"]) or (tag.name == "li" and tag.find(["p", "ul", "ol", "pre"])):
            continue
        if tag.name == "tr":
            text = " | ".join(cell.get_text(" ", strip=True) for cell in tag.find_all(["th", "td"]))
        elif tag.name == "pre":
            text = tag.get_text().strip("\n")
        else:
            text = " ".join(tag.get_text(" ", strip=True).split())
        if not text.strip():
            continue
        if tag.name in HEADINGS:
            if blocks:
                sections.append((" / ".join(path.values()) or title, anchor, blocks))
                blocks = []
            level = int(tag.name[1])
            path = {k: v for k, v in path.items() if k < level}
            path[level] = text.rstrip("# ")
            parent = tag.find_parent(id=True)
            anchor = tag.get("id") or (parent.get("id") if parent and parent != main else "")
        elif not blocks or text != blocks[-1]:
            blocks.append(text)
    if blocks:
        sections.append((" / ".join(path.values()) or title, anchor, blocks))
    return title, sections


def pack(blocks: list[str], limit: int = 180):
    """Preserve block boundaries where possible. Split oversized blocks without dropping text."""
    if limit < 1:
        raise ValueError("Chunk budget must be positive")
    batch, size = [], 0
    for block in blocks:
        tokens = list(TOKEN.finditer(block))
        if not tokens:
            continue
        if size and size + len(tokens) > limit:
            yield "\n\n".join(batch), size
            batch, size = [], 0
        start = 0
        while len(tokens) - start > limit:
            # Balance the final two pieces so a code example cannot leave a tiny tail.
            left = len(tokens) - start
            end = start + ceil(left / ceil(left / limit))
            for cut in range(end, start + (end - start) * 3 // 4, -1):
                if "\n" in block[tokens[cut - 1].end():tokens[cut].start()]:
                    end = cut
                    break
            yield block[tokens[start].start():tokens[end].start()].rstrip(), end - start
            start = end
        batch.append(block[tokens[start].start():])
        size += len(tokens) - start
    if batch:
        yield "\n\n".join(batch), size


def iter_chunks(doc: Document, sections):
    seen = set()
    for section, anchor, blocks in sections:
        for text, count in pack(blocks):
            key = digest(f"{doc.document_id}\0{anchor}\0{section}\0{text}".encode())
            if key in seen or not any(c.isalnum() for c in text):
                continue
            seen.add(key)
            yield Chunk(document=doc, chunk_id=key, section=section, anchor=anchor,
                        text=text, token_count=count, position=len(seen) - 1)


def ingest(home: Path, manifest: Path, offline: bool = False, lock: Path | None = None):
    expected = json.loads(lock.read_text(encoding="utf-8")) if lock else None
    hashes, seen, counts = {}, set(), {}
    home.mkdir(parents=True, exist_ok=True)
    tmp = home / "chunks.jsonl.part"
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for source, path, url in pages(manifest):
            data, metadata = acquire(home, url, offline)
            hashes[url] = metadata["sha256"]
            if expected is not None and expected.get(url) != hashes[url]:
                raise ValueError(f"Snapshot mismatch for {url}")
            title, sections = extract(source, data)
            doc = Document(document_id=f"{source}/{path}", source=source, version=SOURCES[source][0],
                           title=title, url=url, retrieved=date.fromisoformat(metadata["retrieved"]),
                           sha256=metadata["sha256"])
            rows = list(iter_chunks(doc, sections))
            if not rows:
                raise ValueError(f"No usable content for {url}")
            fingerprint = digest("\n".join(c.text for c in rows).encode())
            if fingerprint in seen:
                raise ValueError(f"Duplicate page content at {url}")
            seen.add(fingerprint)
            for chunk in rows:
                out.write(chunk.model_dump_json() + "\n")
            counts[source] = counts.get(source, 0) + len(rows)
    if not seen or (expected is not None and hashes != expected):
        raise ValueError("Empty collection or different snapshot membership")
    tmp.replace(home / "chunks.jsonl")
    (home / "snapshot.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    return {"documents": len(seen), "chunks": sum(counts.values()), "by_source": counts}


def load_chunks(home: Path) -> list[Chunk]:
    with (home / "chunks.jsonl").open(encoding="utf-8") as handle:
        return [Chunk.model_validate_json(line) for line in handle]

"""Versioned HTTPS inputs, cached independently of index generation."""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import SOURCES


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def pages(manifest: Path):
    seen = set()
    for row in manifest.read_text(encoding="utf-8").splitlines():
        if not row or row.startswith("#"):
            continue
        source, path = row.split()
        if source not in SOURCES or not re.fullmatch(r"[\w./-]+", path) or ".." in path:
            raise ValueError(f"Invalid source record {row}")
        url = SOURCES[source][1] + path + ".html"
        if url in seen:
            raise ValueError(f"Duplicate source {url}")
        seen.add(url)
        yield source, path, url


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def acquire(home: Path, url: str, offline: bool = False) -> tuple[bytes, dict]:
    raw = home / "raw"
    key = digest(url.encode())
    body, manifest = raw / f"{key}.html", raw / f"{key}.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        data = body.read_bytes()
        if meta["url"] != url or meta["sha256"] != digest(data):
            raise ValueError(f"Changed cache entry for {url}")
        return data, meta
    if offline:
        raise FileNotFoundError(f"Uncached page {url}")
    if not any(url.startswith(base) for _, base in SOURCES.values()):
        raise ValueError("Source is outside the configured documentation sites")
    request = Request(url, headers={"User-Agent": "HybridRAG/0.1 (documentation research)"})
    time.sleep(0.5)
    try:
        with build_opener(NoRedirect).open(request, timeout=30) as response:
            if response.headers.get_content_type() != "text/html":
                raise ValueError(f"Expected HTML for {url}")
            data = response.read(8_000_001)
    except HTTPError as exc:
        raise OSError(f"HTTP {exc.code} for {url}") from exc
    if not data or len(data) > 8_000_000:
        raise ValueError(f"Invalid page size for {url}")
    raw.mkdir(parents=True, exist_ok=True)
    meta = {"url": url, "sha256": digest(data),
            "retrieved": datetime.now(timezone.utc).date().isoformat()}
    body.write_bytes(data)
    manifest.write_text(json.dumps(meta), encoding="utf-8")
    return data, meta

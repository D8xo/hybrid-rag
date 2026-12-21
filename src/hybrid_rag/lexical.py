"""A small inverted BM25 index with no machine learning dependencies."""

from collections import Counter, defaultdict
from heapq import nsmallest
from math import log1p
import re

from .schemas import Chunk

WORD = re.compile(r"[\w]+(?:\.[\w]+)*")
STOP = set("the how what do does is a an for and can of in my to i on are by which with from".split())


def tokens(text: str) -> list[str]:
    result = []
    for token in WORD.findall(text.casefold()):
        if token in STOP:
            continue
        result.append(token)
        if "_" in token or "." in token:
            result.extend(p for p in re.split("[._]+", token) if p and p not in STOP)
    return result


def passage(chunk: Chunk) -> str:
    return f"{chunk.document.source} {chunk.section}\n{chunk.text}"


def build(chunks: list[Chunk], k1=1.5, b=0.75) -> dict:
    if not chunks or not k1 > 0 or not 0 <= b <= 1:
        raise ValueError("Invalid corpus or BM25 parameters")
    rows = [Counter(tokens(passage(chunk))) for chunk in chunks]
    avg = sum(row.total() for row in rows) / len(rows) or 1
    df = Counter(word for row in rows for word in row)
    postings = defaultdict(list)
    for i, row in enumerate(rows):
        norm = k1 * (1 - b + b * row.total() / avg)
        for token, tf in row.items():
            idf = log1p((len(rows) - df[token] + 0.5) / (df[token] + 0.5))
            postings[token].append((i, idf * tf * (k1 + 1) / (tf + norm)))
    return dict(postings)


def search(postings: dict, query: str, k: int) -> list[tuple[int, float]]:
    totals = defaultdict(float)
    for token in dict.fromkeys(tokens(query)):
        for idx, weight in postings.get(token, ()):
            totals[idx] += weight
    return nsmallest(k, totals.items(), key=lambda x: (-x[1], x[0]))


def rrf(*rankings, constant: int = 60) -> list[tuple[int, float]]:
    if constant < 1:
        raise ValueError("Invalid rank constant")
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(dict.fromkeys(idx for idx, _ in ranking), 1):
            scores[idx] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))

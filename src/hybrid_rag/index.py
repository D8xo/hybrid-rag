"""Tie index rows and model revisions to one ordered corpus."""

import json
from pathlib import Path

from . import lexical
from .corpus import digest
from .ingestion import load_chunks
from .models import MODELS, model_dir


def fingerprint(chunks):
    return digest("\n".join(c.chunk_id for c in chunks).encode())


def encoder(home):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(model_dir(home, "encoder")), device="cpu",
                               local_files_only=True)


def encode(model, texts):
    """Average normalized windows if a passage exceeds the model's input budget."""
    import numpy as np

    limit = model.max_seq_length - model.tokenizer.num_special_tokens_to_add()
    ids = model.tokenizer(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    windows, owners = [], []
    for i, seq in enumerate(ids):
        if len(seq) <= limit:
            windows.append(texts[i])
            owners.append(i)
        else:
            # Leave room for minor differences when retokenizing subwords.
            for start in range(0, len(seq), limit - 10):
                windows.append(model.tokenizer.decode(seq[start:start + limit - 10]))
                owners.append(i)
    vectors = model.encode(windows, batch_size=32, show_progress_bar=False,
                           normalize_embeddings=True)
    pooled = np.zeros((len(texts), vectors.shape[1]), dtype="float32")
    np.add.at(pooled, owners, vectors)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(pooled).all() or (norms == 0).any():
        raise ValueError("Invalid embeddings")
    return pooled / norms


def build(home: Path, dense: bool = False):
    chunks = load_chunks(home)
    key = fingerprint(chunks)
    if not dense:
        postings = lexical.build(chunks)
        tmp = home / "bm25.part"
        tmp.write_text(json.dumps({"key": key, "postings": postings}, separators=(",", ":")),
                       encoding="utf-8")
        tmp.replace(home / "bm25.json")
        return {"rows": len(chunks), "terms": len(postings), "key": key}

    import faiss
    import numpy as np

    model = encoder(home)
    parts = []
    for start in range(0, len(chunks), 256):
        batch = [lexical.passage(c) for c in chunks[start:start + 256]]
        parts.append(encode(model, batch))
        print(f"Encoded {start + len(batch)} of {len(chunks)}", flush=True)
    vectors = np.concatenate(parts)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    # Persist plain floats, not executable objects or a native index from an untrusted file.
    tmp = home / "dense.part"
    with tmp.open("wb") as output:
        np.savez(output, key=key, revision=MODELS["encoder"][1], vectors=vectors)
    tmp.replace(home / "dense.npz")
    return {"rows": index.ntotal, "dimensions": index.d, "key": key}


def load_dense(home: Path, key: str, size: int):
    if not (home / "dense.npz").is_file():
        raise FileNotFoundError("Build the dense index first")
    import faiss
    import numpy as np

    with np.load(home / "dense.npz", allow_pickle=False) as data:
        vectors = data["vectors"]
        if (str(data["key"]) != key or str(data["revision"]) != MODELS["encoder"][1]
                or vectors.shape != (size, 384) or not np.isfinite(vectors).all()):
            raise ValueError("Rebuild the dense index for this corpus and encoder")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

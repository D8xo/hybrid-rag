"""Fetch only the named model assets. Inference always uses local files."""

import hashlib
import os
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

BERT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "vocab.txt")
MODELS = {
    "encoder": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
        BERT_FILES + ("1_Pooling/config.json", "modules.json", "sentence_bert_config.json",
                      "config_sentence_transformers.json"),
    ),
    "reranker": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae",
        BERT_FILES,
    ),
    "generator": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        ("config.json", "generation_config.json", "merges.txt", "tokenizer.json",
         "tokenizer_config.json", "vocab.json"),
    ),
}


class ModelRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (host == "huggingface.co" or host.endswith(
                (".hf.co", ".huggingface.co"))):
            raise ValueError("Unexpected model download host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def model_dir(home: Path, name: str) -> Path:
    return home / "models" / name / MODELS[name][1]


def download(home: Path, name: str) -> Path:
    repo, revision, checksum, files = MODELS[name]
    folder = model_dir(home, name)
    opener = build_opener(ModelRedirect())
    for file in (*files, "model.safetensors"):
        target = folder / file
        target.parent.mkdir(parents=True, exist_ok=True)
        weights = file == "model.safetensors"
        if target.exists():
            if not weights:
                continue
            with target.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() == checksum:
                    continue
        tmp = target.with_suffix(".part")
        digest = hashlib.sha256()
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
        with opener.open(url, timeout=90) as response, tmp.open("wb") as handle:
            if response.status != 200:
                raise OSError(f"Incomplete response for {file}")
            while block := response.read(1024 * 1024):
                digest.update(block)
                handle.write(block)
        if weights and digest.hexdigest() != checksum:
            raise ValueError(f"{name} weights failed checksum verification")
        os.replace(tmp, target)
    return folder


def compatibility(home: Path) -> dict:
    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(model_dir(home, "encoder")), device="cpu",
                                local_files_only=True)
    texts = ["Combine two tables using a SQL join.", "Schedule a periodic workflow.",
             "How can I join tables in SQL?"]
    x = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    if x.shape != (3, 384) or not np.isfinite(x).all():
        raise ValueError("Unexpected embeddings")
    index = faiss.IndexFlatIP(x.shape[1])
    index.add(x[:2])
    scores, ids = index.search(x[2:], 2)
    if ids[0, 0] != 0 or not np.allclose(scores[0], (x[:2] @ x[2])[ids[0]], atol=1e-5):
        raise ValueError("FAISS and exact dot products disagree")
    return {"torch": torch.__version__, "faiss": faiss.__version__, "shape": x.shape,
            "nearest": texts[ids[0, 0]], "scores": scores.tolist()}

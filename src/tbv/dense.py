"""Dense and hybrid retrieval, the alternatives to BM25 in the retrieval analysis.

Encoders are cached per process: a report's chunks are encoded on demand and the
query once, so a full run pays the model load exactly once.

Three encoders are configured:

    bge      BAAI/bge-base-en-v1.5, a strong general-purpose retriever
    medcpt   NCBI MedCPT, query and article encoders trained contrastively on
             PubMed search logs: the strongest openly available biomedical
             retriever of its size
    pubmed   NeuML/pubmedbert-base-embeddings (kept for the earlier comparison)

`hybrid` fuses BM25 and the dense ranking by reciprocal rank fusion (k=60, the
value from the original RRF paper; it is not tuned here).
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk, chunk_text
from .retrieval import FIELD_QUERIES, BM25Report, Hit

GENERAL = "BAAI/bge-base-en-v1.5"
BIOMEDICAL = "NeuML/pubmedbert-base-embeddings"
MEDCPT_Q = "ncbi/MedCPT-Query-Encoder"
MEDCPT_D = "ncbi/MedCPT-Article-Encoder"
ENCODERS = {"bge": GENERAL, "pubmed": BIOMEDICAL, "medcpt": "medcpt"}
DEFAULT = os.environ.get("TBV_DENSE", "medcpt")

# Dense encoders are trained on natural-language questions, not keyword lists,
# so they get the field's question; BM25 keeps its keyword query.
DENSE_QUERIES: dict[str, str] = {
    "t": "pathologic T category of the primary tumor (pT), tumor size and extent of invasion",
    "grade": "histologic grade or differentiation of the tumor",
    "grade_group": "Gleason score and ISUP grade group of the prostate carcinoma",
    "histology": "final diagnosis: histologic type of the tumor",
    "stage": "AJCC pathologic stage",
    "n": "regional lymph node status (pN)",
    "m": "distant metastasis (pM)",
}

_QUERY_PREFIX = {GENERAL: "Represent this sentence for searching relevant passages: "}
RRF_K = 60


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@functools.lru_cache(maxsize=4)
def _st(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=_device())


@functools.lru_cache(maxsize=2)
def _hf(name: str):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModel.from_pretrained(name).to(_device()).eval()
    return tok, mod, torch


def _medcpt(texts: list[str], query: bool) -> np.ndarray:
    tok, mod, torch = _hf(MEDCPT_Q if query else MEDCPT_D)
    out = []
    for i in range(0, len(texts), 32):
        batch = texts[i:i + 32]
        enc = tok(batch, truncation=True, padding=True, return_tensors="pt",
                  max_length=64 if query else 512).to(mod.device)
        with torch.no_grad():
            v = mod(**enc).last_hidden_state[:, 0, :]
        out.append(v.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 768))


def encode(texts: list[str], encoder: str, query: bool) -> np.ndarray:
    if encoder == "medcpt":
        return _medcpt(texts, query)
    name = ENCODERS.get(encoder, encoder)
    if query:
        texts = [_QUERY_PREFIX.get(name, "") + t for t in texts]
    return _st(name).encode(texts, normalize_embeddings=True, show_progress_bar=False)


def fingerprint(encoder: str = DEFAULT) -> dict:
    return {"encoder": encoder, "rrf_k": RRF_K}


@dataclass
class DenseReport:
    chunks: list[Chunk]
    encoder: str = DEFAULT

    def __post_init__(self) -> None:
        self._vecs = (encode([chunk_text(c) for c in self.chunks], self.encoder, query=False)
                      if self.chunks else None)

    def scores(self, query: str) -> np.ndarray:
        q = encode([query], self.encoder, query=True)[0]
        return self._vecs @ q

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if self._vecs is None:
            return []
        s = self.scores(query)
        order = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [Hit(self.chunks[i], float(s[i]), r) for r, i in enumerate(order)]


def rrf(rankings: list[list[int]], n: int, k: int = RRF_K) -> list[int]:
    score = np.zeros(n)
    for ranking in rankings:
        for r, i in enumerate(ranking):
            score[i] += 1.0 / (k + r + 1)
    return sorted(range(n), key=lambda i: -score[i])


def search_field(chunks: list[Chunk], field: str, k: int = 3, hybrid: bool = False,
                 encoder: str = DEFAULT) -> list[Hit]:
    if not chunks:
        return []
    d = DenseReport(chunks, encoder)
    ds = d.scores(DENSE_QUERIES[field])
    dense_rank = sorted(range(len(chunks)), key=lambda i: -ds[i])
    if not hybrid:
        order = dense_rank[:k]
    else:
        pos = {id(c): i for i, c in enumerate(chunks)}
        bm = BM25Report(chunks).search(FIELD_QUERIES[field], k=len(chunks))
        order = rrf([[pos[id(h.chunk)] for h in bm], dense_rank], len(chunks))[:k]
    return [Hit(chunks[i], float(ds[i]), r) for r, i in enumerate(order)]

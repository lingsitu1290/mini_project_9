"""Similar-issue retrieval (the Pattern Database's similarity matching).

Every issue is embedded once (sentence-transformers all-MiniLM-L6-v2, local, no
API cost) from its summary + the start of its description. A query is scored
against all issues by cosine similarity; the top candidates are re-scored with
a hybrid of cosine and Jaccard token overlap (the spec's "combine Jaccard +
cosine"), with a small same-project boost.

Retrieval is *time-aware*: `before=` restricts candidates to issues created
before the query issue, so evaluation never lets an issue find tickets from its
own future.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .text_analysis import jaccard, tokens


def issue_text(summary: str | None, description: str | None, max_desc: int = 600) -> str:
    return f"{summary or ''}\n{(description or '')[:max_desc]}".strip()


class Embedder:
    _lock = threading.Lock()
    _models: dict[str, object] = {}

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model

    @property
    def model(self):
        with self._lock:
            if self.model_name not in self._models:
                from sentence_transformers import SentenceTransformer
                self._models[self.model_name] = SentenceTransformer(self.model_name)
            return self._models[self.model_name]

    def encode(self, texts: list[str], batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                              show_progress_bar=show_progress, convert_to_numpy=True)
        return v.astype(np.float32)


class HashEmbedder:
    """Deterministic offline embedder for tests (bag of hashed tokens)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str], **_) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokens(t):
                out[i, hash(w) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


@dataclass
class IndexMeta:
    keys: list[str]
    projects: np.ndarray        # str
    created: np.ndarray         # datetime64[s]
    resolved: np.ndarray        # bool: has a resolution (any)
    fixed: np.ndarray           # bool: resolution == Fixed
    is_bug: np.ndarray          # bool
    texts: list[str]


class SimilarityIndex:
    def __init__(self, vectors: np.ndarray, meta: IndexMeta, embedder, semantic_weight: float = 0.7,
                 same_project_boost: float = 0.05):
        self.vectors = vectors.astype(np.float32)
        self.meta = meta
        self.embedder = embedder
        self.w = semantic_weight
        self.boost = same_project_boost
        self.pos = {k: i for i, k in enumerate(meta.keys)}
        self._tok_cache: dict[int, set[str]] = {}

    # ------------------------------------------------------------------ build / persist
    @classmethod
    def build(cls, rows: list[dict], embedder, **kw) -> "SimilarityIndex":
        texts = [issue_text(r["summary"], r["description"]) for r in rows]
        vecs = embedder.encode(texts, show_progress=len(texts) > 5000) if texts else np.zeros((0, 8), np.float32)
        return cls(vecs, cls._meta(rows, texts), embedder, **kw)

    @staticmethod
    def _meta(rows: list[dict], texts: list[str]) -> IndexMeta:
        return IndexMeta(
            keys=[r["key"] for r in rows],
            projects=np.array([r["project_key"] for r in rows]),
            created=np.array([np.datetime64(r["created_at"], "s") for r in rows]),
            resolved=np.array([bool(r.get("resolution")) for r in rows]),
            fixed=np.array([r.get("resolution") == "Fixed" for r in rows]),
            is_bug=np.array([r.get("issuetype") == "Bug" for r in rows]),
            texts=texts)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors.astype(np.float16))
        np.savez_compressed(directory / "meta.npz", projects=self.meta.projects, created=self.meta.created,
                            resolved=self.meta.resolved, fixed=self.meta.fixed, is_bug=self.meta.is_bug)
        (directory / "keys.json").write_text(json.dumps(self.meta.keys))
        (directory / "texts.json").write_text(json.dumps(self.meta.texts))

    @classmethod
    def load(cls, directory: Path, embedder, **kw) -> "SimilarityIndex":
        v = np.load(directory / "vectors.npy").astype(np.float32)
        m = np.load(directory / "meta.npz", allow_pickle=False)
        meta = IndexMeta(keys=json.loads((directory / "keys.json").read_text()), projects=m["projects"],
                         created=m["created"], resolved=m["resolved"], fixed=m["fixed"], is_bug=m["is_bug"],
                         texts=json.loads((directory / "texts.json").read_text()))
        return cls(v, meta, embedder, **kw)

    # ------------------------------------------------------------------ query
    def vector_for(self, key: str | None = None, text: str | None = None) -> np.ndarray:
        if key is not None and key in self.pos:
            return self.vectors[self.pos[key]]
        return self.embedder.encode([text or ""])[0]

    def _tokens(self, i: int) -> set[str]:
        t = self._tok_cache.get(i)
        if t is None:
            t = tokens(self.meta.texts[i])
            if len(self._tok_cache) < 200_000:
                self._tok_cache[i] = t
        return t

    def search(self, *, key: str | None = None, text: str | None = None, k: int = 5,
               before: datetime | None = None, after: datetime | None = None, resolved_only: bool = False, fixed_only: bool = False,
               bugs_only: bool = False, project: str | None = None, same_project_only: bool = False,
               exclude: set[str] | None = None, min_score: float = 0.0, candidates: int = 200) -> list[dict]:
        if not len(self.meta.keys):
            return []
        q = self.vector_for(key, text)
        qtext = text if text is not None else (self.meta.texts[self.pos[key]] if key in self.pos else "")
        qtok = tokens(qtext)
        sims = self.vectors @ q
        mask = np.ones(len(sims), dtype=bool)
        if before is not None:
            mask &= self.meta.created < np.datetime64(before, "s")
        if after is not None:
            mask &= self.meta.created >= np.datetime64(after, "s")
        if resolved_only:
            mask &= self.meta.resolved
        if fixed_only:
            mask &= self.meta.fixed
        if bugs_only:
            mask &= self.meta.is_bug
        if same_project_only and project:
            mask &= self.meta.projects == project
        if key is not None and key in self.pos:
            mask[self.pos[key]] = False
        for x in exclude or ():
            if x in self.pos:
                mask[self.pos[x]] = False
        sims = np.where(mask, sims, -1.0)
        n = min(candidates, int(mask.sum()))
        if n <= 0:
            return []
        idx = np.argpartition(-sims, n - 1)[:n]
        out = []
        for i in idx:
            sem = float(sims[i])
            lex = jaccard(qtok, self._tokens(int(i)))
            score = self.w * sem + (1 - self.w) * lex
            if project and self.meta.projects[i] == project:
                score += self.boost
            if score >= min_score:
                out.append({"key": self.meta.keys[i], "score": round(score, 4), "semantic": round(sem, 4),
                            "lexical": round(lex, 4), "project_key": str(self.meta.projects[i])})
        out.sort(key=lambda d: -d["score"])
        return out[:k]

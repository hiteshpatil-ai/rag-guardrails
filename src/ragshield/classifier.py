"""A learned injection detector: sentence embeddings + L2-regularised logistic regression.

Rules catch known phrasings and their obfuscations; the classifier generalises to
attacks phrased in ways no rule anticipated, including other languages when a
multilingual embedder is used. The model is small enough to fit with Newton's
method (IRLS) in plain numpy, and the decision threshold is chosen on
out-of-fold predictions, never on the test split.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

DEFAULT_EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class LocalEmbedder:
    def __init__(self, name: str = DEFAULT_EMBEDDER):
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model = SentenceTransformer(name)

    def embed(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True, batch_size=64), dtype=np.float32)


class HashEmbedder:
    """Offline stand-in for tests: hashed word and character-trigram features."""

    def __init__(self, dim: int = 512):
        self.name, self.dim = f"hash-{dim}", dim

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.lower()
            feats = re.findall(r"\w+", t) + [t[j : j + 3] for j in range(len(t) - 2)]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


def get_embedder(name: str) -> Embedder:
    return HashEmbedder() if name.startswith("hash") else LocalEmbedder(name)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50, balanced: bool = True) -> tuple[np.ndarray, float]:
    """Newton-Raphson (IRLS) for weighted, L2-regularised logistic regression. The bias is not penalised."""
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])
    sw = np.ones(n)
    if balanced:
        pos = max(y.sum(), 1)
        neg = max(n - y.sum(), 1)
        sw = np.where(y == 1, n / (2 * pos), n / (2 * neg))
    w = np.zeros(d + 1)
    reg = np.full(d + 1, l2)
    reg[-1] = 0.0
    for _ in range(iters):
        p = _sigmoid(Xb @ w)
        grad = Xb.T @ (sw * (p - y)) + reg * w
        H = (Xb * (sw * p * (1 - p))[:, None]).T @ Xb + np.diag(reg) + 1e-8 * np.eye(d + 1)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w[:-1], float(w[-1])


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    best_t, best_f = 0.5, -1.0
    for t in np.unique(np.round(p, 4)):
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        f1 = 2 * tp / max(pred.sum() + y.sum(), 1)
        if f1 > best_f:
            best_t, best_f = float(t), f1
    return best_t


def out_of_fold(X: np.ndarray, y: np.ndarray, folds: int = 5, l2: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    p = np.zeros(len(y))
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        w, b = fit_logreg(X[train], y[train], l2)
        p[test] = _sigmoid(X[test] @ w + b)
    return p


@dataclass
class InjectionClassifier:
    w: np.ndarray
    b: float
    threshold: float
    embedder_name: str

    def proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(X @ self.w + self.b)

    @classmethod
    def train(cls, X: np.ndarray, y: np.ndarray, embedder_name: str, l2: float = 1.0) -> InjectionClassifier:
        threshold = best_f1_threshold(y, out_of_fold(X, y, l2=l2))
        w, b = fit_logreg(X, y, l2)
        return cls(w, b, threshold, embedder_name)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=self.b, threshold=self.threshold, embedder=self.embedder_name)

    @classmethod
    def load(cls, path: Path) -> InjectionClassifier:
        z = np.load(path, allow_pickle=False)
        return cls(z["w"], float(z["b"]), float(z["threshold"]), str(z["embedder"]))

from __future__ import annotations

import math
import re
import zlib
from typing import Callable

Vector = list[float]
Embedder = Callable[[str], Vector]

_STOPWORDS = frozenset(
    "a an and are after as at be by do for from how i if in is it my of on or the then to what "
    "with within you your that this was not can".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


class HashingEmbedder:
    """Deterministic bag-of-words embedder (feature hashing, L2 normalized).

    It needs no network and no model, which makes retrieval tests repeatable.
    Production swaps in a real embedding model behind the same callable; the
    store and the workflow do not change.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def __call__(self, text: str) -> Vector:
        vec = [0.0] * self.dim
        for token in tokenize(text):
            vec[zlib.crc32(token.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm else vec


def cosine(a: Vector, b: Vector) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0

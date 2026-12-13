"""Dense retrieval over the bge vectors the Kaggle run returned, and rank fusion with BM25."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from vigencia.retrieval import Hit

EMBEDDINGS_FILE: Final = "embeddings.npy"
EMBED_IDS_FILE: Final = "embed_ids.txt"
RRF_K: Final = 60

Matrix = npt.NDArray[np.float32]


def query_vector_id(split: str, question_id: str) -> str:
    return f"{split}|{question_id}"


@dataclass(frozen=True)
class Embeddings:
    rows: dict[str, int]
    matrix: Matrix

    @classmethod
    def load(cls, folder: Path) -> "Embeddings":
        ids = [line for line in (folder / EMBED_IDS_FILE).read_text(encoding="utf-8").splitlines() if line]
        matrix = np.load(folder / EMBEDDINGS_FILE).astype(np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids):
            raise ValueError(f"{len(ids)} ids but embeddings have shape {matrix.shape}")
        rows: dict[str, int] = {}
        for row, text_id in enumerate(ids):
            rows.setdefault(text_id, row)  # pages in both the dev and test pools were embedded twice, same text
        return cls(rows=rows, matrix=matrix)

    def vector(self, text_id: str) -> Matrix:
        row = self.rows.get(text_id)
        if row is None:
            raise KeyError(f"no embedding for {text_id}")
        return self.matrix[row]


class VectorIndex:
    """Cosine search over normalised vectors; ties broken by document order so results are stable."""

    def __init__(self, doc_ids: Sequence[str], embeddings: Embeddings) -> None:
        self._ids = list(doc_ids)
        self._matrix = np.stack([embeddings.vector(doc_id) for doc_id in self._ids]) if self._ids else np.zeros((0, 1))

    def search(self, query: Matrix, k: int) -> list[Hit]:
        if not self._ids:
            return []
        scores = self._matrix @ query
        order = np.lexsort((np.arange(len(self._ids)), -scores))[:k]
        return [Hit(self._ids[int(position)], float(scores[int(position)])) for position in order]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hit]], k: int) -> list[Hit]:
    """Fuse ranked lists by summed 1/(RRF_K + rank); ties go to the earlier list's order."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + 1.0 / (RRF_K + rank)
            first_seen.setdefault(hit.doc_id, len(first_seen))
    ranked = sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))[:k]
    return [Hit(doc_id, score) for doc_id, score in ranked]

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

TOKEN: Final = re.compile(r"\w+")
BM25_K1: Final = 1.5
BM25_B: Final = 0.75


def tokens_of(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float


class Bm25Index:
    """Okapi BM25 over a fixed set of documents; ties broken by document order so results are stable."""

    def __init__(self, documents: Sequence[tuple[str, str]]) -> None:
        self._ids = [doc_id for doc_id, _ in documents]
        self._term_counts = [Counter(tokens_of(text)) for _, text in documents]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._mean_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for counts in self._term_counts:
            document_frequency.update(counts.keys())
        total = len(documents)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }
        self._postings: dict[str, list[int]] = {}
        for position, counts in enumerate(self._term_counts):
            for term in counts:
                self._postings.setdefault(term, []).append(position)

    def search(self, query: str, k: int) -> list[Hit]:
        scores: dict[int, float] = {}
        for term in set(tokens_of(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for position in self._postings[term]:
                frequency = self._term_counts[position][term]
                norm = BM25_K1 * (1 - BM25_B + BM25_B * self._lengths[position] / self._mean_length)
                scores[position] = scores.get(position, 0.0) + idf * frequency * (BM25_K1 + 1) / (frequency + norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [Hit(self._ids[position], score) for position, score in ranked]

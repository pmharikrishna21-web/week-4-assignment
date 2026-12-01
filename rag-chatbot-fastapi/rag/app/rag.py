"""Minimal retrieval: chunk documents, index with TF-IDF, return top-k chunks for a query.
Swap in embeddings + a vector DB later without changing the interface."""
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    id: int
    source: str
    text: str
    score: float = 0.0


def chunk_text(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(size - overlap, 1)
    return [" ".join(words[i : i + size]) for i in range(0, len(words), step)
            if words[i : i + size]]


class Retriever:
    def __init__(self, docs_dir: str):
        self.docs_dir = Path(docs_dir)
        self.chunks: list[Chunk] = []
        self._vec = None
        self._matrix = None
        self.reindex()

    def reindex(self) -> int:
        self.chunks = []
        files = sorted([*self.docs_dir.glob("*.md"), *self.docs_dir.glob("*.txt")]) \
            if self.docs_dir.exists() else []
        for f in files:
            for piece in chunk_text(f.read_text(encoding="utf-8")):
                self.chunks.append(Chunk(len(self.chunks), f.name, piece))
        if self.chunks:
            self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self._matrix = self._vec.fit_transform([c.text for c in self.chunks])
        else:
            self._vec = self._matrix = None
        return len(self.chunks)

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        if not self.chunks:
            return []
        sims = cosine_similarity(self._vec.transform([query]), self._matrix)[0]
        top = sims.argsort()[::-1][:k]
        return [Chunk(self.chunks[i].id, self.chunks[i].source, self.chunks[i].text, float(sims[i]))
                for i in top if sims[i] > 0]

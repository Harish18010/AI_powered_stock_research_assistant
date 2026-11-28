from __future__ import annotations

import io
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .. import config


@dataclass
class Chunk:
    id: str
    text: str
    source_type: str
    title: str
    location: str = ""
    date: str = ""

    def citation(self) -> str:
        bits = [self.title]
        if self.location:
            bits.append(self.location)
        if self.date:
            bits.append(self.date)
        return " | ".join(bits)


def split_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 <= size:
            cur = f"{cur}\n{p}".strip()
            continue
        if cur:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = tail + "\n" if tail else ""
        while len(p) > size:
            chunks.append((cur + p[:size]).strip())
            p, cur = p[size - overlap:], ""
        cur = (cur + p).strip()
    if cur:
        chunks.append(cur)
    return [c for c in chunks if len(c) > 40]


def chunks_from_text(text: str, title: str, source_type: str, location: str = "", date: str = "") -> list[Chunk]:
    return [Chunk("", c, source_type, title, location, date) for c in split_text(text)]


def chunks_from_pdf(data: bytes, title: str, source_type: str = "filing") -> list[Chunk]:
    from pypdf import PdfReader

    out: list[Chunk] = []
    reader = PdfReader(io.BytesIO(data))
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            continue
        out += chunks_from_text(txt, title, source_type, location=f"page {i}")
    return out


def chunks_from_news(news: list[dict]) -> list[Chunk]:
    out = []
    for n in news:
        body = f"{n['title']}. {n.get('summary', '')}".strip()
        out.append(Chunk("", body, "news", n["title"], n.get("url", ""), n.get("date", "")))
    return out


_FILE_CACHE: dict[tuple[str, float], list[Chunk]] = {}


def chunks_from_file(path: Path) -> list[Chunk]:
    key = (str(path), path.stat().st_mtime)
    if key not in _FILE_CACHE:
        _FILE_CACHE[key] = _parse_file(path)
    return [replace(c, id="") for c in _FILE_CACHE[key]]


def _parse_file(path: Path) -> list[Chunk]:
    suffix = path.suffix.lower()
    title = path.stem.replace("_", " ")
    if suffix == ".pdf":
        return chunks_from_pdf(path.read_bytes(), title)
    if suffix in (".txt", ".md"):
        stype = "announcement" if "announce" in path.stem.lower() else "filing"
        return chunks_from_text(path.read_text(errors="ignore"), title, stype, location=path.name)
    return []


def load_ticker_docs(symbol: str) -> list[Chunk]:
    folder = config.docs_dir() / symbol
    if not folder.exists():
        return []
    out: list[Chunk] = []
    for p in sorted(folder.iterdir()):
        if p.is_file():
            out += chunks_from_file(p)
    return out


class DocumentStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._tfidf = None
        self._matrix = None
        self._dense = None
        self._embedder = None

    def add(self, new: list[Chunk]) -> None:
        for c in new:
            c.id = f"D{len(self.chunks) + 1}"
            self.chunks.append(c)
        self._tfidf = None

    def get(self, cid: str) -> Chunk | None:
        return next((c for c in self.chunks if c.id == cid), None)

    def _build(self) -> None:
        texts = [c.text for c in self.chunks]
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self._matrix = self._tfidf.fit_transform(texts)
        self._dense = None
        model = config.env("EMBEDDING_MODEL")
        if model:
            try:
                if self._embedder is None:
                    from sentence_transformers import SentenceTransformer
                    self._embedder = SentenceTransformer(model)
                self._dense = self._embedder.encode(texts, normalize_embeddings=True)
            except Exception:
                self._dense = None

    def search(self, query: str, k: int = 5, min_score: float = 0.02) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        if self._tfidf is None:
            self._build()
        lex = linear_kernel(self._tfidf.transform([query]), self._matrix).ravel()
        score = lex
        if self._dense is not None:
            dense = self._dense @ self._embedder.encode([query], normalize_embeddings=True)[0]
            score = 0.5 * _minmax(lex) + 0.5 * _minmax(dense)
        order = np.argsort(-score)[:k]
        return [(self.chunks[i], float(score[i])) for i in order if score[i] >= min_score]


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)
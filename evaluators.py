"""
RAG cikitisini degerlendiren skorlama fonksiyonlari.

Iki tur dogruluk olculur:
  1) answer accuracy  -> uretilen cevap, beklenen cevaba ne kadar yakin
  2) retrieval accuracy -> retriever gercekten dogru kaynak belge(ler)i getirmis mi

Agir bagimliliklarin (sentence-transformers) kurulu olmadigi durumlarda
otomatik olarak token-overlap tabanli basit bir skora duser, boylece
harness hep calisir durumda kalir.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

from rag_interface import RetrievedChunk

_ANSWER_MATCH_THRESHOLD = 0.6  # bu skorun uzerindeki cevaplar "dogru" sayilir

# Model zaten yerel cache'de olsa bile transformers/huggingface_hub varsayilan
# olarak hub'a "guncel mi" diye online kontrol atmaya calisiyor - internetsiz
# ortamda bu istek patlayip harness'i cokertiyor. Cache'i oldugu gibi kullan.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

try:
    from sentence_transformers import SentenceTransformer
    import numpy as np

    _HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    _HAS_SENTENCE_TRANSFORMERS = False


@lru_cache(maxsize=1)
def _get_embedder():
    """Semantic similarity icin lokal embedding modelini bir kere yukler.

    all-MiniLM-L6-v2 yerine cok dilli bir model kullaniliyor - test
    sorulari/cevaplari Turkce, all-MiniLM-L6-v2 esas olarak Ingilizce
    STS/NLI verisiyle egitildigi icin Turkce cumleler arasindaki gercek
    anlam benzerligini guvenilir olcemiyor (anlamca ayni iki cumleye bile
    dusuk cosine similarity verebiliyor).
    """
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def token_f1(expected: str, actual: str) -> float:
    """Basit, bagimliliksiz fallback skor: kelime kumeleri arasi F1."""
    expected_tokens = set(_tokenize(expected))
    actual_tokens = set(_tokenize(actual))
    if not expected_tokens or not actual_tokens:
        return 0.0
    overlap = expected_tokens & actual_tokens
    if not overlap:
        return 0.0
    precision = len(overlap) / len(actual_tokens)
    recall = len(overlap) / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)


def semantic_similarity(expected: str, actual: str) -> float:
    """Sentence-transformers varsa cosine similarity, yoksa token_f1'e duser."""
    if not _HAS_SENTENCE_TRANSFORMERS:
        return token_f1(expected, actual)

    model = _get_embedder()
    vectors = model.encode([expected, actual])
    a, b = vectors[0], vectors[1]
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
    cosine = float(np.dot(a, b) / denom)
    # cosine [-1, 1] araligindadir, 0-1 araligina normalize et
    return max(0.0, min(1.0, (cosine + 1) / 2))


def score_answer(expected: str, actual: str, threshold: float = _ANSWER_MATCH_THRESHOLD) -> tuple[float, bool]:
    """(skor, dogru_mu) dondurur. skor 0-1 arasi, dogru_mu = skor >= threshold."""
    score = semantic_similarity(expected, actual)
    return score, score >= threshold


def score_retrieval(expected_sources: list[str], retrieved_chunks: list[RetrievedChunk]) -> tuple[float, bool]:
    """Beklenen kaynaklardan kacinin gercekten getirildigini olcer.

    expected_sources bos ise (test case retrieval kontrolu istemiyorsa) None-esdegeri
    (1.0, True) doner, yani bu test case retrieval skoruna dahil edilmez.
    """
    if not expected_sources:
        return 1.0, True

    retrieved_sources = {chunk.source for chunk in retrieved_chunks}
    hits = sum(1 for src in expected_sources if src in retrieved_sources)
    ratio = hits / len(expected_sources)
    return ratio, ratio == 1.0


def precision_at_k(expected_sources: list[str], retrieved_chunks: list[RetrievedChunk]) -> float | None:
    """Getirilen chunk'larin kaci gercekten alakaliydi (k = getirilen chunk sayisi).

    Bos retrieved_chunks veya bos expected_sources durumunda None doner
    (bu test case bu metrige dahil edilmez).
    """
    if not expected_sources or not retrieved_chunks:
        return None
    relevant = sum(1 for chunk in retrieved_chunks if chunk.source in expected_sources)
    return relevant / len(retrieved_chunks)


def mean_reciprocal_rank(expected_sources: list[str], retrieved_chunks: list[RetrievedChunk]) -> float | None:
    """Ilk dogru kaynagin kacinci sirada geldigini olcer (1/rank). Hic yoksa 0.0.

    Sadece siralama kalitesini olcer: dogru sonuc 1. sirada ise 1.0,
    2. sirada ise 0.5, hic bulunamazsa 0.0 doner.
    """
    if not expected_sources or not retrieved_chunks:
        return None
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if chunk.source in expected_sources:
            return 1.0 / rank
    return 0.0

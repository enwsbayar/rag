"""
Ornek/demo RAG implementasyonu.

Bu GERCEK bir RAG DEGIL - LLM yok, gercek embedding yok. Tek amaci
rag_interface.RagPipeline sozlesmesinin nasil implemente edilecegini
gostermek ve experiment.py'nin uctan uca calistigini dogrulamak.

Arkadasin kendi RAG'ini yazdiginda bu dosyayi degil, RagPipeline'i
implemente eden kendi class'ini kullanacaksin.
"""

from __future__ import annotations

import re
from pathlib import Path

from rag_interface import QueryResult, RagConfig, RagPipeline, RetrievedChunk


class NaiveKeywordRag(RagPipeline):
    """Embedding yerine kelime kesisimi kullanan, ogretici amacli basit RAG."""

    def __init__(self, chunk_size: int = 400):
        self.chunk_size = chunk_size
        self._chunks: list[RetrievedChunk] = []

    def ingest(self, documents: list[Path]) -> None:
        self._chunks = []
        for doc in documents:
            text = doc.read_text(encoding="utf-8", errors="ignore")
            for i in range(0, len(text), self.chunk_size):
                piece = text[i : i + self.chunk_size].strip()
                if piece:
                    self._chunks.append(RetrievedChunk(text=piece, source=doc.name))

    def query(self, question: str) -> QueryResult:
        question_tokens = set(re.findall(r"\w+", question.lower()))

        scored = []
        for chunk in self._chunks:
            chunk_tokens = set(re.findall(r"\w+", chunk.text.lower()))
            overlap = len(question_tokens & chunk_tokens)
            if overlap > 0:
                scored.append((overlap, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_chunks = [chunk for _, chunk in scored[:3]]

        answer = top_chunks[0].text if top_chunks else "Cevap bulunamadi."

        return QueryResult(
            answer=answer,
            retrieved_chunks=top_chunks,
            config=RagConfig(
                ingestion_method="filesystem-txt",
                parsing_method="plain-text",
                chunking_method=f"fixed-size-{self.chunk_size}",
                embedding_method="none-keyword-overlap",
                indexing_method="in-memory-list",
                retriever_method="keyword-overlap-top3",
                llm_method="none-passthrough",
            ),
        )

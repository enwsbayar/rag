"""
Arkadasinin RAG implementasyonunun uymasi gereken sozlesme (contract).

Bu dosyaya DOKUNMA. Arkadasin kendi RAG'ini bu interface'e uyacak sekilde
yazacak (RagPipeline'i implemente eden bir class), biz de o class'i
experiment.py icinde import edip test edecegiz.

7 asama (ingestion, parsing, chunking, embedding, indexing, retriever, llm)
RAG'in kendi ic detayidir - test harness'i bunlarin NASIL yapildigini bilmez,
sadece pipeline.ingest() ve pipeline.query() cagirir ve RagConfig uzerinden
hangi metotlarin kullanildigini ogrenir.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class RetrievedChunk:
    """Query sirasinda retriever'in getirdigi tek bir parca (chunk)."""

    text: str
    source: str  # chunk'in geldigi belgenin dosya adi/path'i (orn. "kitap.pdf")
    score: Optional[float] = None  # retriever'in verdigi benzerlik skoru (varsa)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RagConfig:
    """RAG'in bu run'da hangi metotlarla calistigini aciklar.

    Deger olarak istedigin gibi kisa isimler kullanabilirsin, orn:
    embedding_method="openai-ada-002" ya da embedding_method="minilm-l6".
    Bunlar result.json icinde aynen raporlanir.
    """

    ingestion_method: str
    parsing_method: str
    chunking_method: str
    embedding_method: str
    indexing_method: str
    retriever_method: str
    llm_method: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    """pipeline.query() cagrisinin donmesi gereken sonuc."""

    answer: str
    retrieved_chunks: list[RetrievedChunk]
    config: RagConfig


class RagPipeline(ABC):
    """Arkadasinin implemente etmesi gereken taban class."""

    @abstractmethod
    def ingest(self, documents: list[Path]) -> None:
        """Verilen belgeleri (pdf/docx/txt/kod, her turlu) pipeline'a besler.

        Bu tek seferlik kurulum adimidir: parsing + chunking + embedding +
        indexing burada gerceklesir. Cagrildiktan sonra pipeline query'ye
        hazir olmalidir.
        """
        raise NotImplementedError

    @abstractmethod
    def query(self, question: str) -> QueryResult:
        """Tek bir soruyu cevaplar, cevabi + kullanilan chunk'lari + config'i doner."""
        raise NotImplementedError

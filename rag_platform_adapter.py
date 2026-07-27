"""
rag-platform/ (arkadasinin RAG'i) icin rag_interface.RagPipeline adaptoru.

rag-platform kendi config'ini (embedding modeli, collection adlari, Ollama
host'lari) rag-platform/.env dosyasindan, import ANINDA bir kere okuyup
module-level sabit olarak cache'liyor (config.py: os.getenv). Bu yuzden:

  FARKLI BIR EMBEDDING/LLM METODU DENEMEK ISTEDIGINDE (x vs y deneyi):
    1) rag-platform/.env icinde CODE_EMBED_MODEL / DOC_EMBED_MODEL / LLM_MODEL
       degerini degistir
    2) AYNI ANDA CODE_COLLECTION / DOC_COLLECTION degerlerini de degistir
       (orn. CODE_COLLECTION=test_x_code, DOC_COLLECTION=test_x_doc).
       Aksi halde: pipeline incremental calisir, dosya icerigi degismedigi
       icin "zaten indexli" sanip ESKI embedding'leri KORUR, sen farkli bir
       model kullandigini sanirken aslinda eskisiyle test etmis olursun -
       bu SESSIZ bir hata, hata mesaji vermez.
    3) Python surecini YENIDEN baslat (ayni process icinde .env degisikligi
       etkili olmaz, config bir kere import edilip cache'lenir).

  Varsayilan CODE_COLLECTION="code_chunks" / DOC_COLLECTION="doc_chunks" -
  arkadasin bu Qdrant'a gercek bir kod tabani indexlediyse SAKIN bu isimlerle
  test etme, once kendi test collection adlarini .env'e yaz.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PLATFORM_ROOT = Path(__file__).resolve().parent / "rag-platform"
if str(_PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLATFORM_ROOT))

import config as platform_config  # noqa: E402
from generation.ollama_generator import answer as generate_answer  # noqa: E402
from ingestion.pipeline import run as index_directory  # noqa: E402
from retrieval.retriever import retrieve  # noqa: E402

from rag_interface import QueryResult, RagConfig, RagPipeline, RetrievedChunk  # noqa: E402


class RagPlatformAdapter(RagPipeline):
    def __init__(self, top_k: int | None = None, source_types: list[str] | None = None):
        self.top_k = top_k or platform_config.TOP_K
        self.source_types = source_types

    def ingest(self, documents: list[Path]) -> None:
        common_root = Path(os.path.commonpath([str(d.parent) for d in documents]))
        index_directory(common_root)

    def query(self, question: str) -> QueryResult:
        chunks = retrieve(question, top_k=self.top_k, source_types=self.source_types)
        answer_text = generate_answer(question, chunks)

        retrieved_chunks = [
            RetrievedChunk(
                text=chunk["text"],
                source=chunk["metadata"].get("file_path", "?"),
                score=chunk["score"],
                metadata=chunk["metadata"],
            )
            for chunk in chunks
        ]

        return QueryResult(
            answer=answer_text,
            retrieved_chunks=retrieved_chunks,
            config=RagConfig(
                ingestion_method="discovery(gitignore+security-filter)+incremental-hash",
                parsing_method="pdfplumber(pdf)/python-docx(docx)/tree-sitter(code)/text(md-aware)",
                chunking_method=(
                    f"text={platform_config.TEXT_CHUNKING_METHOD}"
                    + (
                        f"({platform_config.TEXT_CHUNK_SIZE}/{platform_config.TEXT_CHUNK_OVERLAP})"
                        if platform_config.TEXT_CHUNKING_METHOD == "recursive"
                        else f"(maxsize={platform_config.TEXT_CHUNK_SIZE},sim>={platform_config.SEMANTIC_CHUNK_SIMILARITY_THRESHOLD})"
                    )
                    + f",code=tree-sitter-ast(max{platform_config.CODE_CHUNK_MAX_LINES}lines)"
                ),
                embedding_method=f"code={platform_config.CODE_EMBED_MODEL},doc={platform_config.DOC_EMBED_MODEL}",
                indexing_method=f"qdrant({platform_config.CODE_COLLECTION}+{platform_config.DOC_COLLECTION})",
                retriever_method=f"cosine-topk={self.top_k}+code-route-heuristic",
                llm_method=platform_config.LLM_MODEL,
                extra={
                    "ollama_embed_host": platform_config.OLLAMA_EMBED_HOST,
                    "ollama_llm_host": platform_config.OLLAMA_LLM_HOST,
                    "source_types_filter": self.source_types,
                },
            ),
        )

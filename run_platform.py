"""Arkadasinin rag-platform'unu bizim test harness'i uzerinden calistirir.

On kosullar (bkz. konusma / rag-platform/README.md):
  - Docker calisiyor olmali, Qdrant ayakta olmali: `cd rag-platform && docker compose up -d`
  - rag-platform/.env dosyasi olusturulmus olmali (.env.example'dan kopyala)
  - Gerekli Ollama modelleri cekilmis olmali: nomic-embed-text, all-minilm, qwen2.5-coder:3b
  - rag-platform/requirements.txt kurulu olmali

Farkli bir embedding/llm metodu denemek istedigin zaman rag_platform_adapter.py
dosyasinin basindaki uyariyi oku - .env + collection adlarini degistirip
sureci YENIDEN baslatman gerekiyor.
"""

from experiment import RagExperiment
from rag_platform_adapter import RagPlatformAdapter

if __name__ == "__main__":
    exp = RagExperiment(
        pipeline=RagPlatformAdapter(),
        documents_dir="documents",
        test_cases_path="test_cases/test_cases.json",
        use_llm_judge=True,
        use_faithfulness=True,
    )
    summary = exp.run(run_name="rag-platform-bgem3-topk5-coderoute-qwen7b-semanticchunk-v3")

    print(f"run_id: {summary['run_id']}")
    print(f"answer_accuracy (semantic): {summary['answer_accuracy_pct']}")
    print(f"retrieval_accuracy: {summary['retrieval_accuracy']}")
    print(f"avg_precision_at_k: {summary['avg_precision_at_k']}")
    print(f"avg_mrr: {summary['avg_mrr']}")
    print(f"llm_judge_accuracy: {summary['llm_judge_accuracy']}")
    print(f"faithfulness_accuracy: {summary['faithfulness_accuracy']}")
    print(f"ingest_seconds: {summary['ingest_seconds']}")
    print(f"avg_query_seconds: {summary['avg_query_seconds']}")
    print(f"total_seconds: {summary['total_seconds']}")
    print("results/result.json guncellendi.")

"""Tum metriklerin acik oldugu tam kapsamli calistirma.

Precision@k ve MRR her zaman hesaplanir (bedava). LLM-judge ve faithfulness
Ollama gerektirir - Ollama calismiyorsa otomatik atlanir, script cokmez.

Kendi RAG'in hazir oldugunda su iki satiri degistirmen yeterli:
    from example_rag import NaiveKeywordRag   -> from senin_rag_dosyan import SenRag
    pipeline=NaiveKeywordRag()                -> pipeline=SenRag()
"""

from example_rag import NaiveKeywordRag
from experiment import RagExperiment

if __name__ == "__main__":
    exp = RagExperiment(
        pipeline=NaiveKeywordRag(),
        documents_dir="documents",
        test_cases_path="test_cases/test_cases.json",
        use_llm_judge=True,
        use_faithfulness=True,
        llm_judge_model="llama3",
    )
    summary = exp.run(run_name="full-demo-with-judge")

    print(f"run_id: {summary['run_id']}")
    print(f"answer_accuracy (semantic): {summary['answer_accuracy_pct']}")
    print(f"retrieval_accuracy: {summary['retrieval_accuracy']}")
    print(f"avg_precision_at_k: {summary['avg_precision_at_k']}")
    print(f"avg_mrr: {summary['avg_mrr']}")
    print(f"llm_judge_accuracy: {summary['llm_judge_accuracy']}")
    print(f"faithfulness_accuracy: {summary['faithfulness_accuracy']}")
    print("results/result.json guncellendi.")

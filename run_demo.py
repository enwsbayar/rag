"""Harness'in uctan uca calistigini gostermek icin kucuk demo script."""

from example_rag import NaiveKeywordRag
from experiment import RagExperiment

if __name__ == "__main__":
    exp = RagExperiment(
        pipeline=NaiveKeywordRag(),
        documents_dir="documents",
        test_cases_path="test_cases/test_cases.json",
    )
    summary = exp.run(run_name="demo-naive-keyword-rag")

    print(f"run_id: {summary['run_id']}")
    print(f"answer_accuracy: {summary['answer_accuracy_pct']}")
    print(f"retrieval_accuracy: {summary['retrieval_accuracy']}")
    print("results/result.json guncellendi.")

"""
RagExperiment: bir RAG pipeline'ini belgelerle besleyip test soru setiyle
sinayan ve sonuclari result.json'a yazan deney fonksiyonu.

Kullanim (temel, LLM-judge olmadan - hizli, bedava):
    from experiment import RagExperiment
    from senin_rag_implementasyonun import SenRag

    exp = RagExperiment(
        pipeline=SenRag(),
        documents_dir="documents",
        test_cases_path="test_cases/test_cases.json",
    )
    summary = exp.run(run_name="embedding=x_llm=y")
    print(summary["answer_accuracy"])

Kullanim (LLM-as-judge + faithfulness ile - Ollama'nin yerelde calisiyor
ve modelin cekilmis olmasi gerekir: `ollama pull llama3`):
    exp = RagExperiment(
        pipeline=SenRag(),
        documents_dir="documents",
        test_cases_path="test_cases/test_cases.json",
        use_llm_judge=True,
        use_faithfulness=True,
    )
    summary = exp.run(run_name="embedding=x_llm=y")

Ollama calismiyorsa/erisilemezse bu iki ozellik otomatik devre disi kalir,
sadece uyari basilir - harness cokmez, semantic_similarity skoruyla devam eder.

Her run() cagrisi results/result.json dosyasina YENI BIR KAYIT EKLER (append),
eski calismalari silmez. Boylece x/y/z gibi farkli metot kombinasyonlarini
birbiri ardina calistirip sonradan karsilastirabilirsin.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from evaluators import mean_reciprocal_rank, precision_at_k, score_answer, score_retrieval
from llm_judge import DEFAULT_HOST, DEFAULT_MODEL, is_ollama_available, judge_answer_correctness, judge_faithfulness
from rag_interface import RagPipeline


def _average(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


class RagExperiment:
    def __init__(
        self,
        pipeline: RagPipeline,
        documents_dir: str | Path,
        test_cases_path: str | Path,
        results_path: str | Path = "results/result.json",
        answer_threshold: float = 0.6,
        use_llm_judge: bool = False,
        use_faithfulness: bool = False,
        llm_judge_model: str = DEFAULT_MODEL,
        ollama_host: str = DEFAULT_HOST,
    ):
        self.pipeline = pipeline
        self.documents_dir = Path(documents_dir)
        self.test_cases_path = Path(test_cases_path)
        self.results_path = Path(results_path)
        self.answer_threshold = answer_threshold
        self.use_llm_judge = use_llm_judge
        self.use_faithfulness = use_faithfulness
        self.llm_judge_model = llm_judge_model
        self.ollama_host = ollama_host

    def _load_documents(self) -> list[Path]:
        if not self.documents_dir.exists():
            raise FileNotFoundError(f"Belge klasoru bulunamadi: {self.documents_dir}")
        documents = [p for p in self.documents_dir.rglob("*") if p.is_file()]
        if not documents:
            raise ValueError(f"'{self.documents_dir}' icinde hic belge yok")
        return documents

    def _load_test_cases(self) -> list[dict]:
        with open(self.test_cases_path, encoding="utf-8") as f:
            test_cases = json.load(f)
        if not test_cases:
            raise ValueError(f"'{self.test_cases_path}' icinde hic test case yok")
        return test_cases

    def _resolve_llm_flags(self) -> tuple[bool, bool]:
        """Ollama gercekten erisilebilir mi kontrol eder, degilse ilgili ozellikleri kapatir."""
        use_llm_judge = self.use_llm_judge
        use_faithfulness = self.use_faithfulness
        if (use_llm_judge or use_faithfulness) and not is_ollama_available(self.ollama_host):
            print(
                f"[uyari] Ollama'ya {self.ollama_host} adresinden erisilemedi. "
                "llm_judge/faithfulness bu run icin devre disi birakildi, "
                "sadece semantic_similarity skoru kullanilacak."
            )
            use_llm_judge = False
            use_faithfulness = False
        return use_llm_judge, use_faithfulness

    def run(self, run_name: str | None = None) -> dict:
        documents = self._load_documents()
        test_cases = self._load_test_cases()
        use_llm_judge, use_faithfulness = self._resolve_llm_flags()

        ingest_start = time.perf_counter()
        self.pipeline.ingest(documents)
        ingest_seconds = time.perf_counter() - ingest_start

        results = []
        answer_scores = []
        retrieval_scores = []
        precision_scores = []
        mrr_scores = []
        llm_judge_scores = []
        faithfulness_scores = []
        config = None

        total_cases = len(test_cases)
        for i, case in enumerate(test_cases, start=1):
            pct = i / total_cases * 100 if total_cases else 100
            print(f"[soru {i}/{total_cases} - %{pct:.0f}] {case.get('id', '?')}: {case['question'][:60]}")
            case_start = time.perf_counter()
            query_result = self.pipeline.query(case["question"])
            config = query_result.config  # her query ayni config'i dondurmeli, sonuncusunu tutuyoruz

            answer_score, answer_correct = score_answer(
                case["expected_answer"], query_result.answer, threshold=self.answer_threshold
            )
            answer_scores.append(answer_score)

            expected_sources = case.get("expected_sources", [])
            retrieval_score, retrieval_correct = score_retrieval(expected_sources, query_result.retrieved_chunks)
            if expected_sources:
                retrieval_scores.append(retrieval_score)

            precision = precision_at_k(expected_sources, query_result.retrieved_chunks)
            if precision is not None:
                precision_scores.append(precision)

            mrr = mean_reciprocal_rank(expected_sources, query_result.retrieved_chunks)
            if mrr is not None:
                mrr_scores.append(mrr)

            entry = {
                "id": case.get("id"),
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "actual_answer": query_result.answer,
                "answer_score": round(answer_score, 4),
                "answer_correct": answer_correct,
                "expected_sources": expected_sources,
                "retrieved_sources": [c.source for c in query_result.retrieved_chunks],
                "retrieval_score": round(retrieval_score, 4),
                "retrieval_correct": retrieval_correct,
                "precision_at_k": round(precision, 4) if precision is not None else None,
                "mrr": round(mrr, 4) if mrr is not None else None,
            }

            if use_llm_judge:
                judged = judge_answer_correctness(
                    case["question"],
                    case["expected_answer"],
                    query_result.answer,
                    model=self.llm_judge_model,
                    host=self.ollama_host,
                    threshold=self.answer_threshold,
                )
                if judged is not None:
                    score, correct, reasoning = judged
                    llm_judge_scores.append(score)
                    entry["llm_judge_score"] = round(score, 4)
                    entry["llm_judge_correct"] = correct
                    entry["llm_judge_reasoning"] = reasoning

            if use_faithfulness:
                judged = judge_faithfulness(
                    query_result.answer,
                    query_result.retrieved_chunks,
                    model=self.llm_judge_model,
                    host=self.ollama_host,
                    threshold=self.answer_threshold,
                )
                if judged is not None:
                    score, faithful, reasoning = judged
                    faithfulness_scores.append(score)
                    entry["faithfulness_score"] = round(score, 4)
                    entry["faithfulness_correct"] = faithful
                    entry["faithfulness_reasoning"] = reasoning

            entry["duration_seconds"] = round(time.perf_counter() - case_start, 2)
            results.append(entry)

        if config is None:
            raise RuntimeError("Pipeline hic query calistirmadi, config alinamadi")

        answer_accuracy = _average(answer_scores)
        retrieval_accuracy = _average(retrieval_scores)
        avg_precision_at_k = _average(precision_scores)
        avg_mrr = _average(mrr_scores)
        llm_judge_accuracy = _average(llm_judge_scores)
        faithfulness_accuracy = _average(faithfulness_scores)

        query_seconds_total = sum(entry["duration_seconds"] for entry in results)
        avg_query_seconds = query_seconds_total / len(results) if results else 0.0

        run_record = {
            "run_id": run_name or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ingest_seconds": round(ingest_seconds, 2),
            "query_seconds_total": round(query_seconds_total, 2),
            "avg_query_seconds": round(avg_query_seconds, 2),
            "total_seconds": round(ingest_seconds + query_seconds_total, 2),
            "config": {
                "ingestion_method": config.ingestion_method,
                "parsing_method": config.parsing_method,
                "chunking_method": config.chunking_method,
                "embedding_method": config.embedding_method,
                "indexing_method": config.indexing_method,
                "retriever_method": config.retriever_method,
                "llm_method": config.llm_method,
                "extra": config.extra,
            },
            "num_test_cases": len(test_cases),
            "answer_accuracy": round(answer_accuracy, 4),
            "answer_accuracy_pct": f"{answer_accuracy * 100:.1f}%",
            "retrieval_accuracy": round(retrieval_accuracy, 4) if retrieval_accuracy is not None else None,
            "avg_precision_at_k": round(avg_precision_at_k, 4) if avg_precision_at_k is not None else None,
            "avg_mrr": round(avg_mrr, 4) if avg_mrr is not None else None,
            "llm_judge_accuracy": round(llm_judge_accuracy, 4) if llm_judge_accuracy is not None else None,
            "faithfulness_accuracy": round(faithfulness_accuracy, 4) if faithfulness_accuracy is not None else None,
            "results": results,
        }

        self._append_result(run_record)
        return run_record

    def _append_result(self, run_record: dict) -> None:
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        all_runs = []
        if self.results_path.exists() and self.results_path.stat().st_size > 0:
            with open(self.results_path, encoding="utf-8") as f:
                try:
                    all_runs = json.load(f)
                except json.JSONDecodeError:
                    print(f"[uyari] {self.results_path} bozuk/gecersiz JSON icerdigi icin sifirdan olusturuluyor.")
                    all_runs = []
        all_runs.append(run_record)
        tmp_path = self.results_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(all_runs, f, ensure_ascii=False, indent=2)
        tmp_path.replace(self.results_path)

"""
results/result.json -> results/result.xlsx

JSON dosyasina dokunmaz (experiment.py hala oraya yaziyor, o hala "source of
truth"); bu script sadece onu okuyup Excel'e cevirir. Her yeni run'dan sonra
tekrar calistir:

    python export_results.py

Iki sheet uretir:
  - "Runs"    -> her satir bir run (config + ozet metrikler), model/embedding/
                 llm kombinasyonlarini yan yana karsilastirmak icin.
  - "Details" -> her satir bir run'daki tek bir soru (beklenen/uretilen cevap,
                 tum skorlar), bir run'in nerede zayif kaldigini incelemek icin.
"""

from __future__ import annotations

import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

RESULTS_JSON = Path(__file__).parent / "results" / "result.json"
RESULTS_XLSX = Path(__file__).parent / "results" / "result.xlsx"

RUN_COLUMNS = [
    ("run_id", "run_id"),
    ("timestamp", "timestamp"),
    ("num_test_cases", "num_test_cases"),
    ("ingestion_method", "config.ingestion_method"),
    ("parsing_method", "config.parsing_method"),
    ("chunking_method", "config.chunking_method"),
    ("embedding_method", "config.embedding_method"),
    ("indexing_method", "config.indexing_method"),
    ("retriever_method", "config.retriever_method"),
    ("llm_method", "config.llm_method"),
    ("answer_accuracy", "answer_accuracy"),
    ("retrieval_accuracy", "retrieval_accuracy"),
    ("avg_precision_at_k", "avg_precision_at_k"),
    ("avg_mrr", "avg_mrr"),
    ("llm_judge_accuracy", "llm_judge_accuracy"),
    ("faithfulness_accuracy", "faithfulness_accuracy"),
    ("ingest_seconds", "ingest_seconds"),
    ("avg_query_seconds", "avg_query_seconds"),
    ("total_seconds", "total_seconds"),
]

DETAIL_COLUMNS = [
    "run_id",
    "try_id",
    "id",
    "question",
    "expected_answer",
    "actual_answer",
    "answer_score",
    "answer_correct",
    "expected_sources",
    "retrieved_sources",
    "retrieval_score",
    "retrieval_correct",
    "precision_at_k",
    "mrr",
    "duration_seconds",
    "llm_judge_score",
    "llm_judge_correct",
    "llm_judge_reasoning",
    "faithfulness_score",
    "faithfulness_correct",
    "faithfulness_reasoning",
]


def _get(d: dict, dotted_key: str):
    value = d
    for part in dotted_key.split("."):
        if value is None:
            return None
        value = value.get(part)
    return value


def _autosize(ws) -> None:
    for col_cells in ws.columns:
        length = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells)
        ws.column_dimensions[get_column_letter(col_cells[0].column)].width = min(max(length + 2, 10), 60)


def build_workbook(runs: list[dict]) -> Workbook:
    wb = Workbook()

    runs_ws = wb.active
    runs_ws.title = "Runs"
    runs_ws.append([header for header, _ in RUN_COLUMNS])
    for cell in runs_ws[1]:
        cell.font = Font(bold=True)
    for run in runs:
        runs_ws.append([_get(run, key) for _, key in RUN_COLUMNS])
    runs_ws.freeze_panes = "A2"
    _autosize(runs_ws)

    details_ws = wb.create_sheet("Details")
    details_ws.append(DETAIL_COLUMNS)
    for cell in details_ws[1]:
        cell.font = Font(bold=True)
    for try_id, run in enumerate(runs, start=1):
        run_id = run.get("run_id")
        for entry in run.get("results", []):
            row = []
            for col in DETAIL_COLUMNS:
                if col == "run_id":
                    row.append(run_id)
                    continue
                if col == "try_id":
                    row.append(try_id)
                    continue
                value = entry.get(col)
                if isinstance(value, list):
                    value = ", ".join(value)
                row.append(value)
            details_ws.append(row)
    details_ws.freeze_panes = "A2"
    _autosize(details_ws)

    return wb


def main() -> None:
    if not RESULTS_JSON.exists():
        raise FileNotFoundError(f"{RESULTS_JSON} bulunamadi. Once bir deney calistir (run_demo.py vb.)")
    with open(RESULTS_JSON, encoding="utf-8") as f:
        runs = json.load(f)
    if not runs:
        raise ValueError(f"{RESULTS_JSON} bos, aktarilacak run yok")

    wb = build_workbook(runs)
    wb.save(RESULTS_XLSX)
    print(f"{len(runs)} run -> {RESULTS_XLSX}")


if __name__ == "__main__":
    main()

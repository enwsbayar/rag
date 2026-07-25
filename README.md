# rag_experiment

Bu repo **RAG'in kendisini degil**, RAG'i test eden deney harness'ini icerir.
Asil RAG (ingestion -> parsing -> chunking -> embedding -> indexing -> retriever -> llm)
ayri gelistiriliyor; burasi ona farkli metot kombinasyonlarini (embedding=x/y,
llm=z, vb.) besleyip sonucu `results/result.json`'a yazan test fonksiyonudur.

## Nasil calisir

```
documents/  ----> pipeline.ingest(documents)
test_cases.json -> her soru icin pipeline.query(question)
                 -> cevap + kaynaklar + config toplanir
                 -> evaluators.py ile skorlanir
                 -> results/result.json'a eklenir (append, ustune yazmaz)
```

## Dosyalar

- `rag_interface.py` — **sozlesme**. Arkadasinin RAG'i `RagPipeline` abstract
  class'ini implemente etmeli (`ingest()` ve `query()`). Bu dosyaya dokunulmaz.
- `evaluators.py` — LLM gerektirmeyen, bedava metrikler: cevap dogrulugu
  (semantic similarity, sentence-transformers yoksa otomatik token-overlap'a
  duser), retrieval hit-rate, precision@k, MRR.
- `llm_judge.py` — Ollama uzerinden calisan LLM-as-judge: cevap dogrulugu
  (`judge_answer_correctness`) ve halusinasyon/faithfulness kontrolu
  (`judge_faithfulness`). Ollama calismiyorsa otomatik devre disi kalir.
- `experiment.py` — `RagExperiment` sinifi, asil test-calistirici.
- `example_rag.py` — sozlesmeyi implemente eden basit/sahte bir RAG ornegi
  (gercek LLM/embedding YOK). Harness'in calistigini gostermek icindir.
- `test_cases/test_cases.json` — soru + beklenen cevap + beklenen kaynak
  belge(ler) listesi.
- `documents/` — ingest edilecek ornek belgeler (herhangi bir dosya turu olabilir).
- `results/result.json` — her `run()` cagrisinda buraya yeni bir kayit eklenir.

## Arkadasinin yapmasi gereken

`rag_interface.RagPipeline`'i implemente eden bir class yazmasi yeterli:

```python
from rag_interface import RagPipeline, QueryResult, RagConfig, RetrievedChunk

class BenimRagim(RagPipeline):
    def ingest(self, documents: list[Path]) -> None:
        ...  # parsing + chunking + embedding + indexing burada

    def query(self, question: str) -> QueryResult:
        ...  # retrieval + llm cagrisi burada
        return QueryResult(
            answer=cevap_metni,
            retrieved_chunks=[RetrievedChunk(text=..., source=..., score=...)],
            config=RagConfig(
                ingestion_method="...",
                parsing_method="...",
                chunking_method="...",
                embedding_method="...",
                indexing_method="...",
                retriever_method="...",
                llm_method="...",
            ),
        )
```

## Deneyi calistirma

```bash
pip install -r requirements.txt   # requests eklendi, llm_judge icin gerekli - tekrar calistir
python run_demo.py
```

Farkli bir metot kombinasyonunu test etmek icin `run_name` ile isaretleyip
tekrar calistir; `result.json` icinde birikir, boylece x/y/z metotlarini
birbiriyle karsilastirabilirsin:

```python
from experiment import RagExperiment
from senin_modulun import BenimRagim

exp = RagExperiment(
    pipeline=BenimRagim(embedding="x", llm="z"),
    documents_dir="documents",
    test_cases_path="test_cases/test_cases.json",
)
exp.run(run_name="embedding=x_llm=z")
```

### LLM-as-judge ve faithfulness ile calistirma (opsiyonel)

Bu ikisi Ollama'nin yerelde calisiyor olmasini gerektirir:

```bash
ollama pull llama3      # bir kere, model indirilir
ollama serve             # arka planda calissin (cogu kurulumda otomatik baslar)
```

Sonra:

```python
exp = RagExperiment(
    pipeline=BenimRagim(embedding="x", llm="z"),
    documents_dir="documents",
    test_cases_path="test_cases/test_cases.json",
    use_llm_judge=True,       # cevap dogrulugunu LLM ile degerlendir
    use_faithfulness=True,    # cevap gercekten kaynaklardan mi geliyor, kontrol et
    llm_judge_model="llama3", # istersen baska bir Ollama modeli
)
exp.run(run_name="embedding=x_llm=z_with_judge")
```

Ollama'ya erisilemezse (kapali/kurulu degil) harness cokmez; konsola uyari
basar ve o run icin llm_judge/faithfulness skorlarini atlar, sadece
`answer_score` (semantic similarity) ile devam eder.

## Sonuclari Excel'e cevirme

`result.json` biriktikce (her run bir kayit) okumak zorlasiyor. Farkli
embedding/llm kombinasyonlarini yan yana karsilastirmak icin `results/result.xlsx`
uretebilirsin; `result.json`'a dokunmaz, sadece okur:

```bash
python export_results.py
```

Iki sheet uretir: `Runs` (her satir bir run - config + ozet metrikler) ve
`Details` (her satir bir run'daki tek bir soru - beklenen/uretilen cevap,
tum skorlar). Yeni bir run calistirdiktan sonra tekrar calistirip guncelle.

## result.json formati

Her run icin ozet + soru bazli detaylar:

```json
{
  "run_id": "embedding=x_llm=z",
  "timestamp": "2026-07-24T10:00:00+00:00",
  "config": {
    "embedding_method": "x",
    "llm_method": "z",
    "ingestion_method": "f",
    "...": "..."
  },
  "num_test_cases": 5,
  "answer_accuracy": 0.566,
  "answer_accuracy_pct": "56.6%",
  "retrieval_accuracy": 0.8,
  "avg_precision_at_k": 0.6,
  "avg_mrr": 0.9,
  "llm_judge_accuracy": 0.7,
  "faithfulness_accuracy": 0.95,
  "results": [
    {
      "id": "q1",
      "question": "...",
      "expected_answer": "...",
      "actual_answer": "...",
      "answer_score": 0.72,
      "answer_correct": true,
      "retrieval_correct": true,
      "precision_at_k": 0.5,
      "mrr": 1.0,
      "llm_judge_score": 0.8,
      "llm_judge_correct": true,
      "llm_judge_reasoning": "...",
      "faithfulness_score": 1.0,
      "faithfulness_correct": true,
      "faithfulness_reasoning": "..."
    }
  ]
}
```

`llm_judge_*` ve `faithfulness_*` alanlari sadece ilgili ozellik acikken
(`use_llm_judge=True` / `use_faithfulness=True`) ve Ollama erisilebilirken
dolar; aksi halde `null`/eksik kalir.

## Metrikler ne anlama geliyor

| Metrik | Ne olcer | Maliyet |
|---|---|---|
| `answer_score` | Beklenen ve uretilen cevabin embedding cosine benzerligi (fallback: kelime F1) | Bedava/hizli |
| `retrieval_score` | Beklenen kaynaklarin hepsi getirildi mi (hit/miss orani) | Bedava |
| `precision_at_k` | Getirilen chunk'larin kaci gercekten alakaliydi | Bedava |
| `mrr` | Ilk dogru kaynak kacinci sirada geldi (siralama kalitesi) | Bedava |
| `llm_judge_score` | LLM'e gore cevap anlam olarak dogru mu | Ollama cagrisi (yavas) |
| `faithfulness_score` | Cevap gercekten kaynaklardan mi geliyor (halusinasyon kontrolu) | Ollama cagrisi (yavas) |

## Notlar

- `sentence-transformers` kurulu degilse `evaluators.py` otomatik olarak
  basit kelime-kesisimi (token F1) skoruna duser; harness her turlu calisir,
  sadece skor kalitesi dusuk olur.
- `answer_correct` esigi varsayilan `0.6`; `RagExperiment(..., answer_threshold=0.7)`
  ile degistirilebilir.
- `expected_sources` bos birakilirsa o test case retrieval/precision/mrr
  skorlarina dahil edilmez (sadece cevap dogrulugu olculur).
- `use_llm_judge` ve `use_faithfulness` varsayilan olarak `False` — acmadigin
  surece hicbir Ollama cagrisi yapilmaz, mevcut hizli/bedava akis degismez.

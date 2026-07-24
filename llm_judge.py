"""
Ollama uzerinden calisan LLM-as-judge fonksiyonlari.

Iki ayri yargi verir:
  - judge_answer_correctness: uretilen cevap, beklenen cevapla anlam olarak
    eslesiyor mu? (semantic_similarity'nin daha isabetli alternatifi)
  - judge_faithfulness: uretilen cevap, gercekten getirilen kaynaklardan mi
    geliyor, yoksa RAG uyduruyor mu (halusinasyon kontrolu)?

Ollama'nin yerelde calisiyor olmasi ve ilgili modelin cekilmis olmasi gerekir:
    ollama pull llama3

Ollama'ya erisilemezse (kapali, kurulu degil, model yok) fonksiyonlar None
doner - experiment.py bu durumda uyari basip llm-judge/faithfulness'i o run
icin devre disi birakir, harness cokup durmaz.
"""

from __future__ import annotations

import json

import requests

from rag_interface import RetrievedChunk

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "llama3"
_TIMEOUT_SECONDS = 60
_JUDGE_THRESHOLD = 0.6

_ANSWER_PROMPT = """Sen bir RAG sistemi degerlendiricisisin. Asagidaki soruya \
verilen cevabin, beklenen cevapla ANLAM olarak eslesip eslesmedigini \
degerlendir. Kelime kelime ayni olmasi gerekmez, anlamca dogru ve eksiksiz \
olmasi yeterli. Beklenen cevapta olmayan ekstra detaylar cezalandirilmaz.

Soru: {question}
Beklenen cevap: {expected_answer}
Uretilen cevap: {actual_answer}

Sadece asagidaki JSON formatinda cevap ver, baska hicbir metin ekleme:
{{"score": <0.0 ile 1.0 arasi sayi>, "reasoning": "<tek cumlelik kisa aciklama>"}}"""

_FAITHFULNESS_PROMPT = """Sen bir RAG sistemi degerlendiricisisin. Asagidaki \
kaynak metinlere bakarak, uretilen cevabin bu kaynaklardan gercekten \
cikarilabilir olup olmadigini degerlendir. Cevap, kaynaklarda gecmeyen bilgi \
iceriyorsa (halusinasyon/uydurma) dusuk puan ver.

Kaynak metinler:
{context}

Uretilen cevap: {answer}

Sadece asagidaki JSON formatinda cevap ver, baska hicbir metin ekleme:
{{"score": <0.0 ile 1.0 arasi sayi>, "reasoning": "<tek cumlelik kisa aciklama>"}}"""


def _call_ollama(prompt: str, model: str, host: str) -> str | None:
    try:
        response = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            timeout=_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()["response"]
    except (requests.RequestException, KeyError, ValueError):
        return None


def _parse_judge_response(raw: str) -> tuple[float, str] | None:
    try:
        data = json.loads(raw)
        score = max(0.0, min(1.0, float(data["score"])))
        reasoning = str(data.get("reasoning", ""))
        return score, reasoning
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def judge_answer_correctness(
    question: str,
    expected_answer: str,
    actual_answer: str,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    threshold: float = _JUDGE_THRESHOLD,
) -> tuple[float, bool, str] | None:
    """(skor, dogru_mu, gerekce) doner. Ollama'ya erisilemezse None doner."""
    prompt = _ANSWER_PROMPT.format(question=question, expected_answer=expected_answer, actual_answer=actual_answer)
    raw = _call_ollama(prompt, model, host)
    if raw is None:
        return None
    parsed = _parse_judge_response(raw)
    if parsed is None:
        return None
    score, reasoning = parsed
    return score, score >= threshold, reasoning


def judge_faithfulness(
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    threshold: float = _JUDGE_THRESHOLD,
) -> tuple[float, bool, str] | None:
    """(skor, guvenilir_mi, gerekce) doner. Ollama'ya erisilemezse None doner."""
    if not retrieved_chunks:
        return 0.0, False, "Hic kaynak getirilmemis, cevabin dayanacagi bir metin yok."

    context = "\n---\n".join(chunk.text for chunk in retrieved_chunks)
    prompt = _FAITHFULNESS_PROMPT.format(context=context, answer=answer)
    raw = _call_ollama(prompt, model, host)
    if raw is None:
        return None
    parsed = _parse_judge_response(raw)
    if parsed is None:
        return None
    score, reasoning = parsed
    return score, score >= threshold, reasoning


def is_ollama_available(host: str = DEFAULT_HOST) -> bool:
    try:
        response = requests.get(f"{host}/api/tags", timeout=5)
        return response.ok
    except requests.RequestException:
        return False

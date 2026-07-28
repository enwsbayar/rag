*# Denenecekler - Model/Yontem Onerileri

Bu dosya, RAG pipeline'inin her asamasi icin su ana kadar denediklerimizi ve
denenmemis alternatifleri listeler. Detayli akis/metodoloji icin
`EXPERIMENT-WORKFLOW.md`'ye bakin - bu dosya sadece "hangi model/yontem"
sorusuna odaklanir.

**Kural hatirlatma:** Her seferinde SADECE TEK BIR seyi degistir, nedenini
test et, sonra siradakine gec.

---

## 1. Ingestion (dosya kesfi)

**Model/yontem yok** - ML kullanmiyor, sadece dosya tarama + hash kontrolu
(kod: `ingestion/pipeline.py`, `ingestion/discovery.py`). Deneysel bir
degisken degil.

## 2. Parsing (dosya -> metin cikarma)

**Model/yontem yok** - her dosya turu icin sabit bir kutuphane kullaniliyor
(pdfplumber, python-docx, tree-sitter, duz metin okuma). Tek bilinen acik
nokta: PDF OCR yok (taranmis/image PDF'lerde metin cikmaz) - ama
`documents/`'ta gercek bir PDF olmadigi icin su an bunun bir etkisi yok.

## 3. Chunking (metni parcalara bolme)

**Denedik:**
- `recursive` (varsayilan, run1-6) - sabit boyut (800/100), ayirici hiyerarsisi
- `semantic` (su an test ediliyor) - cumleleri embedding benzerligine gore gruplar

**Denenmemis parametreler (kazanan yontemde ayarlanabilir):**
- `TEXT_CHUNK_SIZE`: 800 -> 400-500 (daha kesin) veya 1200-1500 (daha fazla baglam)
- `TEXT_CHUNK_OVERLAP`: 100 -> degistirilebilir (sadece recursive'te etkili)
- `SEMANTIC_CHUNK_SIMILARITY_THRESHOLD`: 0.5 -> 0.7 (daha kucuk/kesin chunk)
  veya 0.3 (daha buyuk/gevsek chunk) (sadece semantic'te etkili)
- `CODE_CHUNK_MAX_LINES`: 200 -> kod dosyalarimiz kucuk oldugu icin dusuk oncelik

## 4. Embedding - Dokuman (`DOC_EMBED_MODEL`)

**Denedik:**
- `nomic-embed-text` (baseline) - zayif, retrieval_accuracy 0.24
- `bge-m3` (su anki) - buyuk sicrama, retrieval_accuracy 0.86, Turkce dahil
  100+ dili destekliyor

**Denenmemis alternatifler:**
| Model | Turkce destegi | Not |
|---|---|---|
| `mxbai-embed-large` | Belirsiz/zayif (agirlikli Ingilizce) | Guclu genel amacli, indirilmesi gerekir |
| `bge-large` / `bge-small` | bge-m3 kadar degil (m3'un cok-dilli/uzun-context ozel versiyonu) | m3'ten hizli ama muhtemelen Turkce'de daha zayif |
| `snowflake-arctic-embed` | Agirlikli Ingilizce | Yeni nesil, iddiali ama Turkce icin risk |
| `jina-embeddings-v2-*` | **Turkce YOK** (sadece En/De/Es/Zh ikili dil modelleri var) | Denemeye degmez - dil destegi eksik |
| `jina-embeddings-v3` | Cok-dilli (Turkce dahil) ama **Ollama'da desteklenmiyor** (acik issue: ollama/ollama#6922) | Su an kullanilamaz |

**Sonuc:** `bge-m3` zaten en iyi Turkce destekli secenek, buradan kazanc supheli.
Denenirse `mxbai-embed-large` en makul ikinci secenek olurdu ama Turkce
performansi bilinmiyor - test etmeden emin olunamaz.

## 5. Embedding - Kod (`CODE_EMBED_MODEL`)

**Denedik:** Sadece `all-minilm` (hic degistirilmedi).

**Denenmemis alternatifler:**
| Model | Boyut | Not |
|---|---|---|
| `unclemusclez/jina-embeddings-v2-base-code` | ~300MB | Community upload, 30 programlama dilinde egitilmis |
| `manutic/nomic-embed-code` | **7B** (cok buyuk bir embedding modeli icin) | Iddiaya gore CodeSearchNet'te Voyage Code 3'u geciyor, GPU'da agir olabilir |
| `jina-code-embeddings-0.5b/1.5b` | 0.5B/1.5B | Qwen2.5-Coder tabanli, en yeni nesil, Ollama'da resmi bulunamadi (HuggingFace'te var) |
| `embeddinggemma` | 622MB | Google, genel amacli ama kod MTEB'de iyi (68.76) |

**ONEMLI - once bunu kontrol et:** Test setimizde kod'a yonelik 9 soru var
(q12-16, q67-70), bunlarin hepsinde retrieval zaten **hit-rate %100, MRR
~1.0** (tavanda). Yani bu modellerden hicbirini denemek olculebilir bir
fark yaratmaz - darbogaz orada degil. Denemek istenirse bile oncelik
sirasi dusuk olmali.

## 6. Indexing (Qdrant)

**Model/yontem yok** - sadece collection isimlendirme. Embedding modeli
degisince collection adi da degismek ZORUNDA (hash-atlama sessiz hatasi
riski, bkz. `EXPERIMENT-WORKFLOW.md`).

## 7. Retriever (arama)

**Denedik:**
- `TOP_K`: 8 -> 3 (kotulesti) -> 8 -> **5** (su anki)
- **code-route-heuristic**: kod ilgisiz sorularda code_chunks hic sorgulanmiyor
  (MRR'yi 3 kat artiran degisiklik)

**Denenmemis:**
- `TOP_K=3`'u su anki kombinasyonla (bge-m3+coderoute+qwen7b) tekrar dene -
  en dusuk maliyetli, `avg_precision_at_k` hala 0.377 (dusuk), belki
  daha az/temiz context ise yarar
- **Reranking**: retrieve edilen chunk'lari bir cross-encoder (orn.
  `bge-reranker-v2-m3`) ile yeniden siralamak - yeni bir asama eklemek
  gerekir, kod degisikligi
- **Hibrit arama** (dense + BM25/sparse): Qdrant destekliyor ama su an
  kullanilmiyor - anahtar kelime/tam isim arayan sorularda faydali olabilir
- **Kod ve dokuman icin ayri `TOP_K`**: kod koleksiyonu kucuk oldugu icin
  daha dusuk bir top_k kullanmak precision_at_k'deki sabit 0.14'u duzeltebilir

## 8. LLM (generation)

**Denedik:**
- `qwen2.5-coder:3b` (baseline, run1-5) - koda ozel, kucuk, genel metinlerde zayif
- `qwen2.5:7b` (su anki, run6) - buyuk sicrama, answer_accuracy 0.297->0.798

**Denenmemis alternatifler:**
| Model | Not |
|---|---|
| `llama3` (zaten kurulu, su an llm-judge/faithfulness icin kullaniliyor) | Generation icin de denenebilir, ekstra indirme gerekmez |
| `mistral` | Genel amacli, indirilmesi gerekir |
| `qwen2.5:14b` | 7b'den daha buyuk, daha da iyi olabilir ama cok daha yavas + VRAM sinirlarini (RTX 3050, 4GB) zorlayabilir |

**Not:** `faithfulness_accuracy` 7b'ye gecince hafif dustu (0.588->0.552) -
bu kucuk dususun gercek mi olcum gurultusu mu oldugu belirsiz, izlenmeye
deger.

---

## Onerilen sira (dusuk maliyetten yuksege)

1. **TOP_K=3** tekrar dene (su anki kombinasyonla, sifir kod degisikligi)
2. Semantic chunking sonucunu bekle, recursive ile karsilastir
3. Kazanan chunking yonteminde `TEXT_CHUNK_SIZE`/threshold ayarla
4. `llama3`'u generation LLM'i olarak dene (zaten kurulu, ekstra indirme yok)
5. Reranking veya hibrit arama gibi daha buyuk mimari degisiklikler (kod gerektirir)

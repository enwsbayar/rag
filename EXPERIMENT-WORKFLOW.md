# RAG Deney Sureci - Calisma Yontemi

Bu dosya, bu projede (rag_experiment) surekli tekrarladigimiz deney dongusunu
anlatir. Yeni bir Claude oturumu bu depoya girdiginde, once bu dosyayi oku.

## Proje ne

`C:\Users\Bayar\Desktop\rag` bir **test harness'i** - RAG'in kendisi degil.
Gercek RAG (embedding, LLM, Qdrant kullanan) `rag-platform/` klasorunde,
arkadasin gelistirdigi ayri bir proje. Biz onu test ediyoruz:

- `documents/` - test corpus'u (33 farkli formatta dosya: txt, json, yaml,
  csv, pdf, docx, html, go, py...)
- `test_cases/test_cases.json` - 90 soru + beklenen cevap + beklenen kaynak
  dosya(lar)
- `experiment.py` - dokumanlari ingest edip her soruyu sorar, skorlar
- `run_platform.py` - asil calistirilan script (`python run_platform.py`)
- `rag_platform_adapter.py` - bizim harness ile rag-platform arasindaki koprü
- `rag-platform/.env` - **deney degiskenlerinin merkezi** (embedding modeli,
  LLM, TOP_K, chunk boyutu vs.)
- `results/result.json` - her run'in tam sonucu (soru bazinda) burada birikir
- `export_results.py` - result.json'i result.xlsx'e cevirir (Runs + Details
  sheet'leri)

## Amac

Embedding modeli, LLM modeli, TOP_K, chunking yontemini degistirip deneyerek
**en iyi RAG konfigurasyonunu** bulmak. Her deneyin sonucu `result.json`'a
eklenir, `export_results.py` ile Excel'e cevrilir, oradan run'lar karsilastirilir.

## Deney metodolojisi - EN ONEMLI KURAL

**Her run'da SADECE TEK BIR DEGISKEN degistir.** Ayni anda hem embedding hem
TOP_K hem chunk_size degistirirsen, sonuc iyilesse de kotulesse de HANGI
degisikligin etkisi oldugunu asla anlayamazsin. Simdiye kadar hep boyle
ilerledik:

1. Baseline (TOP_K=8, nomic-embed-text) calistirildi
2. Sadece TOP_K 8->3 degistirildi -> sonuc kotulesti (asagida neden var)
3. Sadece embedding nomic-embed-text->bge-m3 degistirildi (TOP_K baseline'a
   geri alindi) -> BUYUK iyilesme
4. Sadece TOP_K 8->5 degistirildi (embedding bge-m3'te sabit kaldi)

Yeni bir deney onerirken de bu kurala uy: "once şunu izole test edelim,
sonra digerini" diye sirayla ilerle, birden fazla seyi ayni runda degistirme.

## ONEMLI: .env git'e gitmiyor

`rag-platform/.env`, `rag-platform/.gitignore` tarafindan ignore ediliyor -
push/pull ile baska bilgisayara TASINMAZ. Repo'da sadece eski/genel bir
`rag-platform/.env.example` (baseline degerleri: nomic-embed-text, TOP_K=8)
takip ediliyor - guncel deney durumunu YANSITMIYOR.

Yani baska bir bilgisayarda bu repo'yu pull ladiginda `.env` dosyasi hic
olmayacak. **Su anda (en son run'daki) gercek `.env` icerigi budur** - yeni
bilgisayarda `rag-platform/.env` dosyasini elle bu degerlerle olustur:

```
OLLAMA_HOST=http://localhost:11434
OLLAMA_EMBED_HOST=http://localhost:11434
OLLAMA_LLM_HOST=http://localhost:11434
QDRANT_HOST=localhost
QDRANT_PORT=6333

CODE_EMBED_MODEL=all-minilm
DOC_EMBED_MODEL=bge-m3
LLM_MODEL=qwen2.5-coder:3b

CODE_COLLECTION=code_chunks
DOC_COLLECTION=doc_chunks_bgem3

TEXT_CHUNK_SIZE=800
TEXT_CHUNK_OVERLAP=100
CODE_CHUNK_MAX_LINES=200
CONFIG_INLINE_MAX_CHARS=1500

TOP_K=5
```

Her yeni deneyde `.env`'i degistirdiginde, **bu bloğu da guncelle** ki bu
dosya hep "su an gecerli olan config" bilgisini tasisin - iki bilgisayar
arasinda gidip gelirken bunu elle senkronize etmen gerekiyor.

**Qdrant verisi de tasınmaz.** Collection'lar (`code_chunks`,
`doc_chunks_bgem3` vs.) Docker volume'unda duruyor, git'e girmiyor. Yani
diger bilgisayarda `.env`'i dogru kursan bile collection'lar bos olacak -
ilk `python run_platform.py` calistirmasinda sifirdan ingest yapilacak
(hizli gecmeyecek, corpus'un boyutuna gore onlarca dakika surebilir). Bu
beklenen bir durum, hata degil.

## .env degistirirken dikkat

`rag-platform/.env` icindeki degerler process baslarken BIR KERE okunup
cache'leniyor. Yani:

1. `.env`'i degistir
2. **Embedding modelini degistiriyorsan** `CODE_COLLECTION` veya
   `DOC_COLLECTION` adini da degistir (orn. `doc_chunks_bgem3`). Aksi halde
   pipeline "zaten indexli" saniyor, eski embedding'leri sessizce kullanmaya
   devam ediyor - hata vermez, yanlis test yapmis olursun.
3. `run_platform.py` icindeki `run_name=` satirini da o run'i tanimlayacak
   sekilde guncelle (orn. `"rag-platform-bgem3-topk5"`).
4. Python surecini YENIDEN baslat (`python run_platform.py`).

## Standing kurallar (kullanicinin acik talimatlari)

- **Izinsiz run baslatma.** Config degisikligini yap, ama `python
  run_platform.py` komutunu calistirmayi kullaniciya birak / once onay al.
  Kullanici genelde run'i kendisi baslatiyor.
- **`results/result.json`'a dokunma / "duzeltmeye" calisma.** Bu dosya
  source of truth, sadece `experiment.py` yazar. Bozuk/bos gorunse bile
  kullaniciya sorulmadan elle degistirme.
- Deneyle ilgisi olmayan kod/format degisikligi yapma (surgical degisiklik).

## Su ana kadarki bulgular (run gecmisi)

| Run | Degisen | answer_acc | retrieval_acc | precision@k | llm_judge | Not |
|---|---|---|---|---|---|---|
| rag-platform-baseline | - (TOP_K=8, nomic-embed-text) | 0.113 | 0.236 | 0.046 | 0.287 | Kod koleksiyonu (fake.go+logger.py, sadece 2 dosya) her sorguda TUM chunk'larini donduruyor; UDHR_first_article_all.txt (120KB, ~150 chunk) embedding'de yanlislikla alakali gorunup top-k'yi domine ediyor |
| rag-platform-topk3 | TOP_K 8->3 | 0.096 ↓ | 0.228 ↓ | 0.065 ↑ | 0.214 ↓ | TOP_K kucultmek gurultuyu azalttiginda dogru chunk'i da elemis (recall dustu) - asil sorun chunk sayisi degil, embedding'in ayirt edememesiymis |
| rag-platform-bgem3 | DOC_EMBED_MODEL nomic->bge-m3 (TOP_K baseline'a donduruldu: 8) | **0.288** ↑↑ | **0.860** ↑↑↑ | 0.212 ↑↑ | **0.515** ↑↑ | Buyuk sicrama - embedding modeli asil darbogazmis |
| rag-platform-bgem3-topk5 | TOP_K 8->5 (bge-m3 sabit) | 0.284 (~ayni) | 0.856 (~ayni) | 0.221 ↑ | 0.514 (~ayni) | Kalite kaybi yok, avg_query_seconds 93s->62.5s (%33 hizli), faithfulness 0.463->0.553 ↑ (daha az gurultu = daha az halusinasyon). k=5 yeni calisma noktasi. |
| rag-platform-bgem3-topk5-coderoute | Kod koleksiyonu artik anahtar-kelime bazli filtreleniyor (bkz. asagi) | 0.297* | 0.856 (~ayni) | **0.380 ↑↑** | 0.535 ↑ | **avg_mrr: 0.241->0.794 (3.3x!)** - dogru kaynak artik cogunlukla context'in 1. sirasinda. Ornekler dogrulandi: kodla ilgisiz sorularda fake.go/logger.py artik hic yok, gercekten kodla ilgili sorularda (q12-16) hala dogru sekilde geliyor - heuristik yanlis pozitif/negatif uretmemis. faithfulness 0.553->0.588 ↑. (*answer_accuracy yeni cok-dilli skorlama araciyla hesaplandi, onceki satirlarla dogrudan kiyaslanamaz) |

## Kod koleksiyonu filtrelemesi (uygulandi)

`rag-platform/retrieval/retriever.py`'ye `_looks_code_related(query)` adinda
basit bir anahtar-kelime kontrolu eklendi (kod, function, class, logger,
Go/Python isimleri vb.). `retrieve()`'in `include_code` parametresi artik
`None` (varsayilan) oldugunda bu kontrole gore otomatik karar veriyor - kod
ile ilgili ipucu yoksa `code_chunks` koleksiyonu hic sorgulanmiyor. Amac:
her sorguda garanti 4/9 slotu dolduran fake.go/logger.py israfini, sadece
gercekten kodla ilgili ~6-7 soruda (90'da) korurken digerlerinde ortadan
kaldirmak. `rag_platform_adapter.py`'daki `retriever_method` etiketine
`+code-route-heuristic` eklendi ki Excel'de bu degisiklik once/sonra olarak
gorunsun.

## Bilinen ama henuz cozulmemis sorunlar

1. **faithfulness_accuracy** run3-run4 arasinda iyilesti (0.46->0.55) ama
   hala mukemmel degil - muhtemelen generation/prompt tarafinda ek kazanc
   var. Ayri bir konu, henuz uzerinde calisilmadi.
2. **[COZULDU] answer_accuracy (semantic similarity) ile llm_judge_accuracy
   arasindaki fark:** answer_accuracy ~0.28 iken llm_judge_accuracy ~0.51
   idi. Kok neden bulundu: `evaluators.py`'deki `_get_embedder()`
   `all-MiniLM-L6-v2` kullaniyordu - bu esas olarak Ingilizce STS/NLI
   verisiyle egitilmis bir model, Turkce cumleler arasindaki gercek anlam
   benzerligini guvenilir olcemiyor (orn. "Belgenin adi X'tir" ile "X adli
   bir dosya" anlamca ayni oldugu halde cosine similarity 0.25 cikmisti,
   esik 0.6). Model `paraphrase-multilingual-MiniLM-L12-v2` (cok dilli,
   Turkce dahil) ile degistirildi. NOT: bu degisiklikten SONRAKI run'larin
   answer_accuracy'si, ONCEKI run'larla (baseline, topk3, bgem3,
   bgem3-topk5) dogrudan kiyaslanamaz - olcum araci degisti. retrieval_accuracy
   ve llm_judge_accuracy bundan etkilenmedi, o karsilastirmalar hala gecerli.

   **Dogrulama:** Duzeltmeyi izole test ettik (`evaluators.score_answer`
   dogrudan cagirilarak) - ayni cumle ciftinde eski model 0.25, yeni model
   0.84 verdi (esik 0.6, yani eskiden "yanlis" sayilirken artik "dogru").
   Duzeltme calisiyor. Ama run5'in genel answer_accuracy ortalamasi run4'e
   gore sadece az yukseldi (0.284->0.297, buyuk bir siçrama degil) - bunun
   sebebi bu bug'in SADECE "aslinda dogru ama farkli kelimelerle yazilmis"
   cevaplari etkilemesi; 90 sorunun cogu zaten gercekten yanlis cevaplar
   (yanlis tarih/isim, "bilgi yok" vb.) iceriyor, bunlari hicbir skorlama
   duzeltmesi "dogru" yapamaz. llm_judge_accuracy (~0.51-0.54) RAG'in
   gercek kalitesinin daha guvenilir bir gostergesi olmaya devam ediyor.

## Siradaki adim (planlandi, henuz calistirilmadi)

**`LLM_MODEL` degistirilecek: `qwen2.5-coder:3b` -> `qwen2.5:7b`**

Neden: retrieval artik neredeyse tavanda (0.856 hit-rate, dogru chunk
cogunlukla 1. sirada - avg_mrr 0.79). Ama `llm_judge_accuracy` hala sadece
~%53.5 - yani dogru bilgi context'e girdigi halde uretilen cevap cogu zaman
tam istenen kaliteyi tutturamiyor. Bu artik retrieval degil **generation**
darbogazina isaret ediyor. Ayrica su ana kadar hep `qwen2.5-coder:3b`
kullanildi - kod'a ozellesmis kucuk bir model, oysa sorularin buyuk
cogunlugu genel dokuman/tarih/hukuk metni (Tolstoy, Insan Haklari
Beyannamesi, futbolcu biyografisi vb.), kodla ilgisi yok. Genel amacli
`qwen2.5:7b` (zaten `ollama list` ile kurulu) bu tur sorularda daha iyi
performans gosterebilir.

Dezavantaj: `qwen2.5:7b` cok daha yavas (tek cagrida ~36s'ye karsi 3b'nin
~6s'si) - 90 soruluk run muhtemelen 3-4 saat surer (llm_judge + faithfulness
zaten llama3 kullaniyor, o degismiyor - sadece generation LLM'i yavaslar).

Yapilacaklar:
1. `.env`: `LLM_MODEL=qwen2.5-coder:3b` -> `qwen2.5:7b` (baska hicbir sey
   degismiyor - TOP_K=5, DOC_EMBED_MODEL=bge-m3, kod-filtreleme hepsi ayni
   kalacak, tek degisken LLM).
2. `run_platform.py`: `run_name="rag-platform-bgem3-topk5-coderoute-qwen7b"`
3. Kullaniciya onay sorulup calistirilacak (standing kural: izinsiz run yok).
4. Sonuc gelince `llm_judge_accuracy` ve `faithfulness_accuracy`'nin
   yukselip yukselmedigine bakilacak - eger yukselirse generation gercekten
   darbogazmis demektir, yukselmezse sorun baska yerde (prompt, chunk
   icerigi vb.) aranmali.

## Nasil yeni bir deney onerirsin (adim adim)

1. `results/result.json`'daki en son run'in ozet metriklerini oku
   (answer_accuracy, retrieval_accuracy, avg_precision_at_k, avg_mrr,
   llm_judge_accuracy, faithfulness_accuracy).
2. Birkac ornek soruyu (`results` listesindeki entry'ler) incele:
   `retrieved_sources` gercekten `expected_sources` ile eslesiyor mu, yoksa
   hala alakasiz dosyalar mi domine ediyor?
3. Bulgudan TEK bir degisiklik oner (embedding, TOP_K, chunk_size, LLM
   modeli, chunking yontemi - hepsi `.env` uzerinden), nedenini acikla.
4. Kullanicidan onay al, `.env` + `run_name`'i guncelle, calistirmayi
   kullaniciya birak.
5. Sonuc gelince tabloyu guncelle, karsilastir, bir sonraki adimi oner.

OLLAMA_HOST=http://localhost:11434
OLLAMA_EMBED_HOST=http://localhost:11434
OLLAMA_LLM_HOST=http://localhost:11434
QDRANT_HOST=localhost
QDRANT_PORT=6333

CODE_EMBED_MODEL=all-minilm
DOC_EMBED_MODEL=snowflake-arctic-embed
LLM_MODEL=qwen2.5:7b

CODE_COLLECTION=code_chunks
DOC_COLLECTION=doc_chunks_arctic_semantic

TEXT_CHUNK_SIZE=800
TEXT_CHUNK_OVERLAP=100
CODE_CHUNK_MAX_LINES=200
CONFIG_INLINE_MAX_CHARS=1500

TEXT_CHUNKING_METHOD=semantic
SEMANTIC_CHUNK_SIMILARITY_THRESHOLD=0.5

TOP_K=5
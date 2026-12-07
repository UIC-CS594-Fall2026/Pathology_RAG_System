# Pathology Image Vector Database + RAG

**CS 594 — Vector Databases · Fall 2026 · University of Illinois Chicago**

A vector database and Retrieval-Augmented Generation system for pathology images.
Pathology images carry rich visual information but little descriptive metadata. This
system tests whether **vector similarity search over existing image descriptions,
combined with RAG, can produce useful descriptive information about an unseen
pathology image.**

Everything runs locally: Postgres + pgvector for storage and search, PLIP for
embeddings, and a local LLM via Ollama for generation. No external API calls.

> **Video demonstration:** https://youtu.be/xqYdd4WsdDE

---

## 1. Team

| Name | Responsibilities |
|---|---|
| Irfan Shaik | Sole team member. Data pipeline, caption construction, embedding layer, pgvector schema and indexing, retrieval, RAG layer, evaluation, demo application, documentation. |

AI assistance is disclosed in detail in [AI_USAGE.md](AI_USAGE.md).

---

## 2. Problem and objectives

PathVQA provides pathology images paired with questions and answers, but **no
captions**. The problem this system addresses: given an image with no description,
can we produce a useful description by retrieving visually similar images that *do*
have descriptive text, and having a language model synthesise from them?

Objectives:

1. Build a vector database over pathology image embeddings.
2. Derive a retrievable text corpus from PathVQA's QA supervision.
3. Retrieve nearest neighbours for an unseen image and generate a description.
4. Answer free-text questions about an unseen image from retrieved evidence.
5. Measure whether retrieval contributes anything, against an explicit control.

### Functionality

- **Image → description.** Embed a query image, retrieve the *k* most similar corpus
  images, synthesise a description from their captions.
- **Image + question → answer.** Same retrieval, with the question steering extraction.
- **Text → image search.** PLIP aligns text and images in one space, so free-text
  queries search the image index directly.
- **Configurable retrieval.** Embedding model, *k*, fusion weight α, caption strategy
  and index type are all switchable at query time, including live in the demo UI.

---

## 3. Dataset and assumptions

**[PathVQA](https://huggingface.co/datasets/flaviagiammarino/path-vqa)** — 32,632 QA
rows over 4,288 unique images.

| Split | Role in this system | Images | QA pairs | yes/no | open-ended |
|---|---|---|---|---|---|
| `train` | **retrieval corpus** (indexed) | 2,599 | 19,654 | 9,751 | 9,903 |
| `validation` | **tuning set** (α, *k*) | 831 | 6,259 | 3,125 | 3,134 |
| `test` | **query set** (reported results) | 858 | 6,719 | 3,362 | 3,357 |
| | **Total** | **4,288** | **32,632** | **16,238** | **16,394** |

Nothing is trained. The split exists because **a retrieval system cannot be evaluated
with queries that are already in its index** — the query would retrieve itself at
distance 0 and "answer" perfectly, measuring nothing.

### Assumptions, and why each was necessary

**1. Image identity must be reconstructed.** PathVQA ships one row per *question* with
no image identifier. The ~32,600 rows cover only ~4,288 distinct images (7.6 questions
each). Identity is established by `sha256` of the raw image bytes.

**2. Captions are synthesised from QA pairs.** This is the central assumption. Since
PathVQA has no captions, the retrievable text is manufactured by rewriting each
image's QA pairs into declarative sentences (§5.2). The quality of this rewrite bounds
the quality of everything downstream.

**3. Cross-split duplicates must be excluded.** PathVQA images come from pathology
textbooks, and the splits are defined per *question*, not guaranteed per *image*. We
therefore did not trust the split labels and checked directly:

| Check | Result |
|---|---|
| Byte-identical image in >1 split (`sha256`) | 1 |
| Near-duplicate groups (perceptual hash) | 8 |
| …spanning more than one split | 4 |
| **Total images flagged and excluded from evaluation** | **9 (0.2%)** |

Low, but non-zero — and these are exactly the images that would have inflated every
metric.

**4. Images are downscaled to 384 px.** PLIP consumes 224×224, so larger storage buys
no retrieval benefit. Originals remain in the HuggingFace cache.

---

## 4. System architecture

```
                          ┌──────────── BUILD (once) ────────────┐

  PathVQA ──► sha256 identity ──► group QA per image ──► rule-based rewrite
     │                                                        │
     │                                                  pseudo_caption  (TEXT)
     │                                                        │
     └──► unique images ──► PLIP image tower ──► 512-d vector │
                                                     │        │
                                                     ▼        ▼
                           ┌──────────────────────────────────────────┐
                           │  Postgres 19 + pgvector 0.8.7            │
                           │   images(pseudo_caption, caption_verbatim)│
                           │   qa_pairs(question, answer)              │
                           │   emb_plip(vector(512))  ← HNSW/IVFFlat   │
                           │   emb_clip(vector(512))  ← baseline       │
                           └──────────────────────────────────────────┘

                          └──────────── QUERY (per request) ──────────┘

  query image ──► PLIP image tower ──► query vector
                                            │
                      cosine ANN  +  SQL filters in ONE statement:
                        split='train', NOT is_cross_split, id<>query
                                            │
                                 top-k image_ids + distances
                                            │
                      JOIN images ──► read pseudo_caption TEXT
                                            │
                  prompt = rules + numbered captions + similarities + question
                                            │
                              Ollama llama3.2:3b (local)
                                            │
                                     description / answer
```

### Two properties worth stating explicitly

**Vectors are never decoded back into text.** Embedding is one-way. The vector search
returns *row IDs*; the caption is then read from a `TEXT` column that was written at
build time. The LLM receives only text.

**The LLM never sees the image.** It is a text-only reasoner over the captions of
visually similar images. That is precisely the hypothesis under test.

### Component map

| Component | File |
|---|---|
| Data layer, identity, leakage detection | [src/pathrag/data.py](src/pathrag/data.py) |
| Caption construction (both strategies) | [src/pathrag/captions.py](src/pathrag/captions.py) |
| Embedding (PLIP/CLIP, device-agnostic) | [src/pathrag/embed.py](src/pathrag/embed.py) |
| Postgres + pgvector access | [src/pathrag/db.py](src/pathrag/db.py) |
| Retrieval, query fusion, sampling | [src/pathrag/retrieve.py](src/pathrag/retrieve.py) |
| Prompting and generation | [src/pathrag/rag.py](src/pathrag/rag.py) |
| Metrics | [src/pathrag/metrics.py](src/pathrag/metrics.py) |
| Schema | [sql/schema.sql](sql/schema.sql) |
| Demo UI | [app/streamlit_app.py](app/streamlit_app.py) |

---

## 5. Implementation details

### 5.1 Vector database: Postgres + pgvector

Chosen over a dedicated vector store (Qdrant, Chroma, FAISS) because **embeddings,
image metadata and QA supervision live in one system**, so approximate search composes
with ordinary SQL predicates in a single statement:

```sql
SELECT i.id, i.pseudo_caption, e.embedding <=> %s AS distance
FROM emb_plip e JOIN images i ON i.id = e.image_id
WHERE i.split = 'train' AND NOT i.is_cross_split AND i.id <> %s
ORDER BY e.embedding <=> %s
LIMIT 5;
```

The self-exclusion and leakage filters are *part of the search*, not a post-filter in
application code. It also runs natively via Homebrew, avoiding Docker's overhead on an
8 GB machine.

**Schema decisions:**

- **One table per embedding model** (`emb_plip`, `emb_clip`) rather than two columns —
  each gets a clean ANN index, and model comparison is a table swap.
- **Two caption columns on the same row** — the caption-strategy ablation is a column
  swap rather than a re-ingest.
- **ANN indexes are not in `schema.sql`** — they are built by
  [scripts/05_build_indexes.py](scripts/05_build_indexes.py) so build time, index size
  and parameters are measurable. No index = exact search = recall ground truth.
- **Vectors are L2-normalised on insert**, so cosine distance (`<=>`) is consistent and
  query-side fusion is well-behaved.

### 5.2 Caption construction

Two strategies, both stored:

| | Strategy | Example |
|---|---|---|
| **A** | `caption_verbatim` — raw concatenation | `Q: is there necrosis? A: no \| Q: what is present? A: liver` |
| **B** | `pseudo_caption` — declarative rewrite **(primary)** | `There is no necrosis. Liver is present.` |

Strategy B is a table of ~40 regular expressions mapping question forms to declarative
templates, with a readable fallback (`Question? Answer.`) when nothing matches.

**Measured rewrite coverage: 77.9%** (25,307 of 32,465 clauses matched a real pattern;
22.1% used the fallback).

Two findings from building this are reported in §7 because they shaped the result.

### 5.3 Embedding models

| Key | Model | Role |
|---|---|---|
| `plip` | [`vinid/plip`](https://huggingface.co/vinid/plip) | **Primary.** CLIP ViT-B/32 fine-tuned on ~200k pathology image–text pairs. |
| `clip` | `openai/clip-vit-base-patch32` | **Baseline.** Identical architecture and 512-d output; only the training data differs. |

Identical architecture is deliberate — it isolates the effect of domain pretraining
rather than confounding it with a change of backbone or dimensionality.

`--device {mps,cuda,cpu}` throughout, so the same code runs on Apple Silicon and on a
GPU node without modification.

> **`transformers` 5.x note.** `get_image_features()` returns a
> `BaseModelOutputWithPooling`, not a tensor; the projected 512-d vector is
> `.pooler_output`, and the projection has **already been applied** (re-applying
> `visual_projection` raises a shape error). [embed.py](src/pathrag/embed.py) handles
> both v4 and v5.

### 5.4 Query-side fusion

```
q = normalise( α · q_img  +  (1 − α) · q_txt )
```

α = 1 is image-only, α = 0 is question-only, in between is fused. This is valid because
PLIP aligns both modalities in one space. Fusing the **query** is sound; fusing the
**corpus** is not, because at query time an image always exists and a question may not.

α was tuned on **validation** (§7.2) and fixed at **1.0** for all reported test results.

### 5.5 Generation

Local Ollama, `llama3.2:3b` primary (`llama3:8b` for a subset comparison), temperature
0 and seed 594 for reproducibility — verified to produce byte-identical output across
repeated calls. `'unknown'` is an explicitly allowed answer so that missing evidence is
measurable rather than confabulated.

---

## 6. Installation and execution

Everything below is a complete path from an empty machine to the running demo.
Total time is roughly **15 minutes**, most of it the dataset download.

### Requirements

Apple Silicon or Linux, ~8 GB RAM, ~10 GB free disk. No GPU required.

| | Version used here |
|---|---|
| Python | 3.11.16 |
| PostgreSQL | 19.0 (Homebrew) |
| pgvector | 0.8.7 |
| torch | 2.15.0 |
| transformers | 5.26.0 |
| psycopg | 3.3.9 |
| streamlit | 1.68.0 |
| Ollama | 0.22.1 |

> **Python version matters.** 3.11 is what this was built and tested on. 3.14 will
> fail — the ML stack has no wheels for it. 3.12/3.13 are untested.

> **Postgres and pgvector major versions must match.** Homebrew's `pgvector` formula
> compiles against whatever `postgresql` is current, so installing `postgresql@17`
> alongside it produces an extension that will not load. Install the pair together.

### Step 1 — Get the code

```bash
git clone https://github.com/UIC-CS594-Fall2026/path-rag-cs544.git
cd path-rag-cs544
```

### Step 2 — Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If that resolves to a combination that fails, use the exact snapshot the reported
results were produced with:

```bash
pip install -r requirements-lock.txt
```

### Step 3 — PostgreSQL with pgvector

**macOS (tested):**

```bash
brew install postgresql@19 pgvector
echo 'export PATH="/opt/homebrew/opt/postgresql@19/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc
brew services start postgresql@19
createdb pathrag
psql pathrag -c "CREATE EXTENSION vector;"
```

**Debian/Ubuntu (not tested here — shape of the commands only):**

```bash
sudo apt install postgresql postgresql-contrib
sudo apt install postgresql-$(pg_config --version | grep -oE '[0-9]+' | head -1)-pgvector
sudo -u postgres createdb pathrag
sudo -u postgres psql pathrag -c "CREATE EXTENSION vector;"
```

Verify the extension loaded — this must print `0.8.7` (or any 0.8.x):

```bash
psql pathrag -c "SELECT extversion FROM pg_extension WHERE extname='vector';"
```

Connection settings come from the environment and default to the local Unix socket,
so nothing needs configuring for a local run:

| variable | default |
|---|---|
| `PATHRAG_DSN` | *(unset — built from the parts below)* |
| `PATHRAG_DB_NAME` | `pathrag` |
| `PATHRAG_DB_HOST` | *(local socket)* |
| `PATHRAG_DB_USER` | *(current OS user)* |
| `PATHRAG_DB_PORT` | `5432` |

Setting `PATHRAG_DSN` overrides all of them, which is how the same scripts run against
a remote host unchanged.

### Step 4 — Local LLM

```bash
ollama pull llama3.2:3b
export OLLAMA_KEEP_ALIVE=30m     # strongly recommended: see note below
```

The Ollama **server must be running** before the demo or the evaluation will work. The
macOS desktop app starts it automatically; otherwise run `ollama serve` in a separate
terminal. Confirm it is up:

```bash
curl -s http://localhost:11434/api/tags | head -c 200
```

> `OLLAMA_KEEP_ALIVE` matters more than it looks. A cold model load costs **~43 s**,
> measured. Warm calls are 0.6–2.0 s. Without this setting the model unloads between
> calls and a 28-minute evaluation becomes hours.

### Step 5 — Build the database

Run in order. Each script is idempotent and refuses to clobber existing data without
`--force`.

```bash
python scripts/01_init_db.py                    # create schema          (~1 s)
python scripts/02_prepare_data.py --full        # download, dedup, caption (~5 min, 5.7 GB)
python scripts/03_embed_images.py --model plip  # encode 4,288 images    (~45 s on MPS)
python scripts/04_load_db.py                    # load rows + vectors    (~1 s)
python scripts/05_build_indexes.py --index hnsw # build the ANN index    (~2 s)
```

Optional — the general-domain CLIP baseline used in §7.1:

```bash
python scripts/03_embed_images.py --model clip
python scripts/04_load_db.py --model clip --embeddings-only
```

Useful flags: `--captions-only` on step 2 rebuilds captions in seconds without
re-downloading or re-embedding (captions are payload, not index); `--status` and
`--drop` on step 5; `--preview` on step 2 to inspect a 200-row sample first.

### Step 6 — Verify the build

```bash
python scripts/01_init_db.py --status
python scripts/05_build_indexes.py --status
```

Expected:

```
pgvector        : 0.8.7
tables present  : emb_clip, emb_plip, emb_plip_caption, images, qa_pairs
row counts      :
    images                 4,288
    qa_pairs              32,632
    emb_plip               4,288
    emb_clip               4,288      # only if you ran the optional CLIP step
    emb_plip_caption           0      # unused; reserved for a caption-vector ablation

emb_plip: 4,288 vectors
  emb_plip_pkey                btree/pk      0.11 MB
  idx_emb_plip_hnsw            hnsw         11.18 MB
```

If `emb_plip` is 0, step 3 or step 4 did not complete. If the counts differ from 4,288 /
32,632, the dataset version has changed upstream — the pipeline still works, but the
numbers in §7 will not match exactly.

### Step 7 — Run the demo

```bash
streamlit run app/streamlit_app.py      # http://localhost:8501
```

Pick a held-out test image from the dropdown, optionally type a question, then press
**Generate description** or **Answer with RAG**. The sidebar exposes every experimental
knob from §7 — embedding model, k, α, caption strategy, search mode — so the results
tables can be reproduced live.

### Reproduce the evaluation

```bash
# retrieval only -- no LLM, seconds to run
python eval/eval_retrieval.py --split validation --alpha-sweep --k 5        # -> §7.2
python eval/eval_retrieval.py --split test --models plip,clip --k 1,5,10    # -> §7.1
python eval/eval_index_sweep.py --modes exact,hnsw --n-queries 120 --k 10   # -> §7.4

# end to end -- 1,460 generations, ~28 min
python eval/eval_rag.py --n-images 150 --per-image 2 --alpha 1.0            # -> §7.3
```

Results are written to [eval/results/](eval/results/) as JSON, plus per-question JSONL
for the RAG run so every reported figure is auditable. All four are deterministic
(temperature 0, fixed seeds) and overwrite their previous output.

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `could not open extension control file ... vector.control` | Postgres and pgvector major versions differ. Reinstall the pair together (see Step 3). |
| `ModuleNotFoundError: pathrag` | Scripts insert `src/` on `sys.path` themselves — this means they were run from outside the repository root. `cd` to the root. |
| `AttributeError: 'BaseModelOutputWithPooling' object has no attribute 'detach'` | A `transformers` 5.x API change. Already handled in `embed.py`; this appearing means a modified copy of that file. See §5.3. |
| Generation takes ~40 s then stalls | Model cold-loading. Set `OLLAMA_KEEP_ALIVE=30m` and confirm the server is up. |
| `ConnectionError` to port 11434 | Ollama server not running. `ollama serve`. |
| Streamlit shows `missing: data/images/...` | Step 2 did not finish; image files are gitignored and must be built locally. |
| Out of memory while embedding | Lower `--batch-size` on step 3, or pass `--device cpu`. |

---

## 7. Evaluation

Queries come from the **test** split; the corpus is the **train** split. The query
image is always excluded from its own results, as are the 9 cross-split duplicates.
Hyperparameters were tuned on **validation** only.

### 7.1 Embedding model: does pathology pretraining help?

250 test images, exact search. **answer-present@k** = fraction of open-ended gold
answers whose text appears anywhere in the retrieved captions.

| model | k | answer-present | mean similarity |
|---|---|---|---|
| **PLIP** | 1 | **0.3868** | 0.9301 |
| **PLIP** | 5 | **0.5432** | 0.9106 |
| **PLIP** | 10 | **0.5867** | 0.9006 |
| CLIP | 1 | 0.3369 | 0.9370 |
| CLIP | 5 | 0.4773 | 0.9225 |
| CLIP | 10 | 0.5385 | 0.9152 |

**PLIP wins at every k** (+4.8 to +6.6 points absolute, 9–15% relative). Domain-specific
pretraining measurably helps.

**A counterintuitive secondary result:** CLIP reports *higher* mean cosine similarity
while retrieving *worse*. Absolute similarity magnitude says nothing about ranking
quality — a useful caution when similarity scores are shown to users.

**answer-present@10 = 0.5867 is a ceiling on end-to-end open-ended accuracy.** The LLM
cannot recover an answer that retrieval never surfaced.

### 7.2 Query fusion: image, text, or both?

250 validation images, k = 5, PLIP.

| α | mode | answer-present@5 | mean similarity |
|---|---|---|---|
| 0.00 | text only | **0.0829** | 0.2794 |
| 0.25 | fused | 0.3824 | 0.4827 |
| 0.50 | fused | 0.4585 | 0.7280 |
| 0.75 | fused | 0.4620 | 0.8777 |
| 0.90 | fused | 0.4700 | 0.9077 |
| **1.00** | **image only** | **0.4792** | 0.9108 |

**Image-only is best, monotonically.** Adding the question to the query vector degrades
retrieval at every mixing level, and text-only retrieval nearly collapses. PathVQA
questions (*"is liver present?"*, *"what is present?"*) repeat across thousands of
images and carry almost no image-discriminative signal.

The `mean similarity` column also exhibits the **modality gap**: text queries sit at
0.279 mean similarity against image vectors versus 0.911 for image queries, because
CLIP-family models place the two modalities in separate regions of the shared space.

All test results therefore use **α = 1.0**.

### 7.3 End-to-end RAG

Run: 292 held-out test questions from 150 query images, **stratified to an exact
146 / 146 yes/no vs open-ended balance**. Five conditions scored on the *same*
questions (paired comparison), 1,460 generations, 28.1 min on `llama3.2:3b` at
temperature 0, seed 594, exact search, PLIP vectors, `pseudo_caption`.
Full per-question rows: [eval/results/rag_llama3.2-3b.jsonl](eval/results/rag_llama3.2-3b.jsonl).

| condition | n | yes/no acc | open EM | open F1 | unknown | latency |
|---|---|---|---|---|---|---|
| **`no_context`** (control) | 292 | **0.342** | **0.014** | **0.022** | 0.003 | 0.58 s |
| `rag_k1` | 292 | 0.644 | 0.178 | 0.288 | 0.055 | 0.94 s |
| `rag_k3` | 292 | 0.671 | 0.199 | **0.304** | 0.086 | 1.02 s |
| `rag_k5` | 292 | 0.726 | 0.192 | 0.286 | 0.089 | 1.00 s |
| `rag_k10` | 292 | **0.733** | **0.233** | 0.293 | 0.065 | 2.03 s |

**Retrieval beats the control decisively at every setting.** Open-ended exact match
goes from 0.014 to 0.233 — a 16x improvement — and yes/no accuracy roughly doubles.
This is the load-bearing result: the system does something the LLM cannot do alone.

#### The control scores *below* chance, and the reason matters

`no_context` yes/no accuracy of 0.342 is worse than a coin flip on a set that is
77 yes / 69 no. That looks like a bug, and it is not. Decomposing it:

| condition | produces a parseable yes/no | accuracy *when* it does |
|---|---|---|
| `no_context` | 65.8 % | **0.521** |
| `rag_k1` | 91.8 % | 0.701 |
| `rag_k3` | 87.0 % | 0.772 |
| `rag_k5` | 90.4 % | **0.803** |
| `rag_k10` | 91.8 % | 0.799 |

Asked a pathology question with no evidence, the model hedges rather than answers —
*"possible"*, *"it is possible but..."* — on **a third of all yes/no questions**. Those
responses are scored wrong, which is correct behaviour for the metric: a hedge is not an
answer. On the questions where it does commit, it scores **0.521: exactly chance**, which
is what theory predicts for a model with no information.

So retrieval is doing **two separable things**, and only the second is the one usually
claimed:

1. **It makes the model willing to answer at all** — parseable rate 65.8 % → ~92 %.
   Concrete evidence in the prompt displaces hedging.
2. **It makes the answer correct** — chance (0.521) → 0.803 at k=5.

Reporting only the headline 0.342 → 0.733 would conflate these and overstate the
reasoning gain. The honest claim is that retrieval contributes a large compliance effect
*and* a large correctness effect, roughly comparable in size.

#### Choice of k

`k=10` wins yes/no accuracy (0.733) and open-ended EM (0.233); `k=3` wins open-ended
token F1 (0.304). The gain from k=5 to k=10 is small (+0.007 yes/no) and costs **2x
latency** (1.00 s → 2.03 s), because the prompt roughly doubles in length.

**k=5 is the better operating point** and is the app default: it is within 0.007 of the
best yes/no accuracy, within 0.018 of the best F1, and half the latency of k=10. The
flat region from k=3 to k=10 also suggests the useful evidence is concentrated in the
first few neighbours, which is consistent with §7.2 — retrieval quality is driven by the
image vector, and the top matches are the only ones reliably similar.

The `unknown` rate rising with k (0.055 → 0.089 at k=5) is a side effect worth noting:
more retrieved captions means more chance that none of them is relevant, and the prompt
explicitly permits `unknown` rather than forcing a guess. That is the intended trade —
an abstention is more useful than a fabricated answer in a clinical-adjacent setting.

### 7.4 Index behaviour

120 test queries, k = 10, 4,288 vectors. Reproduce with
[eval/eval_index_sweep.py](eval/eval_index_sweep.py); output saved to
[eval/results/index_sweep.json](eval/results/index_sweep.json).

Latency is reported at **two levels**, because they lead to opposite conclusions and
only reporting both is honest:

| mode | parameter | recall@10 | **server-side p50** | client-side p50 | ANN plan used |
|---|---|---|---|---|---|
| exact (seq scan) | — | 1.0000 *(ground truth)* | 5.73 ms | 8.66 ms | 0/120 |
| HNSW | `ef_search=10` | 1.0000 | **0.23 ms** | 8.91 ms | 120/120 |
| HNSW | `ef_search=40` | 1.0000 | 0.32 ms | 8.25 ms | 120/120 |
| HNSW | `ef_search=100` | 1.0000 | 0.53 ms | 8.24 ms | 120/120 |
| HNSW | `ef_search=200` | 1.0000 | 0.91 ms | 8.59 ms | 120/120 |

Build cost:

| index | build time | size |
|---|---|---|
| HNSW (`m=16, ef_construction=64`) | 2.08 s | 11.18 MB |
| IVFFlat (`lists=100`) | 0.85 s | 11.74 MB |

**The index makes the search 24.8x faster and costs nothing in recall — but the
application cannot feel it.** Server-side the search drops from 5.73 ms to 0.23 ms.
End-to-end the same change is 0.97x, i.e. no change at all, because the ~8 ms the client
observes is almost entirely driver overhead and socket round trip. The search was never
the bottleneck at this scale.

Three things follow, and they are the actual result of this experiment:

1. **HNSW is free accuracy-wise here.** Recall is 1.0000 at every `ef_search` from 10 to
   200. The approximation never approximates: with 4,288 vectors the graph search
   reaches the true top-10 every time. The recall/speed trade-off that ANN indexes exist
   to manage **is not being exercised** — that part does need a far larger corpus.
2. **`ef_search` is pure cost at this size.** Server time rises monotonically
   (0.23 → 0.91 ms) across the sweep while recall stays pinned at 1.0000, so the lowest
   setting is the correct one. Tuning it upward buys nothing.
3. **Optimising the index would be the wrong next step.** 97% of the observed per-query
   latency is overhead outside the search. Batching queries or moving the client into
   the same process would help; a better index would not.

#### A measurement artefact worth recording

The first attempt at this used plain `EXPLAIN ANALYZE` and reported the sequential scan
at **226 ms** against HNSW's 10 ms — an apparent 22x gap in the same direction, which
looked like confirmation. It was an artefact: `EXPLAIN ANALYZE` instruments every plan
node, and a sequential scan touches 4,288 rows where the HNSW path touches ~10, so the
instrumentation overhead lands almost entirely on one side. Re-measuring with
`EXPLAIN (ANALYZE, TIMING OFF)` put the sequential scan at 5.73 ms. The script uses
`TIMING OFF` for this reason, and also asserts that the `hnsw` rows really did plan an
index scan (120/120 above) rather than silently falling back to a scan.

---

### 7.5 Rejecting out-of-domain queries

A vector search always returns *k* rows. Nothing in the search itself can say that a
query does not belong to the corpus: upload a photograph of a logo and pgvector will
return the five closest pathology slides, and the generator will describe them. The only
signal available is the similarity.

Top-1 cosine similarity against the 2,599-image train corpus, over **all 856 held-out
test images** (query image excluded), against one non-pathology control:

| query | top-1 similarity |
|---|---|
| Real pathology — minimum | 0.8272 |
| Real pathology — 1st percentile | 0.8427 |
| Real pathology — 5th percentile | 0.8740 |
| Real pathology — median | 0.9333 |
| **Non-pathology control** (a flat logo) | **0.777** |

The two populations do not overlap on this data. A cut-off of **0.80** sits between them
and rejects **0.00%** of the 856 real images; the check is implemented as
`retrieve.domain_verdict()` and wired into the demo, where an uploaded image below the
cut-off is flagged before anything is generated.

**This is a guard, not a classifier, and the README should not be read as claiming
otherwise.** The in-domain side is measured properly (n = 856). The out-of-domain side
is a *single point*, so the false-accept rate is entirely unknown — a photograph of
tissue that is not pathology, or a histology-like texture, could plausibly score above
0.80. That is why the demo warns and offers an override rather than blocking outright.
Establishing a real threshold needs a labelled out-of-domain set, which was not built.

---

## 8. Known limitations

1. **Captions are synthesised, not real.** Every description is derived from QA pairs by
   regex. 22.1% of clauses use the generic `Question? Answer.` fallback, and the rewrite
   is grammatical but not fluent (*"This occur in the liver"* — verbs are not conjugated).
   A genuine caption corpus would almost certainly change the results.

2. **The corpus is too small to exercise the recall/speed trade-off.** 2,599 indexed
   images is enough to show HNSW is 24.8x faster at the search (§7.4) but not enough to
   make it *lose* anything: recall is 1.0000 at every `ef_search` setting from 10 to 200.
   The trade-off ANN indexes exist to manage therefore never appears, and no statement
   about where the crossover lies can be supported by this data. Showing it needs a
   corpus roughly two orders of magnitude larger than this hardware holds, which is what
   the Chameleon allocation would have been for. **That experiment was not implemented or
   run.**

3. **Per-query latency is dominated by overhead, not search.** 97% of the ~8 ms a client
   observes is driver and round-trip cost (§7.4). Every latency figure in this report is
   therefore a measurement of this deployment, not of pgvector, and would not transfer to
   a setup with connection pooling or an in-process client.

4. **Retrieval quality is moderate.** answer-present@10 of 0.587 means ~41% of
   open-ended questions have *no* supporting evidence in the retrieved captions. PLIP
   was trained on pathology images shared on social media; PathVQA images are textbook
   figures with annotations, arrows and panel layouts — a real domain shift.

5. **Similarity scores are compressed *within* the domain.** PLIP similarities for real
   pathology occupy a narrow 0.83–0.99 band, so absolute scores are weak evidence of
   *which* neighbour is relevant — on the image in §7.3 the correct neighbour scored
   0.896 against four wrong ones at 0.879–0.885, a gap of eleven thousandths. Ranking
   within that band is unreliable. Separating pathology from non-pathology is a
   different and easier question, and §7.5 shows the scores do support it.

6. **Description quality is not measured automatically.** There is no ground-truth
   caption to compare against — that is the premise of the project. Assessing
   `describe()` output requires a human rubric or an LLM judge; neither was run.

7. **Generator is small.** `llama3.2:3b` was chosen for an 8 GB machine. The 3B-vs-8B
   comparison is scaffolded (`--model`) but was not run at scale.

8. **Sampling is stratified only by answer type.** No stratification by organ system,
   so per-organ performance is unknown. ~858 test images would give only 30–40 per
   organ, too thin to analyse.

9. **Yes/no questions dominate.** ~50% of answers are "yes" or "no". Results are always
   reported split, but the open-ended subset is the more informative half and the
   smaller effective sample.

10. **The generator wastes most of the evidence it is given.** answer-present@10 is 0.587
   (§7.1) but open-ended exact match is only 0.233 (§7.3) — so when the correct answer
   *is* present in the retrieved captions, the 3B model converts it into a correct answer
   roughly 40% of the time. The bottleneck at this point is generation, not retrieval,
   which is the strongest argument for the untested 8B comparison in limitation 7.

11. **Yes/no accuracy is partly a compliance effect, not reasoning.** As §7.3 shows,
    about a third of the control's gain comes from retrieval making the model answer
    instead of hedge, rather than from making it answer correctly. Any comparison with
    published PathVQA numbers should account for how non-committal responses are scored;
    here they count as wrong.

---

## 9. AI usage disclosure

See **[AI_USAGE.md](AI_USAGE.md)** for a detailed, per-session account of which AI tools
were used, for what, which files were affected, and how the output was verified or
corrected.

---

## Repository layout

```
README.md                  all required documentation sections 1-9
AI_USAGE.md                AI usage disclosure
requirements.txt           dependencies (loose)
requirements-lock.txt      exact versions the reported results were produced with

src/pathrag/
  db.py                    connection, schema application, table counts
  data.py                  dataset indexing, dedup, leakage detection
  captions.py              QA pairs -> declarative pseudo-captions
  embed.py                 PLIP / CLIP encoders, image + text towers
  retrieve.py              query fusion, vector search, search modes
  rag.py                   prompt construction, Ollama generation
  metrics.py               exact match, token F1, retrieval metrics

scripts/                   numbered pipeline, run in order
  01_init_db.py            create schema
  02_prepare_data.py       download, dedup, caption
  03_embed_images.py       encode images
  04_load_db.py            load rows + vectors
  05_build_indexes.py      build/drop ANN indexes, log build cost

eval/
  eval_retrieval.py        sections 7.1, 7.2  (no LLM)
  eval_rag.py              section 7.3        (end to end)
  eval_index_sweep.py      section 7.4        (recall vs latency)
  results/                 JSON summaries + per-question JSONL

app/streamlit_app.py       interactive demo
sql/schema.sql             schema with design rationale in comments
data/                      gitignored: images, embeddings, processed JSONL
```

All documentation lives in this file and `AI_USAGE.md`; there are no separate `docs/`
pages.

# AI Usage Disclosure

**Course:** CS 594 — Vector Databases, Fall 2026
**Student:** Irfan Shaik (sole team member)
**Period covered:** 4 December 2026 onward

This file is maintained as the project is developed, not reconstructed at submission
time.

---

## Summary

**AI assistance was used extensively on this project.** An AI coding assistant wrote
the majority of the source code in `src/pathrag/`, `scripts/`, `eval/` and `app/`,
working from my requirements and under my direction in an interactive session. I made
the architectural decisions listed below, directed the work, reviewed output, and
required changes where I judged the approach wrong. I am stating the extent plainly
rather than minimising it.

A separate point of clarification: **Ollama and `llama3.2:3b` are not development
tools here — they are components of the system under study** (the generator in the RAG
pipeline). They are described in the README's architecture section. They are listed in
the table below only for completeness.

---

## Tools

| Tool | Model | Interface | Used for |
|---|---|---|---|
| Claude Code | Claude Opus 5 (`claude-opus-5`) | VS Code extension | Project planning, code authoring, debugging, documentation |
| Ollama | `llama3.2:3b`, `llama3:latest` | Local CLI / Python client | **System component**, not development assistance |

---

## Decisions I made myself

These were my choices, not the assistant's. In several cases the assistant had
proposed something different.

| Decision | Note |
|---|---|
| **Postgres + pgvector** as the vector store | My choice, over the assistant's initial suggestion of Qdrant or Chroma. My reasoning: data and embeddings stay in one place. |
| **Local Ollama** rather than a hosted API | My choice, to avoid API keys and cost. |
| Keep the generator small enough not to strain the laptop | My constraint; the assistant sized the model to it. |
| Project folder structure | I created the directory tree and placeholder files myself after reviewing a proposed layout. |
| Run the CLIP baseline rather than skip it | The assistant had deferred it; I asked whether it had been done and chose to include it. |
| **Add stratified sampling** to the evaluation | I asked whether the splits were stratified. They were not. The assistant then implemented stratification by answer type. |
| **Fix the α fusion gap before running the evaluation** | The assistant disclosed that query-side fusion was unimplemented; I directed that it be completed first. |
| Build the demo UI before running the full evaluation | My sequencing decision. |
| Environment setup | I personally ran `brew install postgresql@19 pgvector`, `createdb`, `CREATE EXTENSION vector`, `pip install -r requirements.txt` and `ollama pull`. |

I also stopped the assistant early in the project when it created a large scaffold
without asking first, and had it delete the entire tree so we could restart with my
approval at each step.

---

## Log

### 1. Planning and scoping — 4 Dec 2026
- **Asked for:** read `project_description.txt`, produce a step-by-step plan for the
  remaining time before the deadline.
- **Produced:** a 12-step build plan, which I kept as a working checklist during
  development and removed before submission; and the core design idea of deriving a
  retrievable text corpus from aggregated PathVQA QA pairs, since PathVQA ships no
  captions.
- **Affected:** overall project direction, later reflected in README §2–§4.
- **How I verified:** I checked the plan against the eight required documentation
  sections and the deadline in `project_description.txt` myself.

### 2. Environment and stack — 4 Dec 2026
- **Asked for:** advice on Python version and on running an LLM locally on my hardware.
- **Produced:** recommendation of Python 3.11 (my system default was 3.14, which lacks
  wheels for the ML stack); the finding that Homebrew's `pgvector` compiles against the
  current default Postgres, so `postgresql@19` was required rather than the
  `postgresql@17` initially suggested; native Postgres instead of Docker.
- **Affected:** `requirements.txt`, README §6.
- **How I verified:** I ran the commands and confirmed
  `SELECT extversion FROM pg_extension` returned `0.8.7`. The assistant's first
  suggestion (`postgresql@17`) was wrong and would have produced an unloadable
  extension; it corrected this after querying Homebrew.

### 3. Schema — 4 Dec 2026
- **Asked for:** the database schema, after I questioned whether it should come before
  embedding (it should; the step order was changed on my point).
- **Produced:** `sql/schema.sql`, `src/pathrag/db.py`, `scripts/01_init_db.py`.
- **Design contributions by the assistant:** one table per embedding model rather than
  two columns, so each gets a clean ANN index; two caption columns on the same row so
  the caption ablation is a column swap; ANN indexes built by a separate script so
  build time and size are measurable; `image_key` as a `sha256` content hash, since
  PathVQA has no image identifier.
- **How I verified:** I inspected `\dt` and `\d images` output and questioned the
  purpose of `emb_clip`, which the assistant justified as the domain-pretraining
  control before I accepted it.

### 4. Data pipeline — 4 Dec 2026
- **Asked for:** the data layer.
- **Produced:** `src/pathrag/data.py`, `src/pathrag/captions.py`,
  `scripts/02_prepare_data.py`.
- **Notable:** hashing uses `Image(decode=False)` so pass 1 decodes no images; leakage
  detection runs at both `sha256` and perceptual-hash level.
- **How I verified:** I asked the assistant to explain every function in `data.py`
  before accepting it, and asked follow-up questions about what is stored in the
  database and why train/test splits are used in a system that trains nothing. Two of
  my questions exposed misconceptions in my own understanding, which were corrected;
  one exposed that I had misunderstood embeddings as reversible to text, which they are
  not.

### 5. Caption construction — iterated three times — 4 Dec 2026

This is the clearest example of AI output needing correction, so it is recorded in
detail.

- **First version:** the assistant estimated 92% rewrite coverage from test cases it
  had written itself. On real data, coverage was **62.8%** — the estimate was circular,
  which the assistant flagged.
- **Second version:** loosening the patterns raised coverage to 87.5% but produced
  broken text, e.g. *"The liver stem cells (oval cells) located is located in the in the
  canals of hering."* The assistant identified that it had optimised a proxy metric at
  the expense of the actual goal, and added a rule restricting grammatical inversion to
  captures of ≤8 words. Coverage fell deliberately to **77.9%** with far better output.
- **Third version:** inspecting real generated captions revealed that the two most
  frequent questions in the dataset — `what is present?` (6,817 occurrences) and
  `where is this?` (1,151) — were being mangled into *"The present is lymph node"* and
  *"The this is located in the urinary."* **24.5% of all clauses were malformed.**
  Explicit patterns were added, reducing malformed clauses to **0.0%**.
- **How I verified:** by reading the sample captions printed after each run rather than
  trusting the coverage percentage. The final numbers are in
  `data/processed/prepare_report.json`.

### 6. Embedding layer — 4 Dec 2026
- **Produced:** `src/pathrag/embed.py`, `scripts/03_embed_images.py`.
- **Bug found and fixed:** the first full run crashed with
  `'BaseModelOutputWithPooling' object has no attribute 'detach'`. `transformers` 5.x
  returns an output object from `get_image_features()` rather than a tensor. The
  assistant probed the object, established that `.pooler_output` is already the
  projected 512-d vector, and that re-applying `visual_projection` fails. Documented in
  README §5.3.
- **How I verified:** the script's own sanity checks — unit norms (1.000000), self
  similarity 1.0, and a plausible 0.673 between two different images.

### 7. Retrieval, RAG and metrics — 4 Dec 2026
- **Produced:** `src/pathrag/retrieve.py`, `src/pathrag/rag.py`,
  `src/pathrag/metrics.py`, `scripts/04_load_db.py`, `scripts/05_build_indexes.py`.
- **Design contributions by the assistant:** the `no_context` control condition; the
  `'unknown'` escape hatch so missing evidence is measurable; splitting yes/no and
  open-ended metrics; `answer-present@k` as an upper bound on achievable accuracy.
- **Gap the assistant disclosed unprompted:** query-side α fusion existed in
  `retrieve.py` but was never wired into the evaluation. I directed that it be fixed
  before any evaluation was run.
- **How I verified:** I had the assistant explain the prompt structure and the full
  query path, and I corrected my own misunderstanding of how retrieved vectors become
  prompt text.

### 8. Evaluation design — 4 Dec 2026
- **Produced:** `eval/eval_retrieval.py`, `eval/eval_rag.py`.
- **My intervention:** I asked whether the data was stratified. It was not — sampling
  was uniform random, which left the yes/no vs open-ended balance to chance (skew of up
  to 34 questions in 300, varying per seed). Stratification by answer type was added at
  my direction and verified across five seeds.
- **Methodological point raised by the assistant:** α must be tuned on the validation
  split, not test, or the reported test numbers would be contaminated. The sweep was
  moved accordingly.
- **Results:** README §7.1, §7.2, §7.4 (4 Dec), §7.3 (6 Dec).

### 9. Demo application — 4 Dec 2026
- **Produced:** `app/streamlit_app.py`.
- **How I verified:** launched it and exercised it in the browser.

### 10. Documentation — 4 Dec 2026
- **Produced:** this file and `README.md`, written by the assistant from the project's
  actual measured results and the required section list I supplied from the template
  repository.
- **How I verified:** all figures in the README are traceable to files in
  `eval/results/` and `data/processed/prepare_report.json`. I am responsible for the
  claims in it.

---

### 11. End-to-end RAG evaluation run — 6 Dec 2026
- **Asked for:** run the full evaluation that README §7.3 was holding a placeholder for.
- **Produced:** `eval/results/rag_llama3.2-3b.{jsonl,json}` — 1,460 generations over 292
  stratified test questions in 28.1 min; then README §7.3 and limitations 9 and 10,
  written from those numbers.
- **My decision:** I was given the choice of running this or protecting the time for the
  video, and chose to run it, having been told in advance that the result might show
  retrieval adding nothing. It did not: retrieval beat the no-context control at every
  setting.
- **Analysis contributed by the assistant:** the control's yes/no accuracy came out at
  0.342 — below chance. Rather than report that figure as-is, the assistant decomposed it
  and found the model emits a parseable yes/no only 65.8% of the time without evidence,
  and scores exactly chance (0.521) when it does commit. This splits the measured gain
  into a compliance effect and a correctness effect, and is now stated in §7.3 as a
  caution against overstating the reasoning improvement. It also recommended k=5 over the
  nominally better k=10 on a latency argument.
- **How I verified:** the per-question rows in the `.jsonl` are auditable, and every
  figure in §7.3 is recomputable from them.

### 12. Reproducibility audit of the setup instructions — 6 Dec 2026
- **Asked for:** I asked whether the README really contained everything someone else
  would need to start the project, since the professor requires the commands.
- **Found by the assistant, on checking every command and link in the file:**
  - `eval/eval_index_sweep.py` was **referenced in two sections but did not exist** —
    the §7.4 recall/latency table had been produced by an unsaved ad-hoc run and was
    not reproducible by anyone.
  - `eval/eval_scaling.py` was linked from limitation 2 and described as "scaffolded",
    which was **false** — the file did not exist.
  - No `git clone` step, no Linux instructions despite Linux being listed as supported,
    no mention that the Ollama **server** must be running, no way to verify a build had
    succeeded, and an "expected output" block that did not match what the scripts print.
- **Produced:** `eval/eval_index_sweep.py` (written, then run, so §7.4 now cites a saved
  artifact); a rewritten §6 with seven numbered steps, macOS and Linux paths,
  verification commands with real output, and a troubleshooting table of the failures
  actually hit during development; `requirements-lock.txt` with the exact tested
  versions; an expanded repository layout.
- **Corrected claims:** limitation 2 now states plainly that the scaling experiment was
  never implemented or run, instead of implying a scaffold existed.
- **How I verified:** every markdown link and every `python ...` command in the README
  was checked to resolve to a file that exists, and the `--status` output quoted in §6
  was copied from an actual run rather than written from memory.

### 13. Correcting the index-behaviour result — 6 Dec 2026
- **Asked for:** I asked how to inspect the Postgres tables directly, to see the data
  and understand what the database actually holds.
- **What this uncovered:** running the similarity search by hand in `psql` with
  `EXPLAIN ANALYZE` showed the sequential scan at 226 ms against HNSW's 10 ms. That
  contradicted README §7.4, which claimed approximate indexing "provides no measurable
  benefit at this corpus size".
- **Both numbers turned out to be wrong, in opposite directions:**
  - The 226 ms was an **artefact of `EXPLAIN ANALYZE`**, which instruments every plan
    node; a sequential scan touches 4,288 rows where HNSW touches ~10, so almost all the
    instrumentation cost landed on one side. Re-measured with `TIMING OFF`, the
    sequential scan is 5.73 ms.
  - The original §7.4 claim was wrong because every latency in it was measured
    **client-side**, where an ~8 ms driver and socket round trip swamps the search
    entirely. Server-side the index is **24.8x faster** (5.73 ms -> 0.23 ms).
- **Produced:** server-side timing added to `eval/eval_index_sweep.py` (including a guard
  that asserts the `hnsw` rows really planned an index scan rather than silently falling
  back); §7.4 rewritten to report both measurement levels and to state the artefact
  explicitly; limitation 2 rewritten; a new limitation 3 noting that 97% of observed
  latency is overhead, so the latency figures describe this deployment rather than
  pgvector.
- **How I verified:** the corrected numbers come from a saved, re-runnable artifact
  (`eval/results/index_sweep.json`) rather than an ad-hoc `psql` session, and the sweep
  reports the speedup ratio itself so it cannot drift from the prose.
- **Worth noting:** the assistant had written the original §7.4 claim, and found its own
  error only because I asked an unrelated question about inspecting the database.

### 14. Out-of-domain rejection — 6 Dec 2026
- **Asked for:** I asked what happens when a user uploads an image that is not from the
  test set, and then whether such an image could be rejected.
- **What the assistant checked first:** rather than answering from the code, it encoded a
  non-pathology image (the UIC logo) through the real pipeline. The system returned five
  pathology slides at similarity 0.756–0.777 and would have generated a description from
  them — there was no rejection mechanism of any kind.
- **Produced:** `retrieve.domain_verdict()` with a 0.80 cut-off, wired into the demo as a
  warning with an explicit override; README §7.5; a sidebar control so the threshold can
  be demonstrated.
- **How the threshold was chosen:** measured, not guessed. Top-1 similarity was computed
  for **all 856** held-out test images, not a sample. The lowest any real pathology image
  scored was 0.8272; the non-pathology control scored 0.777. A 0.80 cut-off rejects
  0.00% of the 856.
- **Limitation the assistant stated without being asked:** the in-domain side is measured
  on 856 images but the out-of-domain side is a single point, so the false-accept rate is
  unknown. It recommended a warning with an override rather than a hard block, and said
  so in both the code comment and README §7.5, rather than presenting the guard as a
  validated classifier.
- **Correction to an earlier claim:** limitation 5 previously said similarity
  “thresholding is unsafe” without qualification. That is true for ranking within
  pathology and false for separating pathology from non-pathology; the limitation now
  distinguishes the two cases.

---

## Still to be logged

- Video demonstration
- Any further changes before submission

*(Append an entry per session: what was asked, what was generated, which files it
touched, how it was verified, and where the assistant was wrong.)*

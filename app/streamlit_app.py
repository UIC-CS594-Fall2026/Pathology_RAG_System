#!/usr/bin/env python3
"""
Interactive demo for the PathVQA Vector DB + RAG system.

    streamlit run app/streamlit_app.py

Two query sources:
  * a held-out TEST image -- its PLIP vector is already cached, so no model
    needs loading and the ground-truth QA can be shown alongside for
    comparison.
  * an uploaded image -- requires the PLIP encoder, which is loaded lazily
    on first upload. Avoiding that load in the common case keeps ~600 MB
    free, which matters because Ollama wants ~2.5 GB of the same 8 GB.

The sidebar exposes the experimental knobs (embedding model, k, alpha,
caption strategy, index mode) so the comparisons in the evaluation can be
demonstrated live rather than only read off a table.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathrag import db as DB            # noqa: E402
from pathrag import embed as E          # noqa: E402
from pathrag import rag as RAG          # noqa: E402
from pathrag import retrieve as R       # noqa: E402

st.set_page_config(page_title="Pathology Vector DB + RAG",
                   page_icon="M", layout="wide")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_vectors(model_key: str) -> dict[str, np.ndarray]:
    path = ROOT / "data" / "embeddings" / f"{model_key}.npz"
    if not path.exists():
        return {}
    keys, arr, _ = E.load(path)
    return dict(zip(keys, arr))


@st.cache_resource(show_spinner="Loading PLIP encoder (first upload only)...")
def load_encoder(model_key: str):
    """Lazy: only materialised when an image is actually uploaded."""
    device = E.pick_device("auto")
    model, processor, hf_id = E.load_encoder(model_key, device)
    return model, processor, device, hf_id


@st.cache_data(show_spinner=False)
def corpus_stats() -> dict:
    with DB.connect() as conn:
        rows = conn.execute(
            "SELECT split, count(*), sum(n_qa) FROM images GROUP BY split"
        ).fetchall()
        return {r[0]: {"images": r[1], "qa": r[2]} for r in rows}


@st.cache_data(show_spinner=False)
def test_image_options(n: int = 200) -> list[dict]:
    with DB.connect() as conn:
        return R.sample_queries(conn, split="test", n=n, seed=594)


# ---------------------------------------------------------------------------
def encode_upload(file, model_key: str) -> np.ndarray:
    from PIL import Image
    model, processor, device, _ = load_encoder(model_key)
    img = Image.open(file).convert("RGB")
    tmp = ROOT / "data" / "_upload_tmp.jpg"
    img.save(tmp, "JPEG", quality=92)
    try:
        return E.encode_images([tmp], model, processor, device,
                               batch_size=1, progress=False)[0]
    finally:
        tmp.unlink(missing_ok=True)


def show_thumb(col, rel_path: str, caption: str) -> None:
    p = ROOT / rel_path
    if p.exists():
        col.image(str(p), caption=caption, use_container_width=True)
    else:
        col.warning(f"missing: {rel_path}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Configuration")

stats = corpus_stats()
corpus_n = stats.get("train", {}).get("images", 0)
st.sidebar.caption(
    f"corpus (train): **{corpus_n:,}** images  \n"
    f"queries (test): **{stats.get('test', {}).get('images', 0):,}** images"
)

model_key = st.sidebar.selectbox(
    "Embedding model", ["plip", "clip"], index=0,
    help="plip = pathology-domain CLIP (primary). clip = general-domain "
         "baseline; measurably worse on this corpus.")
table = f"emb_{model_key}"

k = st.sidebar.slider("Neighbours (k)", 1, 10, 5)

alpha = st.sidebar.slider(
    "Fusion weight alpha", 0.0, 1.0, 1.0, 0.05,
    help="1.0 = image only (best, per the validation sweep). "
         "0.0 = question only. Lower values measurably degrade retrieval: "
         "PathVQA questions carry little image-discriminative signal.")

caption_field = st.sidebar.selectbox(
    "Caption strategy", list(R.CAPTION_FIELDS), index=0,
    help="pseudo_caption = declarative rewrite (primary). "
         "caption_verbatim = raw Q/A concatenation (ablation baseline).")

mode = st.sidebar.selectbox(
    "Search mode", ["exact", "hnsw", "ivfflat"], index=0,
    help="exact = brute-force sequential scan (ground truth). "
         "At ~2.6k vectors HNSW gives identical recall and no speedup.")

llm_model = st.sidebar.selectbox(
    "Generator", [RAG.DEFAULT_MODEL, RAG.LARGE_MODEL], index=0,
    help="3B is the primary (8 GB-safe). 8B is used only on a small subset "
         "in the evaluation.")

ood_threshold = st.sidebar.slider(
    "Out-of-domain cut-off", 0.0, 1.0, R.OOD_THRESHOLD, 0.01,
    help="An uploaded image whose best match falls below this is flagged as "
         "probably not pathology. Measured over all 856 held-out test "
         "images, the worst real one scored 0.827; a logo scored 0.777. "
         "Set to 0 to disable the check.")

st.sidebar.divider()
st.sidebar.caption(
    "Retrieval is restricted to the train split and excludes the query "
    "image itself plus any image flagged as a cross-split duplicate."
)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Pathology Image Vector Database + RAG")
st.caption(
    "The query image is embedded with PLIP and matched against a corpus of "
    "pathology images. The **captions of its nearest neighbours** become the "
    "evidence a local LLM reasons over. The model never sees the image."
)

source = st.radio("Query source", ["Held-out test image", "Upload an image"],
                  horizontal=True)

query_vec: np.ndarray | None = None
query_image_id: int | None = None
query_rel_path: str | None = None

if source == "Held-out test image":
    options = test_image_options()
    if not options:
        st.error("No test images found. Has the database been loaded?")
        st.stop()
    labels = [f"#{o['image_id']}  ({o['n_qa']} QA pairs)" for o in options]
    idx = st.selectbox("Pick a test image", range(len(options)),
                       format_func=lambda i: labels[i])
    chosen = options[idx]
    query_image_id = chosen["image_id"]
    query_rel_path = chosen["image_path"]

    vecs = load_vectors(model_key)
    if chosen["image_key"] not in vecs:
        st.error(f"No {model_key} vector cached for this image.")
        st.stop()
    q_img = vecs[chosen["image_key"]]
else:
    upload = st.file_uploader("Upload a pathology image",
                              type=["png", "jpg", "jpeg", "tif", "tiff"])
    if not upload:
        st.info("Upload an image, or switch to a held-out test image.")
        st.stop()
    q_img = encode_upload(upload, model_key)
    st.session_state["_upload"] = upload

question = st.text_input(
    "Question about the query image (optional)",
    placeholder="e.g. what does this image show?")

# ---- query-side fusion ---------------------------------------------------
if alpha < 1.0 and question.strip():
    model, processor, device, _ = load_encoder(model_key)
    q_txt = E.encode_texts([question], model, processor, device,
                           progress=False)[0]
    query_vec = R.fuse(q_img, q_txt, alpha)
    st.caption(f"Query vector = {alpha:.2f} x image + {1-alpha:.2f} x question")
else:
    query_vec = R.fuse(q_img, None, 1.0)
    if alpha < 1.0:
        st.caption("alpha < 1 needs a question; using image only.")

# ---------------------------------------------------------------------------
# Retrieve
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
with DB.connect() as conn:
    hits = R.search(conn, query_vec, k=k, table=table, mode=mode,
                    corpus_split="train", exclude_image_id=query_image_id,
                    caption_field=caption_field)
    gold_qa = R.fetch_qa(conn, query_image_id) if query_image_id else []
retrieval_ms = (time.perf_counter() - t0) * 1000

# ---------------------------------------------------------------------------
# Out-of-domain gate
# ---------------------------------------------------------------------------
# Only applied to uploads: a held-out test image is in the corpus's domain by
# construction, so checking it would only ever produce a false alarm.
verdict = R.domain_verdict(hits, ood_threshold)
rejected = (query_image_id is None) and not verdict["in_domain"]

if rejected:
    st.error(
        f"**This does not look like a pathology image.**\n\n"
        f"{verdict['reason'].capitalize()}.\n\n"
        f"Retrieval returned neighbours anyway — a vector search always "
        f"returns the *k* closest rows, however far away they are. Nothing "
        f"in the search itself can say a query does not belong."
    )
    override = st.checkbox(
        "Show the retrieved neighbours and generate anyway",
        help="The check is a guard against obvious mistakes, not a "
             "validated classifier: the in-domain side is measured on 856 "
             "images, the out-of-domain side on one.")
    if not override:
        st.stop()

left, right = st.columns([1, 2], gap="large")

with left:
    st.subheader("Query")
    if query_rel_path:
        show_thumb(st, query_rel_path, f"test image #{query_image_id}")
    elif st.session_state.get("_upload"):
        st.image(st.session_state["_upload"], use_container_width=True,
                 caption="uploaded")
    st.metric("Retrieval latency", f"{retrieval_ms:.1f} ms")

    if gold_qa:
        with st.expander(f"Ground truth ({len(gold_qa)} QA pairs)"):
            for r in gold_qa:
                st.markdown(f"- **{r['question']}** -> `{r['answer']}`")
            st.caption("Shown for comparison only. These never enter the "
                       "prompt -- the query image's own caption is excluded "
                       "from retrieval.")

with right:
    st.subheader(f"{len(hits)} nearest neighbours from the corpus")
    if hits and not rejected and query_image_id is None:
        st.caption(f"Top-1 similarity {verdict['top']:.3f} — above the "
                   f"{verdict['threshold']:.2f} cut-off.")
    if not hits:
        st.warning("Nothing retrieved.")
    for i, h in enumerate(hits, 1):
        c1, c2 = st.columns([1, 4])
        show_thumb(c1, h["image_path"], f"#{h['image_id']}")
        c2.markdown(f"**[{i}]  similarity {h['similarity']:.3f}**")
        c2.caption(h["caption"][:600] + ("..." if len(h["caption"]) > 600 else ""))

st.divider()

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
gen_desc, gen_ans = st.columns(2, gap="large")

with gen_desc:
    st.subheader("Generated description")
    st.caption("Synthesised from the retrieved captions above.")
    if st.button("Generate description", type="primary",
                 use_container_width=True):
        with st.spinner(f"{llm_model} generating..."):
            try:
                res = RAG.describe(hits, model=llm_model, max_n=k)
            except Exception as e:
                st.error(f"Ollama call failed: {type(e).__name__}: {e}\n\n"
                         f"Is Ollama running? `ollama serve`")
                res = None
        if res:
            st.success(res.output)
            st.caption(f"{res.elapsed_s:.1f}s  ·  {res.model}")
            with st.expander("Exact prompt sent to the model"):
                st.code(res.prompt, language="text")

with gen_ans:
    st.subheader("Answer the question")
    if not question.strip():
        st.info("Enter a question above to use this.")
    elif st.button("Answer with RAG", type="primary",
                   use_container_width=True):
        with st.spinner(f"{llm_model} answering..."):
            try:
                with_ctx = RAG.answer(question, hits, model=llm_model, max_n=k)
                no_ctx = RAG.answer_without_context(question, model=llm_model)
            except Exception as e:
                st.error(f"Ollama call failed: {type(e).__name__}: {e}")
                with_ctx = no_ctx = None

        if with_ctx and no_ctx:
            a, b = st.columns(2)
            a.metric("With retrieval", with_ctx.output or "(empty)")
            b.metric("No context (control)", no_ctx.output or "(empty)")
            st.caption(
                "**Neither column sees the image.** The generator is "
                "text-only, so the image is used solely to *find* the "
                "neighbours above -- it is a lookup key, not evidence. The "
                "only difference between these two columns is whether those "
                "retrieved captions are in the prompt: left has them, the "
                "control has the question and nothing else. If both answers "
                "agree, retrieval contributed nothing for this question."
            )
            if gold_qa:
                match = [r["answer"] for r in gold_qa
                         if r["question"].strip().lower()
                         == question.strip().lower()]
                if match:
                    st.info(f"Ground truth: **{match[0]}**")
            with st.expander("Exact prompt sent to the model"):
                st.code(with_ctx.prompt, language="text")

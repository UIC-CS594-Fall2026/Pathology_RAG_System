"""
Retrieval layer.

ONE INDEX, THREE QUERY MODES
----------------------------
The corpus holds IMAGE vectors only. What varies is the query vector:

    q = normalise( alpha * q_img  +  (1 - alpha) * q_txt )

    alpha = 1.0   image only           (the description task: no question
                                        exists, since the query image is
                                        undescribed by definition)
    alpha = 0.0   text only            (control: how much can the question
                                        alone achieve, ignoring the image?)
    0 < a < 1     fused                (the VQA task, where both are given)

This works because PLIP is a CLIP-style dual encoder: image and text are
contrastively aligned in the SAME 512-d space, so their weighted sum is
still a meaningful point in that space. Sweeping alpha therefore produces
all three approaches from a single experiment and a single index.

Note the asymmetry: fusing the QUERY is valid, fusing the CORPUS is not.
Corpus vectors must stay pure image vectors, because at query time an
image is always available and a question may not be.

GUARDS AGAINST SELF-RETRIEVAL
-----------------------------
Two filters matter for honest numbers, and both are plain SQL predicates
evaluated inside the same statement as the ANN search:

    i.id <> query_image_id    an image must never retrieve itself
    NOT i.is_cross_split      exclude images with a twin in another split

Without them the system retrieves the query's own caption and "answers"
perfectly, measuring nothing.
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

Mode = Literal["exact", "hnsw", "ivfflat"]

CAPTION_FIELDS = ("pseudo_caption", "caption_verbatim")


# ---------------------------------------------------------------------------
def fuse(q_img: np.ndarray | None, q_txt: np.ndarray | None,
         alpha: float = 1.0) -> np.ndarray:
    """
    Combine an image and a text query vector, then renormalise.

    Both inputs are expected to be unit-length already. Renormalising
    afterwards keeps the result comparable to the stored vectors, so
    cosine distances stay on the same scale for every alpha.
    """
    if q_img is None and q_txt is None:
        raise ValueError("need at least one of q_img, q_txt")
    if q_txt is None or alpha >= 1.0:
        v = np.asarray(q_img, dtype=np.float32)
    elif q_img is None or alpha <= 0.0:
        v = np.asarray(q_txt, dtype=np.float32)
    else:
        v = alpha * np.asarray(q_img, dtype=np.float32) + \
            (1.0 - alpha) * np.asarray(q_txt, dtype=np.float32)

    norm = float(np.linalg.norm(v))
    return (v / norm).astype(np.float32) if norm else v.astype(np.float32)


# ---------------------------------------------------------------------------
def _apply_mode(cur, mode: Mode, param: int | None) -> None:
    """
    Configure the planner for the requested search regime.

    'exact' disables index scans for THIS transaction only, which forces a
    sequential scan and therefore a true brute-force nearest-neighbour
    result -- the ground truth that approximate recall is measured against.
    """
    if mode == "exact":
        cur.execute("SET LOCAL enable_indexscan = off")
        cur.execute("SET LOCAL enable_bitmapscan = off")
    elif mode == "hnsw":
        cur.execute("SET LOCAL enable_indexscan = on")
        if param is not None:
            cur.execute(f"SET LOCAL hnsw.ef_search = {int(param)}")
    elif mode == "ivfflat":
        cur.execute("SET LOCAL enable_indexscan = on")
        if param is not None:
            cur.execute(f"SET LOCAL ivfflat.probes = {int(param)}")
    else:
        raise ValueError(f"unknown mode {mode!r}")


def search(conn, query_vec: np.ndarray, k: int = 5, *,
           table: str = "emb_plip",
           mode: Mode = "hnsw",
           param: int | None = None,
           corpus_split: str | None = "train",
           exclude_image_id: int | None = None,
           exclude_cross_split: bool = True,
           caption_field: str = "pseudo_caption") -> list[dict[str, Any]]:
    """
    k nearest corpus images for a query vector.

    Returns dicts with image_id, image_key, image_path, caption, distance
    and similarity (1 - cosine distance), nearest first.
    """
    if caption_field not in CAPTION_FIELDS:
        raise ValueError(f"caption_field must be one of {CAPTION_FIELDS}")

    where, params = [], []
    if corpus_split:
        where.append("i.split = %s")
        params.append(corpus_split)
    if exclude_cross_split:
        where.append("NOT i.is_cross_split")
    if exclude_image_id is not None:
        where.append("i.id <> %s")
        params.append(exclude_image_id)
    where.append(f"i.{caption_field} IS NOT NULL AND i.{caption_field} <> ''")

    sql = f"""
        SELECT i.id, i.image_key, i.image_path, i.{caption_field},
               i.split, i.n_qa, e.embedding <=> %s AS distance
        FROM {table} e
        JOIN images i ON i.id = e.image_id
        WHERE {' AND '.join(where)}
        ORDER BY e.embedding <=> %s
        LIMIT %s
    """
    qv = np.asarray(query_vec, dtype=np.float32)

    with conn.cursor() as cur:
        _apply_mode(cur, mode, param)
        cur.execute(sql, [qv, *params, qv, k])
        rows = cur.fetchall()

    return [
        {"image_id": r[0], "image_key": r[1], "image_path": r[2],
         "caption": r[3], "split": r[4], "n_qa": r[5],
         "distance": float(r[6]), "similarity": 1.0 - float(r[6])}
        for r in rows
    ]


# ---------------------------------------------------------------------------
def recall_at_k(approx: list[dict], exact: list[dict], k: int | None = None
                ) -> float:
    """
    Fraction of the exact top-k that an approximate search also returned.

    This is the standard ANN quality measure: it scores the INDEX against
    brute force, and says nothing about whether the neighbours are useful.
    Usefulness is what the retrieval and RAG experiments measure instead.
    """
    if not exact:
        return 0.0
    k = k or len(exact)
    truth = {r["image_id"] for r in exact[:k]}
    got = {r["image_id"] for r in approx[:k]}
    return len(truth & got) / len(truth)


def fetch_qa(conn, image_id: int) -> list[dict]:
    """Ground-truth QA pairs for one image (evaluation, not retrieval)."""
    rows = conn.execute(
        "SELECT question, answer, is_yesno FROM qa_pairs "
        "WHERE image_id = %s ORDER BY id",
        (image_id,),
    ).fetchall()
    return [{"question": q, "answer": a, "is_yesno": y} for q, a, y in rows]


def fetch_image(conn, image_id: int) -> dict | None:
    row = conn.execute(
        "SELECT id, image_key, image_path, split, is_cross_split, n_qa, "
        "       pseudo_caption, caption_verbatim "
        "FROM images WHERE id = %s",
        (image_id,),
    ).fetchone()
    if not row:
        return None
    keys = ("image_id", "image_key", "image_path", "split", "is_cross_split",
            "n_qa", "pseudo_caption", "caption_verbatim")
    return dict(zip(keys, row))


def sample_queries(conn, split: str = "test", n: int = 100,
                   seed: int = 594, require_qa: bool = True) -> list[dict]:
    """
    Reproducible random sample of query images from a held-out split.

    setseed makes the sample deterministic across runs, which matters
    because every ablation must be scored on the SAME queries for the
    comparison to mean anything.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT setseed(%s)", (((seed % 1000) / 1000.0) - 0.5,))
        cur.execute(
            f"""
            SELECT i.id, i.image_key, i.image_path, i.n_qa
            FROM images i
            WHERE i.split = %s AND NOT i.is_cross_split
              {'AND i.n_qa > 0' if require_qa else ''}
            ORDER BY random()
            LIMIT %s
            """,
            (split, n),
        )
        rows = cur.fetchall()
    return [{"image_id": r[0], "image_key": r[1],
             "image_path": r[2], "n_qa": r[3]} for r in rows]


# ---------------------------------------------------------------------------
# Out-of-domain rejection
# ---------------------------------------------------------------------------
#
# Cosine similarity always returns k neighbours. Nothing in a vector search
# says "this query does not belong to the corpus" -- upload a photograph of a
# logo and it will confidently return five pathology slides, and the generator
# will describe them. The only defence is the similarity itself.
#
# THRESHOLD PROVENANCE
# --------------------
# Measured over ALL 856 held-out test images (not a sample), top-1 cosine
# similarity against the 2,599-image train corpus, query image excluded:
#
#     minimum        0.8272      <- the worst real pathology image
#     1st pct        0.8427
#     5th pct        0.8740
#     median         0.9333
#
# A non-pathology control (the UIC logo, a flat red disc with letters) scored
# 0.777. The two populations do not overlap on this data. 0.80 sits between
# them and rejects 0.00% of the 856 real images.
#
# WHAT THIS IS NOT
# ----------------
# One out-of-domain sample is not a validated detector. The in-domain side is
# measured properly (n=856); the out-of-domain side is a single point, so the
# false-ACCEPT rate is unknown -- a photograph of tissue that is not pathology
# could well score above 0.80. Treat this as a guard against obvious mistakes,
# not as a classifier. It is deliberately a warning with an override rather
# than a hard block.
OOD_THRESHOLD = 0.80
OOD_INDOMAIN_MIN = 0.8272      # worst real pathology image, n=856


def domain_verdict(hits: list[dict], threshold: float = OOD_THRESHOLD) -> dict:
    """
    Judge whether a query looks like it belongs to the corpus at all.

    Uses top-1 similarity rather than the mean of k: a query can have one
    genuine match and four unrelated neighbours (see README 7.3, image
    4175), and averaging would reject it.
    """
    if not hits:
        return {"in_domain": False, "top": 0.0, "threshold": threshold,
                "margin": 0.0, "reason": "nothing retrieved"}

    top = max(h["similarity"] for h in hits)
    ok = top >= threshold
    return {
        "in_domain": ok,
        "top": top,
        "threshold": threshold,
        "margin": top - threshold,
        "reason": (
            f"top-1 similarity {top:.3f} is at or above the {threshold:.2f} "
            f"cut-off"
            if ok else
            f"top-1 similarity {top:.3f} is below the {threshold:.2f} "
            f"cut-off; no pathology image in the held-out set scored under "
            f"{OOD_INDOMAIN_MIN:.3f}"
        ),
    }

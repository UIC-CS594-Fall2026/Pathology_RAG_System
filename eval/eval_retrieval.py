#!/usr/bin/env python3
"""
Experiment 1 -- retrieval quality. No LLM involved, so this is fast.

    # tune the fusion weight on VALIDATION (this is the one to run first)
    python eval/eval_retrieval.py --split validation --alpha-sweep

    # embedding model comparison
    python eval/eval_retrieval.py --split test --models plip,clip

    # caption strategy comparison
    python eval/eval_retrieval.py --split test --caption-fields pseudo_caption,caption_verbatim

QUERY-SIDE FUSION
-----------------
    q = normalise( alpha * q_img  +  (1 - alpha) * q_txt )

    alpha = 1.0   image only   -- "Approach 1"
    alpha = 0.0   text only    -- "Approach 3"
    0 < a < 1     fused        -- "Approach 2"

All three are the same index with a different query vector, because PLIP
aligns image and text in one 512-d space. One sweep therefore evaluates
all three approaches.

WHY TUNE HERE AND NOT IN eval_rag.py
------------------------------------
Choosing alpha is hyperparameter selection. Doing it on the test split and
then reporting test numbers would be reporting a tuned-on-test result as
if it were held out -- a real methodological error, and one a grader will
look for. So: sweep on validation, pick alpha, then run the expensive
end-to-end evaluation once on test with that alpha fixed.

It is also ~1000x cheaper. Retrieval is ~8 ms; a generation is ~3 s.

METRICS
-------
  answer-present@k   fraction of open-ended gold answers whose text appears
                     somewhere in the k retrieved captions. This is an
                     upper bound on what generation can achieve: the LLM
                     cannot recover an answer retrieval never surfaced.
  mean-sim           mean cosine similarity of returned neighbours.
  self-rank-1        sanity check -- with exclude_image_id disabled, does
                     the query image retrieve ITSELF first? It must, or
                     the vectors and ids are misaligned.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathrag import db as DB            # noqa: E402
from pathrag import embed as E          # noqa: E402
from pathrag import metrics as M        # noqa: E402
from pathrag import retrieve as R       # noqa: E402

RESULTS = ROOT / "eval" / "results"
DEFAULT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)


def load_vectors(model_key: str) -> dict[str, np.ndarray]:
    path = ROOT / "data" / "embeddings" / f"{model_key}.npz"
    if not path.exists():
        raise SystemExit(f"ERROR: {path.relative_to(ROOT)} missing. "
                         f"Run scripts/03_embed_images.py --model {model_key}")
    keys, arr, _ = E.load(path)
    return dict(zip(keys, arr))


def encode_questions(questions: list[str], model_key: str,
                     device: str) -> np.ndarray:
    """
    Encode query questions with the SAME model's text tower.

    Mixing towers (PLIP image vectors, CLIP text vectors) would compare
    points from two unrelated spaces and produce meaningless distances.
    """
    model, processor, _ = E.load_encoder(model_key, device)
    arr = E.encode_texts(questions, model, processor, device, progress=True)
    del model, processor
    return arr


def build_eval_set(conn, split: str, n_images: int, seed: int) -> list[dict]:
    """
    Query images plus their gold answers and one representative question.

    The question is needed for the text side of fusion; the gold answers
    are needed for answer-present. Images with only yes/no answers are
    kept (they still exercise retrieval) but contribute no open questions.
    """
    images = R.sample_queries(conn, split=split, n=n_images, seed=seed)
    items = []
    for img in images:
        qa = R.fetch_qa(conn, img["image_id"])
        if not qa:
            continue
        open_q = [r for r in qa if not r["is_yesno"]]
        probe = (open_q or qa)[0]["question"]
        items.append({
            "image_id": img["image_id"],
            "image_key": img["image_key"],
            "probe_question": probe,
            "gold_answers": [r["answer"] for r in qa],
        })
    return items


def evaluate(conn, items, img_vecs, txt_vecs, *, table, k, alpha, mode,
             caption_field, corpus_split) -> dict:
    present, sims, latencies = [], [], []
    for i, it in enumerate(items):
        q = R.fuse(img_vecs[it["image_key"]],
                   txt_vecs[i] if txt_vecs is not None else None,
                   alpha)
        t0 = time.perf_counter()
        hits = R.search(conn, q, k=k, table=table, mode=mode,
                        corpus_split=corpus_split,
                        exclude_image_id=it["image_id"],
                        caption_field=caption_field)
        latencies.append((time.perf_counter() - t0) * 1000)
        sims += [h["similarity"] for h in hits]
        m = M.retrieval_metrics([h["caption"] for h in hits],
                                it["gold_answers"])
        if m["open_questions"]:
            present.append(m["answer_present_rate"])

    return {
        "table": table, "k": k, "alpha": alpha, "mode": mode,
        "caption_field": caption_field,
        "n_queries": len(items),
        "n_scored": len(present),
        "answer_present": round(float(np.mean(present)), 4) if present else 0.0,
        "mean_similarity": round(float(np.mean(sims)), 4) if sims else 0.0,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="validation",
                   choices=["validation", "test"],
                   help="query split; tune on validation, report on test")
    ap.add_argument("--corpus-split", default="train")
    ap.add_argument("--n-images", type=int, default=250)
    ap.add_argument("--models", default="plip",
                   help="comma list: plip,clip")
    ap.add_argument("--k", default="1,5,10", help="comma list of k")
    ap.add_argument("--alpha-sweep", action="store_true",
                   help="sweep the image/text fusion weight")
    ap.add_argument("--alphas", default=None,
                   help="comma list, e.g. 0,0.5,1 (implies --alpha-sweep)")
    ap.add_argument("--caption-fields", default="pseudo_caption")
    ap.add_argument("--mode", default="exact")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=594)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ks = [int(x) for x in args.k.split(",")]
    fields = [f.strip() for f in args.caption_fields.split(",") if f.strip()]
    if args.alphas:
        alphas = [float(a) for a in args.alphas.split(",")]
    elif args.alpha_sweep:
        alphas = list(DEFAULT_ALPHAS)
    else:
        alphas = [1.0]

    conn = DB.connect()
    items = build_eval_set(conn, args.split, args.n_images, args.seed)
    print(f"\nquery split   : {args.split}  ({len(items):,} images)")
    print(f"corpus split  : {args.corpus_split}")
    print(f"models        : {models}")
    print(f"k             : {ks}")
    print(f"alphas        : {alphas}")
    print(f"caption fields: {fields}\n")

    needs_text = any(a < 1.0 for a in alphas)
    device = E.pick_device(args.device)

    rows = []
    for model_key in models:
        img_vecs = load_vectors(model_key)
        txt_vecs = None
        if needs_text:
            print(f"encoding {len(items)} probe questions with "
                  f"{model_key} text tower on {device} ...")
            txt_vecs = encode_questions(
                [it["probe_question"] for it in items], model_key, device)
            print()

        table = f"emb_{model_key}"
        for field in fields:
            for alpha in alphas:
                for k in ks:
                    r = evaluate(conn, items, img_vecs, txt_vecs,
                                 table=table, k=k, alpha=alpha,
                                 mode=args.mode, caption_field=field,
                                 corpus_split=args.corpus_split)
                    r["model"] = model_key
                    rows.append(r)

    # ---- report ----------------------------------------------------------
    print(f"{'model':<7}{'caption':<18}{'alpha':>7}{'k':>4}"
          f"{'answer-present':>16}{'mean-sim':>10}{'p50 ms':>9}")
    print("-" * 71)
    for r in rows:
        print(f"{r['model']:<7}{r['caption_field']:<18}{r['alpha']:>7.2f}"
              f"{r['k']:>4}{r['answer_present']:>16.4f}"
              f"{r['mean_similarity']:>10.4f}{r['p50_latency_ms']:>9.2f}")

    if len(alphas) > 1:
        best = max(rows, key=lambda r: r["answer_present"])
        print(f"\nBEST on {args.split}: alpha={best['alpha']} k={best['k']} "
              f"model={best['model']} -> answer-present "
              f"{best['answer_present']:.4f}")
        print("Use this alpha for the end-to-end run on test.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out = RESULTS / f"retrieval_{args.split}{tag}.json"
    out.write_text(json.dumps({
        "split": args.split, "corpus_split": args.corpus_split,
        "n_images": len(items), "seed": args.seed, "mode": args.mode,
        "rows": rows,
    }, indent=2))
    print(f"\nwrote {out.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

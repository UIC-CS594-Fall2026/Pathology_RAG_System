#!/usr/bin/env python3
"""
Experiment 3 -- end-to-end RAG evaluation on held-out PathVQA questions.

    python eval/eval_rag.py --n-images 150 --per-image 2
    python eval/eval_rag.py --conditions no_context,rag_k5 --n-images 50
    python eval/eval_rag.py --model llama3:latest --n-images 40   # 8B subset

CONDITIONS
----------
  no_context   question only, no retrieval, no image.  THE CONTROL.
  rag_k1..k10  question + captions of the k nearest train images.

Why the control is the single most important column: PathVQA is ~50%
yes/no and its questions carry strong priors, so a model that sees
nothing at all still scores well above chance. Any claim that this system
works has to be a claim that it beats no_context.

Everything is scored on the SAME sampled questions in every condition, so
the comparison is paired rather than across different samples.

Results land in eval/results/rag_<model>.{jsonl,json}: per-question rows
for auditing, plus the aggregate table.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathrag import db as DB            # noqa: E402
from pathrag import embed as E          # noqa: E402
from pathrag import metrics as M        # noqa: E402
from pathrag import rag as RAG          # noqa: E402
from pathrag import retrieve as R       # noqa: E402

RESULTS = ROOT / "eval" / "results"


def parse_conditions(spec: str) -> list[tuple[str, int]]:
    """'no_context,rag_k1,rag_k5' -> [('no_context',0), ('rag',1), ('rag',5)]"""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if item == "no_context":
            out.append(("no_context", 0))
        elif item.startswith("rag_k"):
            out.append(("rag", int(item[5:])))
        else:
            raise SystemExit(f"unknown condition {item!r}")
    return out


def build_question_set(conn, n_images: int, per_image: int, seed: int,
                       stratify: bool = True) -> list[dict]:
    """
    Sample held-out query images, then sample questions from each.

    Sampling questions per image rather than globally keeps the number of
    retrievals down (retrieval is per image, generation is per question)
    while still covering a spread of images.

    STRATIFIED BY ANSWER TYPE
    -------------------------
    Results are reported separately for the yes/no and open-ended subsets,
    so the SIZE of each subset determines the precision of each number.
    Uniform sampling leaves those sizes to chance: at 300 questions the
    yes/no count lands at 150 +/- 17 (binomial, 95%), and it differs from
    run to run -- which quietly weakens every paired comparison (k
    ablation, 3B vs 8B, caption strategy), because the conditions would no
    longer be scored on identically-composed subsets.

    Stratifying draws each image's questions alternately from its yes/no
    and open-ended pools, then trims to an exact 50/50 balance overall.
    Same cost, lower variance, reproducible subset sizes.
    """
    rng = random.Random(seed)
    images = R.sample_queries(conn, split="test", n=n_images, seed=seed)

    yesno: list[dict] = []
    openq: list[dict] = []

    for img in images:
        qa = R.fetch_qa(conn, img["image_id"])
        if not qa:
            continue

        pools = {True: [r for r in qa if r["is_yesno"]],
                 False: [r for r in qa if not r["is_yesno"]]}
        for pool in pools.values():
            rng.shuffle(pool)

        if stratify:
            # Alternate between the two pools so a single image cannot
            # contribute only yes/no questions when it has both kinds.
            picked, want = [], per_image
            toggle = True
            while want > 0 and (pools[True] or pools[False]):
                pool = pools[toggle] or pools[not toggle]
                if not pool:
                    break
                picked.append(pool.pop())
                want -= 1
                toggle = not toggle
        else:
            merged = pools[True] + pools[False]
            rng.shuffle(merged)
            picked = merged[:per_image]

        for rec in picked:
            item = {
                "image_id": img["image_id"],
                "image_key": img["image_key"],
                "question": rec["question"],
                "gold": rec["answer"],
                "is_yesno": rec["is_yesno"],
            }
            (yesno if rec["is_yesno"] else openq).append(item)

    if not stratify:
        return yesno + openq

    # Trim to an exact 50/50 balance. Dropping the surplus is preferable to
    # keeping it: an unequal split is what we set out to avoid.
    n = min(len(yesno), len(openq))
    balanced = yesno[:n] + openq[:n]
    rng.shuffle(balanced)
    return balanced


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-images", type=int, default=150)
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--conditions", default="no_context,rag_k1,rag_k3,rag_k5,rag_k10")
    ap.add_argument("--model", default=RAG.DEFAULT_MODEL)
    ap.add_argument("--table", default="emb_plip")
    ap.add_argument("--caption-field", default="pseudo_caption",
                    choices=list(R.CAPTION_FIELDS))
    ap.add_argument("--mode", default="exact",
                    help="exact | hnsw | ivfflat (exact is ground truth)")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="image/text query fusion weight: 1.0 = image only, "
                         "0.0 = question only. Tune this on the validation "
                         "split with eval/eval_retrieval.py --alpha-sweep, "
                         "never here on test.")
    ap.add_argument("--device", default="auto",
                    help="device for the text tower (only used when alpha<1)")
    ap.add_argument("--seed", type=int, default=594)
    ap.add_argument("--no-stratify", action="store_true",
                    help="disable yes/no vs open-ended balancing of the "
                         "sampled questions (not recommended)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()

    conditions = parse_conditions(args.conditions)
    conn = DB.connect()
    model_key = args.table.replace("emb_", "")
    keys, arr, _ = E.load(ROOT / "data" / "embeddings" / f"{model_key}.npz")
    key2vec = dict(zip(keys, arr))

    items = build_question_set(conn, args.n_images, args.per_image, args.seed,
                               stratify=not args.no_stratify)
    n_yn = sum(1 for i in items if i["is_yesno"])
    total = len(items) * len(conditions)
    print(f"\nmodel      : {args.model}")
    print(f"table      : {args.table}   caption: {args.caption_field}")
    print(f"alpha      : {args.alpha}  "
          f"({'image only' if args.alpha >= 1.0 else 'question only' if args.alpha <= 0.0 else 'fused image+question'})")
    print(f"questions  : {len(items):,}  ({args.n_images} images x "
          f"<={args.per_image})")
    print(f"             {n_yn:,} yes/no  +  {len(items) - n_yn:,} open-ended"
          f"{'   [stratified]' if not args.no_stratify else '   [UNSTRATIFIED]'}")
    print(f"conditions : {[c for c, _ in conditions]}")
    print(f"generations: {total:,}\n")

    # ---- text side of the fusion ----------------------------------------
    # Only needed when alpha < 1. Encoded in ONE batch up front rather than
    # per question, and the encoder is released immediately afterwards so
    # it is not holding ~600 MB while Ollama runs -- both share the same
    # 8 GB of unified memory.
    qtxt: dict[str, np.ndarray] = {}
    if args.alpha < 1.0:
        uniq = sorted({it["question"] for it in items})
        device = E.pick_device(args.device)
        print(f"encoding {len(uniq):,} unique questions with the "
              f"{model_key} text tower on {device} ...")
        enc, proc, _ = E.load_encoder(model_key, device)
        vecs = E.encode_texts(uniq, enc, proc, device, progress=True)
        qtxt = dict(zip(uniq, vecs))
        del enc, proc
        print("  text tower released\n")

    # Retrieve once per distinct query and reuse across conditions.
    # With alpha < 1 the query vector depends on the QUESTION as well as
    # the image, so the question must be part of the cache key.
    neighbour_cache: dict[tuple[int, str, int], list[dict]] = {}

    def neighbours(image_id: int, image_key: str, question: str,
                   k: int) -> list[dict]:
        ck = (image_id, question if args.alpha < 1.0 else "", k)
        if ck not in neighbour_cache:
            qvec = R.fuse(key2vec[image_key], qtxt.get(question), args.alpha)
            neighbour_cache[ck] = R.search(
                conn, qvec, k=k, table=args.table,
                mode=args.mode, corpus_split="train",
                exclude_image_id=image_id,
                caption_field=args.caption_field)
        return neighbour_cache[ck]

    scores = {f"{c}_k{k}" if c == "rag" else c: M.Scores(
        condition=f"{c}_k{k}" if c == "rag" else c) for c, k in conditions}

    tag = f"_{args.tag}" if args.tag else ""
    safe_model = args.model.replace(":", "-").replace("/", "-")
    rows_path = RESULTS / f"rag_{safe_model}{tag}.jsonl"
    RESULTS.mkdir(parents=True, exist_ok=True)

    done = 0
    t_start = time.perf_counter()
    with rows_path.open("w") as fh:
        for item in items:
            for cond, k in conditions:
                name = f"{cond}_k{k}" if cond == "rag" else cond
                try:
                    if cond == "no_context":
                        res = RAG.answer_without_context(
                            item["question"], model=args.model)
                    else:
                        nb = neighbours(item["image_id"], item["image_key"],
                                        item["question"], k)
                        res = RAG.answer(item["question"], nb,
                                         model=args.model, max_n=k)
                except Exception as e:
                    print(f"\n  generation failed ({type(e).__name__}: {e})")
                    continue

                scores[name].add(res.output, item["gold"], res.elapsed_s)
                fh.write(json.dumps({
                    "condition": name,
                    "image_id": item["image_id"],
                    "question": item["question"],
                    "gold": item["gold"],
                    "pred": res.output,
                    "is_yesno": item["is_yesno"],
                    "exact_match": M.exact_match(res.output, item["gold"]),
                    "token_f1": round(M.token_f1(res.output, item["gold"]), 4),
                    "elapsed_s": round(res.elapsed_s, 3),
                    "n_neighbours": len(res.neighbours),
                    "alpha": args.alpha,
                }) + "\n")
                fh.flush()

                done += 1
                if done % 25 == 0:
                    rate = done / (time.perf_counter() - t_start)
                    eta = (total - done) / rate / 60
                    print(f"  {done:>5}/{total}  {rate:.2f} gen/s  "
                          f"ETA {eta:.1f} min", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f"\ncompleted {done:,} generations in {elapsed/60:.1f} min\n")
    print(M.Scores.header())
    ordered = sorted(scores.values(),
                     key=lambda s: (s.condition != "no_context", s.condition))
    for s in ordered:
        if s.n:
            print(s.row())

    summary = {
        "model": args.model, "table": args.table,
        "caption_field": args.caption_field, "mode": args.mode,
        "alpha": args.alpha,
        "n_images": args.n_images, "per_image": args.per_image,
        "n_questions": len(items), "seed": args.seed,
        "n_yesno": n_yn, "n_open": len(items) - n_yn,
        "stratified": not args.no_stratify,
        "elapsed_minutes": round(elapsed / 60, 2),
        "conditions": [s.as_dict() for s in ordered if s.n],
    }
    out = RESULTS / f"rag_{safe_model}{tag}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nrows    : {rows_path.relative_to(ROOT)}")
    print(f"summary : {out.relative_to(ROOT)}\n")

    base = scores.get("no_context")
    if base and base.n:
        print("READ THIS FIRST: any rag_* row that does not beat no_context "
              "means retrieval added nothing for that setting.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

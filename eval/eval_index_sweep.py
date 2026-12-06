#!/usr/bin/env python3
"""
Experiment 4 -- ANN index behaviour: recall and latency vs brute force.

    python eval/eval_index_sweep.py
    python eval/eval_index_sweep.py --n-queries 200 --k 10
    python eval/eval_index_sweep.py --table emb_clip

No LLM involved, so this runs in seconds.

WHAT IS BEING MEASURED
----------------------
An approximate index trades recall for speed. To show that trade you need
both halves measured against the same queries:

  recall@k    fraction of the TRUE top-k that the index actually returned.
              Ground truth is the exact sequential scan, obtained by
              disabling index scans for the transaction -- not by a second
              index with different parameters.
  latency     p50 and p95 per query, measured client-side, so it includes
              the round trip. At small corpus sizes the round trip
              dominates and that is itself the finding.

Requires the indexes to exist:

    python scripts/05_build_indexes.py --index hnsw
    python scripts/05_build_indexes.py --index ivfflat

Build time and on-disk size are NOT measured here -- they are recorded by
05_build_indexes.py into eval/results/index_builds.jsonl, because they are
a property of construction rather than of querying.

Results land in eval/results/index_sweep.json.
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
from pathrag import retrieve as R       # noqa: E402

RESULTS = ROOT / "eval" / "results"

# ef_search below k is pointless (pgvector clamps it), and beyond a few
# hundred the index is visiting most of the graph anyway.
HNSW_EF = (10, 40, 100, 200)
IVF_PROBES = (1, 5, 10, 50)


def timed_search(conn, qvec, *, k, table, mode, param, caption_field,
                 exclude_image_id):
    t0 = time.perf_counter()
    hits = R.search(conn, qvec, k=k, table=table, mode=mode, param=param,
                    corpus_split="train", exclude_image_id=exclude_image_id,
                    caption_field=caption_field)
    return hits, (time.perf_counter() - t0) * 1000.0


def run_mode(conn, items, key2vec, *, mode, param, k, table, caption_field,
             truth: dict[int, list[dict]] | None) -> dict:
    """One (mode, param) configuration over every query image."""
    recalls, lat = [], []
    captured: dict[int, list[dict]] = {}

    for it in items:
        hits, ms = timed_search(
            conn, key2vec[it["image_key"]], k=k, table=table, mode=mode,
            param=param, caption_field=caption_field,
            exclude_image_id=it["image_id"])
        lat.append(ms)
        if truth is None:
            captured[it["image_id"]] = hits          # we ARE the ground truth
        else:
            recalls.append(R.recall_at_k(hits, truth[it["image_id"]], k))

    row = {
        "mode": mode,
        "param": param,
        "k": k,
        "n_queries": len(items),
        # Exact search is the reference, so its recall is 1.0 by definition
        # rather than by measurement. Labelled as such in the output.
        "recall_at_k": 1.0 if truth is None else round(float(np.mean(recalls)), 4),
        "is_ground_truth": truth is None,
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "mean_ms": round(float(np.mean(lat)), 2),
    }
    return row, captured


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-queries", type=int, default=120)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--table", default="emb_plip")
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--caption-field", default="pseudo_caption",
                    choices=list(R.CAPTION_FIELDS))
    ap.add_argument("--modes", default="exact,hnsw,ivfflat",
                    help="comma list of modes to measure")
    ap.add_argument("--seed", type=int, default=594)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if "exact" not in modes:
        raise SystemExit("ERROR: 'exact' is the ground truth and is required.")

    conn = DB.connect()
    model_key = args.table.replace("emb_", "")
    keys, arr, _ = E.load(ROOT / "data" / "embeddings" / f"{model_key}.npz")
    key2vec = dict(zip(keys, arr))

    items = R.sample_queries(conn, split=args.split, n=args.n_queries,
                             seed=args.seed)
    items = [it for it in items if it["image_key"] in key2vec]

    with conn.cursor() as cur:
        n_rows = cur.execute(
            f"SELECT count(*) FROM {args.table}").fetchone()[0]
        idx = cur.execute(
            "SELECT indexname FROM pg_indexes WHERE tablename = %s",
            (args.table,)).fetchall()
    present = {r[0] for r in idx}

    print(f"\ntable        : {args.table}  ({n_rows:,} vectors)")
    print(f"queries      : {len(items):,} from {args.split}")
    print(f"k            : {args.k}")
    found = sorted(present) or "(none -- ANN modes fall back to seq scan)"
    print(f"indexes found: {found}\n")

    # ---- ground truth first ---------------------------------------------
    print("measuring exact (sequential scan) as ground truth ...")
    base_row, truth = run_mode(
        conn, items, key2vec, mode="exact", param=None, k=args.k,
        table=args.table, caption_field=args.caption_field, truth=None)
    rows = [base_row]

    for mode in modes:
        if mode == "exact":
            continue
        params = HNSW_EF if mode == "hnsw" else IVF_PROBES
        for p in params:
            print(f"measuring {mode} (param={p}) ...")
            row, _ = run_mode(
                conn, items, key2vec, mode=mode, param=p, k=args.k,
                table=args.table, caption_field=args.caption_field,
                truth=truth)
            rows.append(row)

    # ---- report ----------------------------------------------------------
    print(f"\n{'mode':<10}{'param':>7}{'recall@k':>11}{'p50 ms':>9}"
          f"{'p95 ms':>9}")
    print("-" * 46)
    for r in rows:
        param = "--" if r["param"] is None else str(r["param"])
        note = " *" if r["is_ground_truth"] else ""
        print(f"{r['mode']:<10}{param:>7}{r['recall_at_k']:>11.4f}"
              f"{r['p50_ms']:>9.2f}{r['p95_ms']:>9.2f}{note}")
    print("\n* ground truth by definition, not a measurement.")

    if all(r["recall_at_k"] >= 0.9999 for r in rows):
        print("\nAll configurations achieved perfect recall. At this corpus "
              "size the\nindex is not being asked a hard question -- see "
              "README section 7.4.")

    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    out = RESULTS / f"index_sweep{tag}.json"
    out.write_text(json.dumps({
        "table": args.table,
        "n_vectors": n_rows,
        "split": args.split,
        "n_queries": len(items),
        "k": args.k,
        "seed": args.seed,
        "indexes_present": sorted(present),
        "rows": rows,
    }, indent=2))
    print(f"\nwrote {out.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

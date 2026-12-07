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
  latency     measured at TWO levels, because they say different things:

              client-side  wall clock around the call, including driver
                           overhead and the Unix-socket round trip.
                           This is what the application feels.
              server-side  Postgres's own reported Execution Time, i.e.
                           the search alone.

              Reporting only the client-side figure hides the index
              entirely at this corpus size: the round trip is ~8 ms and
              swamps a search that takes well under 1 ms. The two numbers
              together are the actual result -- see README section 7.4.

NOTE ON MEASURING SERVER-SIDE TIME
----------------------------------
Server-side timing uses EXPLAIN (ANALYZE, TIMING OFF). Plain EXPLAIN
ANALYZE instruments every node and inflated the sequential scan here from
~9 ms to ~226 ms, a 25x artefact, because a seq scan touches 4,288 rows
while the HNSW path touches ~10. TIMING OFF reports total execution time
without per-node instrumentation, so the two plans are comparable.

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
import re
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


EXEC_TIME = re.compile(r"Execution Time: ([\d.]+) ms")


def timed_search(conn, qvec, *, k, table, mode, param, caption_field,
                 exclude_image_id):
    t0 = time.perf_counter()
    hits = R.search(conn, qvec, k=k, table=table, mode=mode, param=param,
                    corpus_split="train", exclude_image_id=exclude_image_id,
                    caption_field=caption_field)
    return hits, (time.perf_counter() - t0) * 1000.0


def server_time(conn, qvec, *, k, table, mode, param) -> tuple[float, bool]:
    """
    Postgres's own execution time for the same search, plus whether the
    plan actually used an ANN index.

    The plan check matters: if the index is missing or the planner
    declines it, an 'hnsw' row would silently be a sequential scan and
    would look like proof that the index does nothing.
    """
    with conn.cursor() as cur:
        cur.execute("BEGIN")
        try:
            _apply = {"exact": [("SET LOCAL enable_indexscan", "off"),
                                ("SET LOCAL enable_bitmapscan", "off")],
                      "hnsw": [("SET LOCAL enable_indexscan", "on"),
                               ("SET LOCAL hnsw.ef_search", str(param or 40))],
                      "ivfflat": [("SET LOCAL enable_indexscan", "on"),
                                  ("SET LOCAL ivfflat.probes",
                                   str(param or 10))]}[mode]
            for stmt, val in _apply:
                cur.execute(f"{stmt} = {val}")
            cur.execute(
                f"EXPLAIN (ANALYZE, TIMING OFF, BUFFERS OFF) "
                f"SELECT image_id FROM {table} "
                f"ORDER BY embedding <=> %s::vector LIMIT {int(k)}",
                (qvec.tolist(),))
            plan = "\n".join(r[0] for r in cur.fetchall())
        finally:
            cur.execute("COMMIT")
    m = EXEC_TIME.search(plan)
    used_ann = ("hnsw" in plan.lower()) or ("ivfflat" in plan.lower())
    return (float(m.group(1)) if m else float("nan")), used_ann


def run_mode(conn, items, key2vec, *, mode, param, k, table, caption_field,
             truth: dict[int, list[dict]] | None) -> dict:
    """One (mode, param) configuration over every query image."""
    recalls, lat, srv = [], [], []
    captured: dict[int, list[dict]] = {}
    ann_used = 0

    for it in items:
        qv = key2vec[it["image_key"]]
        hits, ms = timed_search(
            conn, qv, k=k, table=table, mode=mode,
            param=param, caption_field=caption_field,
            exclude_image_id=it["image_id"])
        lat.append(ms)

        s_ms, used = server_time(conn, qv, k=k, table=table, mode=mode,
                                 param=param)
        srv.append(s_ms)
        ann_used += int(used)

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
        "client_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "client_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "server_p50_ms": round(float(np.percentile(srv, 50)), 3),
        "server_p95_ms": round(float(np.percentile(srv, 95)), 3),
        # Guards against an 'hnsw' row that silently ran a seq scan.
        "ann_index_used": f"{ann_used}/{len(items)}",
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
    print(f"\n{'mode':<9}{'param':>6}{'recall@k':>10}"
          f"{'server p50':>12}{'client p50':>12}{'index used':>12}")
    print("-" * 61)
    for r in rows:
        param = "--" if r["param"] is None else str(r["param"])
        note = " *" if r["is_ground_truth"] else ""
        print(f"{r['mode']:<9}{param:>6}{r['recall_at_k']:>10.4f}"
              f"{r['server_p50_ms']:>11.3f}m{r['client_p50_ms']:>11.2f}m"
              f"{r['ann_index_used']:>12}{note}")
    print("\n* recall is 1.0000 by definition for exact, not by measurement.")

    ex = next(r for r in rows if r["mode"] == "exact")
    ann = [r for r in rows if r["mode"] != "exact"]
    if ann:
        best = min(ann, key=lambda r: r["server_p50_ms"])
        if best["server_p50_ms"] > 0:
            print(f"\nServer-side speedup of the search itself: "
                  f"{ex['server_p50_ms'] / best['server_p50_ms']:.1f}x "
                  f"({ex['server_p50_ms']:.2f} ms -> "
                  f"{best['server_p50_ms']:.2f} ms).")
            print(f"Client-side the same change is "
                  f"{ex['client_p50_ms'] / best['client_p50_ms']:.2f}x -- the "
                  f"round trip dominates at this corpus size.")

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

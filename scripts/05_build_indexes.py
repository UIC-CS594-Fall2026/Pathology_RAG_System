#!/usr/bin/env python3
"""
Step 8b -- build (or drop) ANN indexes, recording build time and size.

    python scripts/05_build_indexes.py --index hnsw
    python scripts/05_build_indexes.py --index ivfflat --lists 100
    python scripts/05_build_indexes.py --drop            # exact-search baseline
    python scripts/05_build_indexes.py --status

Indexes are built HERE rather than in sql/schema.sql so that build time,
on-disk size and parameter choices are measurable -- all three are
reported in the evaluation. Dropping every index turns the same queries
into exact sequential scans, which is the recall ground truth that the
approximate results are scored against.

PGVECTOR INDEX TYPES
--------------------
  hnsw     Hierarchical navigable small world graph. Slower to build,
           larger on disk, best recall/latency trade-off. Query-time knob:
           hnsw.ef_search (higher = more accurate, slower).
  ivfflat  Inverted file over k-means centroids. Fast to build, compact.
           Query-time knob: ivfflat.probes (how many lists to scan).
           Requires data to be present BEFORE building, since the
           centroids are learned from the rows that exist at build time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathrag import db as DB  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def index_name(table: str, kind: str) -> str:
    return f"idx_{table}_{kind}"


def list_indexes(conn, table: str) -> list[tuple[str, str, int]]:
    rows = conn.execute(
        """
        SELECT indexname,
               indexdef,
               pg_relation_size(indexname::regclass) AS bytes
        FROM pg_indexes
        WHERE schemaname = 'public' AND tablename = %s
        ORDER BY indexname
        """,
        (table,),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def drop_ann_indexes(conn, table: str) -> list[str]:
    """Remove ANN indexes only -- never the primary key."""
    dropped = []
    for name, definition, _ in list_indexes(conn, table):
        if "hnsw" in definition.lower() or "ivfflat" in definition.lower():
            conn.execute(f"DROP INDEX IF EXISTS {name}")
            dropped.append(name)
    conn.commit()
    return dropped


def build(conn, table: str, kind: str, params: dict) -> dict:
    name = index_name(table, kind)
    conn.execute(f"DROP INDEX IF EXISTS {name}")
    conn.commit()

    if kind == "hnsw":
        with_clause = f"m = {params['m']}, ef_construction = {params['ef_construction']}"
    elif kind == "ivfflat":
        with_clause = f"lists = {params['lists']}"
    else:
        raise ValueError(kind)

    sql = (f"CREATE INDEX {name} ON {table} "
           f"USING {kind} (embedding vector_cosine_ops) WITH ({with_clause})")
    print(f"  {sql}")

    t0 = time.perf_counter()
    conn.execute(sql)
    conn.commit()
    elapsed = time.perf_counter() - t0

    size = conn.execute(
        "SELECT pg_relation_size(%s::regclass)", (name,)).fetchone()[0]
    rows = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    return {"index": name, "table": table, "kind": kind, "params": params,
            "build_seconds": round(elapsed, 3), "size_bytes": size,
            "size_mb": round(size / 2**20, 2), "rows": rows}


def show_status(conn, table: str) -> None:
    rows = conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    print(f"\n{table}: {rows:,} vectors")
    idx = list_indexes(conn, table)
    if not idx:
        print("  (no indexes at all)")
        return
    for name, definition, size in idx:
        kind = ("hnsw" if "hnsw" in definition.lower()
                else "ivfflat" if "ivfflat" in definition.lower()
                else "btree/pk")
        print(f"  {name:<28} {kind:<9} {size / 2**20:>8.2f} MB")
    if not any("hnsw" in d.lower() or "ivfflat" in d.lower() for _, d, _ in idx):
        print("  -> no ANN index: queries run EXACT sequential scans")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="emb_plip",
                    choices=sorted(DB.EMBEDDING_TABLES))
    ap.add_argument("--index", choices=["hnsw", "ivfflat"], default=None)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=64)
    ap.add_argument("--lists", type=int, default=100)
    ap.add_argument("--drop", action="store_true",
                    help="drop ANN indexes (exact-search baseline)")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    conn = DB.connect()
    with conn:
        if args.status:
            for t in DB.EMBEDDING_TABLES:
                show_status(conn, t)
            print()
            return 0

        if args.drop:
            dropped = drop_ann_indexes(conn, args.table)
            print(f"\ndropped: {dropped or '(none)'}")
            show_status(conn, args.table)
            print("\nQueries on this table now run exact sequential scans.\n")
            return 0

        if not args.index:
            ap.error("give --index hnsw|ivfflat, or --drop, or --status")

        rows = conn.execute(f"SELECT count(*) FROM {args.table}").fetchone()[0]
        if rows == 0:
            print(f"\nERROR: {args.table} is empty. Run scripts/04_load_db.py "
                  f"first.\nIVFFlat in particular learns its centroids from "
                  f"existing rows, so it must be built AFTER loading.\n")
            return 2

        params = ({"m": args.m, "ef_construction": args.ef_construction}
                  if args.index == "hnsw" else {"lists": args.lists})

        print(f"\nbuilding {args.index} on {args.table} ({rows:,} vectors)")
        info = build(conn, args.table, args.index, params)
        print(f"\n  build time : {info['build_seconds']:.2f}s")
        print(f"  index size : {info['size_mb']:.2f} MB")

        RESULTS.mkdir(parents=True, exist_ok=True)
        log = RESULTS / "index_builds.jsonl"
        with log.open("a") as f:
            f.write(json.dumps(info) + "\n")
        print(f"  appended   : {log.relative_to(ROOT)}")

        show_status(conn, args.table)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

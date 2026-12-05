#!/usr/bin/env python3
"""
Step 8 -- load prepared data and embeddings into Postgres.

    python scripts/04_load_db.py                 # images + qa + plip vectors
    python scripts/04_load_db.py --model clip    # add the baseline vectors
    python scripts/04_load_db.py --truncate      # wipe tables first

Reads data/processed/*.jsonl and data/embeddings/<model>.npz.

This step is deliberately fast and repeatable: everything slow (download,
decode, encode) already happened and is cached on disk, so a mistake here
costs seconds rather than a re-run of the whole pipeline.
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

from pathrag import db as DB      # noqa: E402
from pathrag import embed as E    # noqa: E402

PROCESSED = ROOT / "data" / "processed"
EMB_DIR = ROOT / "data" / "embeddings"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"ERROR: {path.relative_to(ROOT)} missing. Run step 6.")
    with path.open() as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------------------
def load_images(conn, records: list[dict]) -> dict[str, int]:
    """COPY images in, then read back the key -> id mapping."""
    cols = ("image_key", "split", "is_cross_split", "image_path",
            "width", "height", "n_qa", "pseudo_caption", "caption_verbatim")
    with conn.cursor() as cur:
        with cur.copy(f"COPY images ({','.join(cols)}) FROM STDIN") as cp:
            for r in records:
                cp.write_row([r.get(c) for c in cols])
    conn.commit()

    rows = conn.execute("SELECT image_key, id FROM images").fetchall()
    return {k: i for k, i in rows}


def load_qa(conn, records: list[dict], key_to_id: dict[str, int]) -> int:
    cols = ("image_id", "split", "question", "answer", "is_yesno")
    skipped = 0
    with conn.cursor() as cur:
        with cur.copy(f"COPY qa_pairs ({','.join(cols)}) FROM STDIN") as cp:
            for r in records:
                image_id = key_to_id.get(r["image_key"])
                if image_id is None:
                    skipped += 1
                    continue
                cp.write_row([image_id, r["split"], r["question"],
                              r["answer"], r["is_yesno"]])
    conn.commit()
    return skipped


def load_embeddings(conn, table: str, keys: list[str], arr: np.ndarray,
                    key_to_id: dict[str, int]) -> tuple[int, int]:
    """
    Insert vectors, matched to images by image_key.

    Matching on the key rather than on row order is what guarantees a
    vector can never be attached to the wrong image, however the two
    files were produced.
    """
    rows, missing = [], 0
    for key, vec in zip(keys, arr):
        image_id = key_to_id.get(key)
        if image_id is None:
            missing += 1
            continue
        rows.append((image_id, vec))

    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO {table} (image_id, embedding) VALUES (%s, %s) "
            f"ON CONFLICT (image_id) DO UPDATE SET embedding = EXCLUDED.embedding",
            rows,
        )
    conn.commit()
    return len(rows), missing


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="plip", choices=sorted(E.MODELS))
    ap.add_argument("--truncate", action="store_true",
                    help="empty the tables before loading")
    ap.add_argument("--embeddings-only", action="store_true",
                    help="skip images/qa, load vectors for --model only")
    args = ap.parse_args()

    emb_path = EMB_DIR / f"{args.model}.npz"
    table = f"emb_{args.model}"

    conn = DB.connect()
    with conn:
        counts = DB.table_counts(conn)
        print("\nbefore:", {k: v for k, v in counts.items() if v})

        if args.truncate:
            print("truncating images, qa_pairs and all embedding tables ...")
            with conn.cursor() as cur:
                cur.execute("TRUNCATE images RESTART IDENTITY CASCADE")
            conn.commit()

        if not args.embeddings_only:
            if DB.table_counts(conn)["images"]:
                print("\nERROR: images table is not empty. Use --truncate to "
                      "reload, or --embeddings-only to add vectors.")
                return 2

            t0 = time.perf_counter()
            img_records = read_jsonl(PROCESSED / "images.jsonl")
            qa_records = read_jsonl(PROCESSED / "qa.jsonl")
            print(f"\nread {len(img_records):,} images, {len(qa_records):,} QA "
                  f"rows from JSONL")

            key_to_id = load_images(conn, img_records)
            print(f"  images   -> {len(key_to_id):,} rows")

            skipped = load_qa(conn, qa_records, key_to_id)
            print(f"  qa_pairs -> {len(qa_records) - skipped:,} rows"
                  + (f"  ({skipped:,} skipped, unknown image)" if skipped else ""))
            print(f"  ({time.perf_counter() - t0:.1f}s)")
        else:
            key_to_id = {k: i for k, i in
                         conn.execute("SELECT image_key, id FROM images").fetchall()}

        if emb_path.exists():
            keys, arr, meta = E.load(emb_path)
            t1 = time.perf_counter()
            n, missing = load_embeddings(conn, table, keys, arr, key_to_id)
            print(f"\n  {table:<9}-> {n:,} vectors (dim {arr.shape[1]}, "
                  f"{meta['hf_id']}) in {time.perf_counter() - t1:.1f}s")
            if missing:
                print(f"  WARNING: {missing:,} vectors had no matching image row")
        else:
            print(f"\n  {emb_path.relative_to(ROOT)} not found -- "
                  f"run scripts/03_embed_images.py --model {args.model}")

        print("\nafter:")
        for t, n in DB.table_counts(conn).items():
            print(f"  {t:<18} {n:>9,}")

        # Integrity checks worth seeing before building an index on top.
        checks = conn.execute("""
            SELECT
              (SELECT count(*) FROM images WHERE is_cross_split) AS cross_split,
              (SELECT count(*) FROM images WHERE pseudo_caption IS NULL
                                              OR pseudo_caption = '') AS empty_caption,
              (SELECT count(DISTINCT split) FROM images)           AS splits,
              (SELECT count(*) FROM images i
                 LEFT JOIN %s e ON e.image_id = i.id
                WHERE e.image_id IS NULL)                          AS unembedded
        """.replace("%s", table)).fetchone()
        print(f"\n  cross-split flagged : {checks[0]:,}")
        print(f"  empty captions      : {checks[1]:,}")
        print(f"  distinct splits     : {checks[2]}")
        print(f"  images w/o vector   : {checks[3]:,}")

    print("\nNext: python scripts/05_build_indexes.py\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

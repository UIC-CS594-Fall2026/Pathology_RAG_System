#!/usr/bin/env python3
"""
Step 7 -- encode every unique image into a 512-d vector.

    python scripts/03_embed_images.py                      # PLIP, auto device
    python scripts/03_embed_images.py --model clip         # the baseline
    python scripts/03_embed_images.py --limit 64 --force   # quick smoke test
    python scripts/03_embed_images.py --device cuda        # Chameleon node

Reads data/processed/images.jsonl (written by step 6) and writes
data/embeddings/<model>.npz. Refuses to overwrite an existing cache
unless --force is given: re-running this by accident would otherwise
throw away a completed pass for no reason.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathrag import embed as E  # noqa: E402

PROCESSED = ROOT / "data" / "processed" / "images.jsonl"
EMB_DIR = ROOT / "data" / "embeddings"


def load_image_records(limit: int | None) -> list[dict]:
    if not PROCESSED.exists():
        raise SystemExit(
            f"ERROR: {PROCESSED.relative_to(ROOT)} not found.\n"
            "Run step 6 first:  python scripts/02_prepare_data.py --full"
        )
    records = []
    with PROCESSED.open() as f:
        for line in f:
            records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="plip", choices=sorted(E.MODELS),
                    help="plip (primary) or clip (baseline)")
    ap.add_argument("--device", default="auto",
                    help="auto | mps | cuda | cpu")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="keep modest on 8 GB unified memory (default 32)")
    ap.add_argument("--limit", type=int, default=None,
                    help="encode only the first N images (smoke test)")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing embedding cache")
    args = ap.parse_args()

    out_path = EMB_DIR / f"{args.model}.npz"
    if out_path.exists() and not args.force:
        keys, arr, meta = E.load(out_path)
        print(f"\n{out_path.relative_to(ROOT)} already exists: "
              f"{arr.shape[0]:,} vectors, dim {arr.shape[1]}, "
              f"model {meta['hf_id']}")
        print("Nothing to do. Pass --force to recompute.\n")
        return 0

    records = load_image_records(args.limit)
    paths, keys, missing = [], [], 0
    for r in records:
        p = ROOT / r["image_path"]
        if p.exists():
            paths.append(p)
            keys.append(r["image_key"])
        else:
            missing += 1

    if missing:
        print(f"WARNING: {missing:,} image files listed in JSONL are missing "
              f"on disk and will be skipped.")
    if not paths:
        raise SystemExit("ERROR: no image files found. Did step 6 finish?")

    device = E.pick_device(args.device)
    print(f"\nmodel    : {args.model}  ({E.MODELS[args.model]})")
    print(f"device   : {device}")
    print(f"images   : {len(paths):,}")
    print(f"batch    : {args.batch_size}\n")

    t0 = time.perf_counter()
    model, processor, hf_id = E.load_encoder(args.model, device)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s\n")

    t1 = time.perf_counter()
    arr = E.encode_images(paths, model, processor, device,
                          batch_size=args.batch_size)
    elapsed = time.perf_counter() - t1

    # Sanity checks that catch a silently broken encode before it reaches
    # the database: unit norms, and self-similarity of 1.0.
    norms = (arr ** 2).sum(axis=1) ** 0.5
    print(f"\nencoded {arr.shape[0]:,} images in {elapsed:.1f}s "
          f"({arr.shape[0] / elapsed:.1f} img/s)")
    print(f"shape          : {arr.shape}")
    print(f"norm min/max   : {norms.min():.6f} / {norms.max():.6f}  (expect 1.0)")
    print(f"self-similarity: {float(arr[0] @ arr[0]):.6f}  (expect 1.0)")
    if arr.shape[0] > 1:
        print(f"pair similarity: {float(arr[0] @ arr[1]):+.4f}  "
              f"(expect well below 1.0)")

    E.save(out_path, keys, arr, args.model, hf_id)
    size_mb = out_path.stat().st_size / 2**20
    print(f"\nsaved {out_path.relative_to(ROOT)}  ({size_mb:.1f} MB)")
    print("\nNext: python scripts/04_load_db.py\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

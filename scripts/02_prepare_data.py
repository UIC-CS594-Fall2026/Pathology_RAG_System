#!/usr/bin/env python3
"""
Step 6 -- prepare the data layer.

    # inspect caption quality on a few hundred streamed rows (~ a few MB)
    python scripts/02_prepare_data.py --preview

    # full run: downloads ~2.5 GB, decodes ~5k images, writes JSONL
    python scripts/02_prepare_data.py --full

Preview mode exists so the pseudo-caption rewrite can be judged BEFORE
committing to a multi-gigabyte download. It streams rows straight from
the Hub without caching the dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathrag import data as D          # noqa: E402
from pathrag import captions as C      # noqa: E402

RULE = "-" * 74


# ---------------------------------------------------------------------------
def cmd_preview(n: int, show: int) -> int:
    print(f"\nStreaming {n} rows from {D.HF_DATASET} (no full download)...\n")

    grouped: dict[int, list[tuple[str, str]]] = defaultdict(list)
    order: list[int] = []
    try:
        for row in D.stream_preview("train", n):
            # streaming gives a decoded PIL image; use its bytes identity
            img = row["image"]
            key = hash(img.tobytes()) if hasattr(img, "tobytes") else id(img)
            if key not in grouped:
                order.append(key)
            grouped[key].append((row["question"], row["answer"]))
    except Exception as e:
        print(f"ERROR streaming dataset: {type(e).__name__}: {e}")
        print("Check network access to huggingface.co.")
        return 1

    print(f"{n} QA rows covered {len(grouped)} distinct images "
          f"({n / max(len(grouped),1):.1f} questions per image)\n")

    stats = C.CaptionStats()
    for key in order[:show]:
        pairs = grouped[key]
        decl = C.build_declarative(pairs, stats)
        verb = C.build_verbatim(pairs)
        print(RULE)
        print(f"image with {len(pairs)} QA pairs")
        print("\n  RAW QA:")
        for q, a in pairs[:8]:
            print(f"    - {q}  ->  {a}")
        if len(pairs) > 8:
            print(f"    ... and {len(pairs)-8} more")
        print("\n  STRATEGY B (declarative, primary):")
        print(f"    {decl}")
        print("\n  STRATEGY A (verbatim, ablation):")
        print(f"    {verb[:300]}{'...' if len(verb) > 300 else ''}")
        print()

    # run the rest through for statistics only
    for key in order[show:]:
        C.build_declarative(grouped[key], stats)

    print(RULE)
    print("REWRITE COVERAGE\n")
    print(stats.summary())
    if stats.unmatched_examples:
        print("\nQuestions that fell back to the generic form:")
        for ex in stats.unmatched_examples[:10]:
            print(f"    {ex}")
    print(RULE)
    print("\nIf the declarative captions read well, run with --full.\n")
    return 0


# ---------------------------------------------------------------------------
def cmd_full(args) -> int:
    images_dir = ROOT / "data" / "images"
    processed_dir = ROOT / "data" / "processed"
    cache_dir = ROOT / "data" / "raw" / "hf_cache"

    print(f"\nLoading {D.HF_DATASET} (first run downloads ~2.5 GB)...")
    try:
        dsd = D.load_dataset_full(cache_dir)
    except Exception as e:
        print(f"ERROR loading dataset: {type(e).__name__}: {e}")
        return 1

    for split in D.SPLITS:
        if split in dsd:
            print(f"  {split:<12} {len(dsd[split]):>8,} QA rows")

    print("\n[1/5] hashing image bytes, grouping QA onto unique images")
    images, qa = D.build_index(dsd, batch_size=args.batch_size)
    print(f"      {len(qa):,} QA rows -> {len(images):,} unique images "
          f"({len(qa)/max(len(images),1):.1f} per image)")

    print("\n[2/5] decoding unique images, perceptual hash, resize, save")
    D.materialise_images(dsd, images, images_dir,
                         max_side=args.max_side, quality=args.quality)
    total_mb = sum(p.stat().st_size for p in images_dir.glob("*.jpg")) / 2**20
    print(f"      wrote {len(images):,} JPEGs, {total_mb:,.0f} MB")

    print("\n[3/5] duplicate / cross-split leakage analysis")
    leak = D.detect_leakage(images)
    for k, v in leak.items():
        print(f"      {k:<30} {v:>8,}")
    if leak["flagged_total"]:
        pct = leak["flagged_total"] / leak["images_total"]
        print(f"      -> {pct:.1%} of images flagged; excluded at eval time")

    print("\n[4/5] building pseudo-captions (both strategies)")
    stats = D.attach_captions(images, qa)
    print("      " + stats.summary().replace("\n", "\n      "))

    print("\n[5/5] writing JSONL")
    paths = D.write_jsonl(images, qa, processed_dir)
    for name, p in paths.items():
        print(f"      {name:<8} {p.relative_to(ROOT)}  "
              f"({p.stat().st_size / 2**20:.1f} MB)")

    report = {
        "dataset": D.HF_DATASET,
        "qa_rows": len(qa),
        "unique_images": len(images),
        "leakage": leak,
        "caption_coverage": stats.coverage,
        "caption_stats": {
            "total": stats.total, "yesno": stats.yesno,
            "open_ended": stats.open_ended,
            "matched_pattern": stats.matched_pattern,
            "fell_back": stats.fell_back,
        },
        "image_max_side": args.max_side,
    }
    rpt_path = processed_dir / "prepare_report.json"
    rpt_path.write_text(json.dumps(report, indent=2))
    print(f"      report   {rpt_path.relative_to(ROOT)}")

    print("\nStep 6 complete. Next: embeddings (scripts/03_embed_images.py)\n")
    return 0


# ---------------------------------------------------------------------------
def cmd_captions_only() -> int:
    """
    Rebuild both captions from the existing JSONL.

    Costs seconds, because captions are TEXT PAYLOAD attached to images --
    they are not what gets embedded. Changing the rewrite rules therefore
    never invalidates the vectors or the ANN index. Only this file changes.
    """
    processed = ROOT / "data" / "processed"
    img_path = processed / "images.jsonl"
    qa_path = processed / "qa.jsonl"
    for p in (img_path, qa_path):
        if not p.exists():
            print(f"ERROR: {p.relative_to(ROOT)} missing. Run --full first.")
            return 1

    images = [json.loads(l) for l in img_path.open()]
    qa = [json.loads(l) for l in qa_path.open()]
    print(f"\nrebuilding captions for {len(images):,} images "
          f"from {len(qa):,} QA pairs\n")

    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in qa:
        grouped[r["image_key"]].append((r["question"], r["answer"]))

    stats = C.CaptionStats()
    before = sum(1 for r in images if r.get("pseudo_caption"))
    for rec in images:
        pairs = grouped.get(rec["image_key"], [])
        rec["pseudo_caption"] = C.build_declarative(pairs, stats)
        rec["caption_verbatim"] = C.build_verbatim(pairs)

    with img_path.open("w") as f:
        for rec in images:
            f.write(json.dumps(rec) + "\n")

    print(stats.summary())
    print(f"\nrewrote {img_path.relative_to(ROOT)} "
          f"({before:,} captions replaced)")

    rpt = processed / "prepare_report.json"
    if rpt.exists():
        report = json.loads(rpt.read_text())
        report["caption_coverage"] = stats.coverage
        report["caption_stats"] = {
            "total": stats.total, "yesno": stats.yesno,
            "open_ended": stats.open_ended,
            "matched_pattern": stats.matched_pattern,
            "fell_back": stats.fell_back,
        }
        rpt.write_text(json.dumps(report, indent=2))
        print(f"updated {rpt.relative_to(ROOT)}")

    print("\nSample captions:\n" + RULE)
    for rec in images[:3]:
        print(f"  {rec['pseudo_caption'][:220]}")
        print()
    return 0


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true",
                      help="stream a sample, show captions, download nothing")
    mode.add_argument("--full", action="store_true",
                      help="full download and preparation")
    mode.add_argument("--captions-only", action="store_true",
                      help="rebuild captions from existing JSONL; no download, "
                           "no image decoding, no re-embedding needed")
    ap.add_argument("-n", type=int, default=200,
                    help="rows to stream in preview mode (default 200)")
    ap.add_argument("--show", type=int, default=4,
                    help="images to print in preview mode (default 4)")
    ap.add_argument("--max-side", type=int, default=384)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    if args.preview:
        return cmd_preview(args.n, args.show)
    if args.captions_only:
        return cmd_captions_only()
    return cmd_full(args)


if __name__ == "__main__":
    raise SystemExit(main())

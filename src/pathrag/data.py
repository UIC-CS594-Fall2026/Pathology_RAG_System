"""
Data layer: PathVQA -> deduplicated images + QA pairs + pseudo-captions.

THE CORE COMPLICATION
---------------------
PathVQA is distributed as one row per QUESTION, and provides no image
identifier at all. The ~32,800 rows cover only ~5,000 distinct images, so
roughly six questions share each image. Before anything else can happen,
image identity has to be reconstructed:

    image_key = sha256(raw encoded image bytes)   -> exact identity
    phash     = perceptual hash of the decoded image -> near-duplicate

Both are needed. sha256 collapses byte-identical rows onto one image.
phash catches the same textbook figure stored twice with different JPEG
compression, which sha256 would miss and which would otherwise leak
between the train and test splits.

EFFICIENCY NOTE
---------------
Hashing uses `Image(decode=False)`, which hands back the stored bytes
without constructing a PIL object. That means pass 1 never decodes a
single image. Only the ~5,000 unique images are decoded, in pass 2, for
resizing and perceptual hashing -- about 6x less work than decoding every
row.
"""
from __future__ import annotations

import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterator

HF_DATASET = "flaviagiammarino/path-vqa"
SPLITS = ("train", "validation", "test")


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
@dataclass
class ImageRecord:
    image_key: str
    split: str                      # split of first occurrence
    src_split: str                  # where to re-read the bytes from
    src_index: int                  # row index within src_split
    phash: str | None = None
    image_path: str | None = None
    width: int | None = None
    height: int | None = None
    n_qa: int = 0
    pseudo_caption: str | None = None
    caption_verbatim: str | None = None
    is_cross_split: bool = False
    splits_seen: set[str] = field(default_factory=set)


@dataclass
class QARecord:
    image_key: str
    split: str
    question: str
    answer: str
    is_yesno: bool


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dataset_full(cache_dir: str | Path | None = None):
    """Download (or reuse) the full dataset. ~2.5 GB on first run."""
    from datasets import load_dataset
    return load_dataset(HF_DATASET, cache_dir=str(cache_dir) if cache_dir else None)


def stream_preview(split: str = "train", n: int = 200) -> Iterator[dict]:
    """
    Stream the first `n` rows WITHOUT downloading the whole dataset.

    Used by --preview so caption quality can be inspected before committing
    to a multi-gigabyte download.
    """
    from datasets import load_dataset
    ds = load_dataset(HF_DATASET, split=split, streaming=True)
    for i, row in enumerate(ds):
        if i >= n:
            break
        yield row


# ---------------------------------------------------------------------------
# Pass 1 : identity + grouping (no image decoding)
# ---------------------------------------------------------------------------
def build_index(dsd, batch_size: int = 256, progress: bool = True
                ) -> tuple[dict[str, ImageRecord], list[QARecord]]:
    """
    Walk every row, hash the raw image bytes, group QA onto unique images.

    Returns (images_by_key, qa_records). Insertion order of images_by_key
    follows first occurrence, which keeps runs reproducible.
    """
    from datasets import Image as HFImage
    from tqdm import tqdm

    from .captions import is_yesno

    images: dict[str, ImageRecord] = {}
    qa: list[QARecord] = []

    for split in SPLITS:
        if split not in dsd:
            continue
        ds = dsd[split].cast_column("image", HFImage(decode=False))
        n = len(ds)
        bar = tqdm(total=n, desc=f"hash {split:<10}", unit="row",
                   disable=not progress)

        row_index = 0
        for batch in ds.iter(batch_size=batch_size):
            for img, question, answer in zip(batch["image"],
                                             batch["question"],
                                             batch["answer"]):
                raw = img["bytes"] if isinstance(img, dict) else img
                key = hashlib.sha256(raw).hexdigest()

                rec = images.get(key)
                if rec is None:
                    rec = ImageRecord(image_key=key, split=split,
                                      src_split=split, src_index=row_index)
                    images[key] = rec
                rec.n_qa += 1
                rec.splits_seen.add(split)

                qa.append(QARecord(image_key=key, split=split,
                                   question=question, answer=answer,
                                   is_yesno=is_yesno(answer)))
                row_index += 1
            bar.update(len(batch["question"]))
        bar.close()

    return images, qa


# ---------------------------------------------------------------------------
# Pass 2 : decode unique images once -> phash, resize, save
# ---------------------------------------------------------------------------
def materialise_images(dsd, images: dict[str, ImageRecord], out_dir: Path,
                       max_side: int = 384, quality: int = 90,
                       progress: bool = True) -> None:
    """
    Decode each unique image exactly once. Compute its perceptual hash,
    downscale so the longest side is `max_side`, and write a JPEG.

    Resizing is lossy and deliberate: PLIP consumes 224x224, so storing
    anything above ~384 px wastes disk for no retrieval benefit. The
    originals stay in the HuggingFace cache if they are ever needed.
    """
    import imagehash
    from PIL import Image as PILImage
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(images), desc="decode+save", unit="img",
               disable=not progress)
    for rec in images.values():
        row = dsd[rec.src_split][rec.src_index]
        img = row["image"]
        if isinstance(img, dict):                      # decode=False leaked through
            img = PILImage.open(io.BytesIO(img["bytes"]))
        img = img.convert("RGB")

        rec.width, rec.height = img.size
        rec.phash = str(imagehash.phash(img))

        w, h = img.size
        scale = max_side / max(w, h)
        if scale < 1.0:
            img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                             PILImage.LANCZOS)

        path = out_dir / f"{rec.image_key[:16]}.jpg"
        img.save(path, "JPEG", quality=quality, optimize=True)
        rec.image_path = str(path.relative_to(out_dir.parents[1]))
        bar.update(1)
    bar.close()


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------
def detect_leakage(images: dict[str, ImageRecord]) -> dict:
    """
    Flag images that occur in more than one split, by either identity.

    Why this matters: PathVQA figures come from pathology textbooks, and
    the same figure can appear in both train and test. If a test image's
    exact twin sits in the retrieval corpus, every retrieval metric is
    inflated and the RAG results are meaningless -- the system is reading
    the answer key. These rows get flagged here and excluded at evaluation
    time, and the counts go in the documentation.
    """
    # (a) byte-identical image appearing under multiple splits
    exact = 0
    for rec in images.values():
        if len(rec.splits_seen) > 1:
            rec.is_cross_split = True
            exact += 1

    # (b) distinct bytes, same perceptual hash, different splits
    by_phash: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in images.values():
        if rec.phash:
            by_phash[rec.phash].append(rec)

    near = 0
    near_groups = 0
    for group in by_phash.values():
        if len(group) < 2:
            continue
        splits = {r.split for r in group}
        if len(splits) > 1:
            near_groups += 1
            for rec in group:
                if not rec.is_cross_split:
                    near += 1
                rec.is_cross_split = True

    dup_groups = sum(1 for g in by_phash.values() if len(g) > 1)
    return {
        "images_total": len(images),
        "exact_cross_split": exact,
        "near_dup_groups": dup_groups,
        "near_dup_cross_split_groups": near_groups,
        "newly_flagged_by_phash": near,
        "flagged_total": sum(1 for r in images.values() if r.is_cross_split),
    }


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------
def attach_captions(images: dict[str, ImageRecord], qa: list[QARecord]):
    """Build both caption strategies for every image. Returns CaptionStats."""
    from .captions import CaptionStats, build_declarative, build_verbatim

    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in qa:
        grouped[r.image_key].append((r.question, r.answer))

    stats = CaptionStats()
    for key, rec in images.items():
        pairs = grouped.get(key, [])
        rec.pseudo_caption = build_declarative(pairs, stats)
        rec.caption_verbatim = build_verbatim(pairs)
    return stats


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_jsonl(images: dict[str, ImageRecord], qa: list[QARecord],
                out_dir: Path) -> dict[str, Path]:
    """
    Persist to JSONL before touching Postgres.

    Keeping the slow download/decode stage separate from the database load
    means a mistake in the load step costs seconds, not another download.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = out_dir / "images.jsonl"
    qa_path = out_dir / "qa.jsonl"

    with img_path.open("w") as f:
        for rec in images.values():
            d = asdict(rec)
            d.pop("splits_seen", None)
            d["splits_seen"] = sorted(rec.splits_seen)
            f.write(json.dumps(d) + "\n")

    with qa_path.open("w") as f:
        for r in qa:
            f.write(json.dumps(asdict(r)) + "\n")

    return {"images": img_path, "qa": qa_path}

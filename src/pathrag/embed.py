"""
Embedding layer: images (and text) -> 512-d vectors.

MODELS
------
  plip : vinid/plip                       PLIP, CLIP ViT-B/32 contrastively
                                          fine-tuned on ~200k pathology
                                          image-text pairs. PRIMARY.
  clip : openai/clip-vit-base-patch32     Generic CLIP, identical architecture
                                          and identical 512-d output.
                                          BASELINE -- the only difference is
                                          training data, so the comparison
                                          isolates domain pretraining rather
                                          than confounding it with a change
                                          of backbone or dimensionality.

DEVICE-AGNOSTIC BY DESIGN
-------------------------
The same code runs on Apple Silicon (mps), a Chameleon GPU node (cuda) and
plain cpu, selected with --device. Nothing else in the pipeline changes,
which is what makes the scalability experiment reproducible across
hardware.

WHY L2-NORMALISE
----------------
Every vector is normalised to unit length before it is stored. Cosine
similarity then reduces to a dot product, pgvector's `<=>` cosine operator
behaves consistently, and query-side fusion (alpha * q_img + (1-alpha) *
q_txt) stays well-behaved because both terms have the same magnitude.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODELS: dict[str, str] = {
    "plip": "vinid/plip",
    "clip": "openai/clip-vit-base-patch32",
}

EMBED_DIM = 512

# PLIP inherits CLIP's text encoder, which hard-truncates at 77 tokens.
# Short questions are unaffected; long pseudo-captions are NOT, and that is
# a documented limitation of the optional caption-rerank experiment.
TEXT_TOKEN_LIMIT = 77


# ---------------------------------------------------------------------------
def pick_device(requested: str = "auto") -> str:
    """Resolve 'auto' against what is actually available."""
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_encoder(model_key: str, device: str):
    """
    Load a CLIP-family model and its processor.

    Returns (model, processor, hf_id). The model is put in eval mode; no
    gradients are ever needed since nothing here is trained.
    """
    import torch
    from transformers import CLIPModel, CLIPProcessor

    hf_id = MODELS.get(model_key, model_key)
    model = CLIPModel.from_pretrained(hf_id)
    processor = CLIPProcessor.from_pretrained(hf_id)

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    dim = model.config.projection_dim
    if dim != EMBED_DIM:
        raise ValueError(
            f"{hf_id} produces {dim}-d vectors but the schema declares "
            f"vector({EMBED_DIM}). Change the schema or the model."
        )
    _ = torch  # keep the import meaningful for readers
    return model, processor, hf_id


def _features(out):
    """
    Extract the projected feature tensor from a model output.

    transformers 4.x returned a plain tensor from get_image_features /
    get_text_features. transformers 5.x returns BaseModelOutputWithPooling
    whose `pooler_output` IS the already-projected 512-d vector (the
    projection head has been applied -- re-applying model.visual_projection
    fails, because that layer expects the 768-d hidden state). This helper
    accepts either shape so the code runs on both major versions.
    """
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and not hasattr(out, "detach"):
        return out.last_hidden_state
    return out


def _l2_normalise(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


# ---------------------------------------------------------------------------
def encode_images(paths: list[Path], model, processor, device: str,
                  batch_size: int = 32, progress: bool = True) -> np.ndarray:
    """
    Encode images to an L2-normalised (N, 512) float32 array.

    Batches are moved to numpy immediately so peak memory stays at roughly
    one batch -- important on an 8 GB machine where the model, the batch and
    Postgres share the same unified memory.
    """
    import torch
    from PIL import Image
    from tqdm import tqdm

    out = np.zeros((len(paths), EMBED_DIM), dtype=np.float32)
    bar = tqdm(total=len(paths), desc=f"encode[{device}]", unit="img",
               disable=not progress)

    for start in range(0, len(paths), batch_size):
        chunk = paths[start:start + batch_size]
        images = [Image.open(p).convert("RGB") for p in chunk]
        inputs = processor(images=images, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            feats = _features(model.get_image_features(**inputs))

        out[start:start + len(chunk)] = feats.detach().cpu().numpy()
        for im in images:
            im.close()
        bar.update(len(chunk))

    bar.close()
    return _l2_normalise(out)


def encode_texts(texts: list[str], model, processor, device: str,
                 batch_size: int = 64, progress: bool = False) -> np.ndarray:
    """
    Encode text to the SAME 512-d space as images.

    This is what makes query-side fusion and text->image search possible:
    CLIP-family dual encoders align both modalities in one space.

    NOTE: inputs longer than 77 tokens are silently truncated.
    """
    import torch
    from tqdm import tqdm

    out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
    bar = tqdm(total=len(texts), desc="encode-text", unit="txt",
               disable=not progress)

    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        inputs = processor(text=chunk, return_tensors="pt",
                           padding=True, truncation=True,
                           max_length=TEXT_TOKEN_LIMIT)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            feats = _features(model.get_text_features(**inputs))

        out[start:start + len(chunk)] = feats.detach().cpu().numpy()
        bar.update(len(chunk))

    bar.close()
    return _l2_normalise(out)


# ---------------------------------------------------------------------------
def save(path: Path, image_keys: list[str], arr: np.ndarray,
         model_key: str, hf_id: str) -> None:
    """
    Cache embeddings next to the keys they belong to.

    Storing the keys in the same file is what makes the later database load
    safe: row order can never silently drift between the vectors and the
    images they describe.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        image_keys=np.array(image_keys, dtype=object),
        embeddings=arr,
        model_key=model_key,
        hf_id=hf_id,
        dim=arr.shape[1],
    )


def load(path: Path) -> tuple[list[str], np.ndarray, dict]:
    data = np.load(path, allow_pickle=True)
    meta = {
        "model_key": str(data["model_key"]),
        "hf_id": str(data["hf_id"]),
        "dim": int(data["dim"]),
    }
    return list(data["image_keys"]), data["embeddings"], meta

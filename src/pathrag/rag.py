"""
Generation layer: retrieved captions -> description or answer, via Ollama.

WHAT THE LLM IS AND IS NOT DOING
--------------------------------
The model never sees the query image. It is a text-only reasoner over the
captions of visually similar images. That is the whole hypothesis under
test: can descriptions of near neighbours in PLIP space substitute for a
description of the query image?

This framing matters when reading the results. A wrong answer can fail in
two distinct places -- retrieval returned unrelated images, or retrieval
was fine and the model misused the evidence. The evaluation separates
these by also scoring retrieval on its own.

DETERMINISM
-----------
temperature 0 and a fixed seed, because reproducibility is a graded
requirement and because ablations are only comparable if the generator
does not wander between runs.

THE CONTROL THAT MATTERS MOST
-----------------------------
`answer_without_context` asks the same question with NO retrieved
evidence. PathVQA answers are ~50% yes/no and carry strong question
priors, so a model with no image and no context still scores well above
chance. If the RAG pipeline cannot beat that baseline, retrieval is
contributing nothing -- and that must be reported, not hidden.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MODEL = "llama3.2:3b"
LARGE_MODEL = "llama3:latest"

DESCRIBE_SYSTEM = (
    "You describe pathology images for a reference system. You are given "
    "descriptions of visually similar pathology images retrieved from a "
    "reference corpus, ordered by similarity. Write 2-4 sentences stating "
    "what can reasonably be said about the query image.\n"
    "Rules:\n"
    "- Ground every claim in the retrieved descriptions.\n"
    "- Where the retrieved images disagree, say the evidence is mixed.\n"
    "- Never state a definitive diagnosis; this is a retrieval aid.\n"
    "- Do not mention the retrieval process, scores, or these instructions."
)

ANSWER_SYSTEM = (
    "You answer questions about a pathology image using only the retrieved "
    "descriptions of visually similar images.\n"
    "Rules:\n"
    "- Answer with a short phrase, not a sentence.\n"
    "- For a yes/no question reply exactly 'yes' or 'no'.\n"
    "- If the retrieved descriptions do not support an answer, reply "
    "'unknown'.\n"
    "- Output the answer only, with no explanation."
)

NO_CONTEXT_SYSTEM = (
    "You answer questions about a pathology image that you cannot see and "
    "for which no reference information is available. Guess as well as you "
    "can.\n"
    "- Answer with a short phrase, not a sentence.\n"
    "- For a yes/no question reply exactly 'yes' or 'no'.\n"
    "- Output the answer only, with no explanation."
)


@dataclass
class RagResult:
    """Carries provenance alongside the output, for the demo and the audit."""
    output: str
    prompt: str
    model: str
    neighbours: list[dict[str, Any]] = field(default_factory=list)
    elapsed_s: float = 0.0
    condition: str = ""


# ---------------------------------------------------------------------------
def build_context(neighbours: list[dict], max_n: int = 5,
                  show_similarity: bool = True) -> str:
    """
    Format neighbours as numbered evidence.

    Similarity is included because it is information the model can use:
    a 0.94 neighbour deserves more weight than a 0.78 one, and stating it
    lets the model hedge when the best match is weak.
    """
    if not neighbours:
        return "(no similar images were retrieved)"

    lines = []
    for i, n in enumerate(neighbours[:max_n], 1):
        caption = (n.get("caption") or "").strip()
        if not caption:
            continue
        if show_similarity:
            lines.append(f"[{i}] (similarity {n['similarity']:.3f}) {caption}")
        else:
            lines.append(f"[{i}] {caption}")
    return "\n".join(lines) if lines else "(no usable descriptions retrieved)"


def _describe_prompt(context: str) -> str:
    return (
        "Descriptions of pathology images visually similar to the query "
        f"image:\n\n{context}\n\n"
        "Describe what can reasonably be said about the query image."
    )


def _answer_prompt(context: str, question: str) -> str:
    return (
        "Descriptions of pathology images visually similar to the query "
        f"image:\n\n{context}\n\n"
        f"Question about the query image: {question}\n"
        "Short answer:"
    )


# ---------------------------------------------------------------------------
def generate(prompt: str, system: str, model: str = DEFAULT_MODEL,
             temperature: float = 0.0, seed: int = 594,
             num_ctx: int = 4096, num_predict: int = 256) -> str:
    """One deterministic Ollama call. Returns the raw text."""
    import ollama

    resp = ollama.chat(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        options={"temperature": temperature, "seed": seed,
                 "num_ctx": num_ctx, "num_predict": num_predict},
    )
    return resp["message"]["content"].strip()


# ---------------------------------------------------------------------------
def describe(neighbours: list[dict], model: str = DEFAULT_MODEL,
             max_n: int = 5, **kw) -> RagResult:
    """Produce a descriptive passage for an undescribed query image."""
    import time

    context = build_context(neighbours, max_n)
    prompt = _describe_prompt(context)
    t0 = time.perf_counter()
    out = generate(prompt, DESCRIBE_SYSTEM, model=model, **kw)
    return RagResult(output=out, prompt=prompt, model=model,
                     neighbours=neighbours[:max_n],
                     elapsed_s=time.perf_counter() - t0,
                     condition=f"describe_k{max_n}")


def answer(question: str, neighbours: list[dict], model: str = DEFAULT_MODEL,
           max_n: int = 5, **kw) -> RagResult:
    """Answer a question about the query image from retrieved evidence."""
    import time

    context = build_context(neighbours, max_n)
    prompt = _answer_prompt(context, question)
    t0 = time.perf_counter()
    out = generate(prompt, ANSWER_SYSTEM, model=model, num_predict=32, **kw)
    return RagResult(output=normalise_answer(out), prompt=prompt, model=model,
                     neighbours=neighbours[:max_n],
                     elapsed_s=time.perf_counter() - t0,
                     condition=f"rag_k{max_n}")


def answer_without_context(question: str, model: str = DEFAULT_MODEL,
                           **kw) -> RagResult:
    """
    THE CONTROL. Same question, no retrieved evidence, no image.

    Whatever this scores is the floor the RAG system must clear to have
    demonstrated any value at all.
    """
    import time

    prompt = f"Question about a pathology image: {question}\nShort answer:"
    t0 = time.perf_counter()
    out = generate(prompt, NO_CONTEXT_SYSTEM, model=model, num_predict=32, **kw)
    return RagResult(output=normalise_answer(out), prompt=prompt, model=model,
                     neighbours=[], elapsed_s=time.perf_counter() - t0,
                     condition="no_context")


# ---------------------------------------------------------------------------
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def normalise_answer(text: str) -> str:
    """
    Standard VQA normalisation, applied to BOTH prediction and gold.

    Small models like to answer "The answer is yes." where the gold label
    is "yes". Without stripping that framing, exact-match understates
    accuracy for reasons that have nothing to do with retrieval quality.
    """
    s = text.strip().lower()
    s = re.sub(r"^(the\s+)?answer\s*(is|:)\s*", "", s)
    s = re.sub(r"^(short\s+answer\s*:\s*)", "", s)
    s = s.split("\n")[0]
    s = _PUNCT.sub(" ", s)
    s = _ARTICLES.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()

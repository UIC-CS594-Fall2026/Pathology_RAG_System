"""
Evaluation metrics.

WHY THESE METRICS
-----------------
PathVQA is conventionally scored with accuracy on the yes/no subset and
exact match plus token-level F1 on the open-ended subset. Those are the
numbers the literature reports, so they are the numbers that make this
system comparable to anything else.

REPORTING THE SUBSETS SEPARATELY IS NOT OPTIONAL
------------------------------------------------
Roughly half of PathVQA answers are "yes" or "no". A model that always
answers "yes" scores around 50% on that subset and 0% on the rest. A
single blended accuracy figure therefore hides almost everything that
matters, and it is the easiest way for a VQA result to look far better
than it is. Every table produced here splits the two.

TOKEN F1 EXISTS BECAUSE EXACT MATCH IS BRUTAL
---------------------------------------------
Gold "foci of fat necrosis" vs prediction "fat necrosis" scores 0.0 on
exact match and 0.8 on token F1. Neither number alone is honest: exact
match understates partial understanding, F1 overstates it by rewarding
word overlap that could be luck. Report both.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")

YES_NO = {"yes", "no"}


def normalise(text: str) -> str:
    """
    Lowercase, strip punctuation and articles, collapse whitespace.

    Applied identically to prediction and gold. Applying it to only one
    side is a classic way to accidentally understate accuracy.
    """
    s = (text or "").strip().lower()
    s = _PUNCT.sub(" ", s)
    s = _ARTICLES.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalise(pred) == normalise(gold) else 0.0


def token_f1(pred: str, gold: str) -> float:
    """
    Harmonic mean of token precision and recall, SQuAD-style.

    Multiset intersection, so repeated tokens are handled correctly.
    """
    p_tokens = normalise(pred).split()
    g_tokens = normalise(gold).split()
    if not p_tokens or not g_tokens:
        return float(p_tokens == g_tokens)

    common = Counter(p_tokens) & Counter(g_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(p_tokens)
    recall = overlap / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def is_yesno(gold: str) -> bool:
    return normalise(gold) in YES_NO


# ---------------------------------------------------------------------------
@dataclass
class Scores:
    """Accumulates per-question scores and reports the split breakdown."""
    condition: str = ""
    n: int = 0
    yesno_n: int = 0
    yesno_correct: int = 0
    open_n: int = 0
    open_em: float = 0.0
    open_f1: float = 0.0
    unknown_n: int = 0
    latencies: list[float] = field(default_factory=list)

    def add(self, pred: str, gold: str, elapsed: float = 0.0) -> None:
        self.n += 1
        if elapsed:
            self.latencies.append(elapsed)
        if normalise(pred) in {"unknown", "unknown unknown"}:
            self.unknown_n += 1

        if is_yesno(gold):
            self.yesno_n += 1
            self.yesno_correct += int(normalise(pred) == normalise(gold))
        else:
            self.open_n += 1
            self.open_em += exact_match(pred, gold)
            self.open_f1 += token_f1(pred, gold)

    # -- derived ----------------------------------------------------------
    @property
    def yesno_accuracy(self) -> float:
        return self.yesno_correct / self.yesno_n if self.yesno_n else 0.0

    @property
    def open_exact_match(self) -> float:
        return self.open_em / self.open_n if self.open_n else 0.0

    @property
    def open_token_f1(self) -> float:
        return self.open_f1 / self.open_n if self.open_n else 0.0

    @property
    def overall_accuracy(self) -> float:
        """Blended figure. Reported for completeness; always read the split."""
        if not self.n:
            return 0.0
        return (self.yesno_correct + self.open_em) / self.n

    @property
    def unknown_rate(self) -> float:
        return self.unknown_n / self.n if self.n else 0.0

    @property
    def mean_latency(self) -> float:
        return sum(self.latencies) / len(self.latencies) if self.latencies else 0.0

    def as_dict(self) -> dict:
        return {
            "condition": self.condition,
            "n": self.n,
            "yesno_n": self.yesno_n,
            "yesno_accuracy": round(self.yesno_accuracy, 4),
            "open_n": self.open_n,
            "open_exact_match": round(self.open_exact_match, 4),
            "open_token_f1": round(self.open_token_f1, 4),
            "overall_accuracy": round(self.overall_accuracy, 4),
            "unknown_rate": round(self.unknown_rate, 4),
            "mean_latency_s": round(self.mean_latency, 3),
        }

    def row(self) -> str:
        return (f"{self.condition:<16}{self.n:>6}"
                f"{self.yesno_accuracy:>10.3f}"
                f"{self.open_exact_match:>10.3f}"
                f"{self.open_token_f1:>10.3f}"
                f"{self.unknown_rate:>10.3f}"
                f"{self.mean_latency:>9.2f}s")

    @staticmethod
    def header() -> str:
        return (f"{'condition':<16}{'n':>6}{'yn-acc':>10}{'open-EM':>10}"
                f"{'open-F1':>10}{'unknown':>10}{'latency':>10}\n" + "-" * 76)


# ---------------------------------------------------------------------------
def retrieval_metrics(retrieved_captions: list[str], gold_answers: list[str]
                      ) -> dict[str, float]:
    """
    Did retrieval surface text containing the answer at all?

    This bounds what generation can possibly achieve: if the gold answer
    never appears in any retrieved caption, no amount of prompting will
    recover it, and the failure belongs to retrieval rather than the LLM.
    Reporting this separates the two failure modes.
    """
    blob = normalise(" ".join(retrieved_captions))
    hits = sum(1 for g in gold_answers
               if g and not is_yesno(g) and normalise(g) in blob)
    openq = sum(1 for g in gold_answers if g and not is_yesno(g))
    return {
        "answer_present_rate": hits / openq if openq else 0.0,
        "open_questions": openq,
    }

"""
Pseudo-caption construction -- the central design decision of the project.

PathVQA ships NO image captions. It provides only (image, question, answer)
triples. But the RAG pipeline needs retrievable *descriptive text* per image.
That text therefore has to be manufactured from the QA supervision.

Two strategies are built, and both are stored (images.pseudo_caption and
images.caption_verbatim) so the comparison is a column swap at query time
rather than a re-ingest:

  STRATEGY A -- verbatim
      "Q: is there necrosis? A: yes | Q: what organ is this? A: liver"
      Zero information loss, but reads as an interrogation transcript.
      Serves as the ablation baseline.

  STRATEGY B -- declarative rewrite              <-- primary
      "There is necrosis. This organ is the liver."
      Rule-based inversion of question+answer into assertions. Closer to
      the kind of prose an LLM expects as evidence, and closer to what a
      real caption corpus would look like.

Strategy B is PATTERN-BASED, not exhaustive. Questions that match no
pattern fall back to a readable "stem: answer" form. The fraction of QA
pairs handled by a real pattern versus the fallback is measured and
reported (see `CaptionStats.coverage`) -- an honest account of how much of
the rewrite is genuine transformation is part of the evaluation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

YES = {"yes", "yes.", "y"}
NO = {"no", "no.", "n"}

# Caps keep retrieval payloads inside a sane prompt budget. A handful of
# PathVQA images carry 40+ QA pairs; dumping all of them would crowd out
# the other neighbours in the RAG context window.
MAX_CLAUSES = 18
MAX_CHARS = 1200


# ---------------------------------------------------------------------------
# Strategy B pattern table.
#
# Each entry: (compiled regex over the lowercased question stem,
#              template for answer == yes,
#              template for answer == no)
# {0}, {1}, ... refer to regex capture groups.
# ---------------------------------------------------------------------------
YESNO_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"^is there (?:any |a |an )?(.+)$"),
     "There is {0}.", "There is no {0}."),
    (re.compile(r"^are there (?:any )?(.+)$"),
     "There are {0}.", "There are no {0}."),
    # Articles are deliberately KEPT in the capture group: stripping "a"/"an"
    # produced "This is not normal kidney." instead of "...a normal kidney."
    (re.compile(r"^is this (.+)$"),
     "This is {0}.", "This is not {0}."),
    (re.compile(r"^are these (.+)$"),
     "These are {0}.", "These are not {0}."),
    (re.compile(r"^is it (.+)$"),
     "It is {0}.", "It is not {0}."),
    # The single most common PathVQA construction by a wide margin:
    # "is cardiovascular present?", "is liver present?", "is bone marrow
    # present?" -- ~8,000 occurrences. An earlier version of this pattern
    # required a leading article ("is THE liver present") and therefore
    # missed essentially all of them, which is what dragged measured
    # coverage down to 62.8%. The article is now optional.
    (re.compile(r"^is (?:the |a |an )?(.+?) "
                r"(present|visible|normal|abnormal|enlarged|dilated|thickened"
                r"|seen|involved|affected|intact|necrotic|inflamed|dead)$"),
     "The {0} is {1}.", "The {0} is not {1}."),
    (re.compile(r"^are (?:the |these )?(.+?) "
                r"(present|visible|normal|abnormal|enlarged|dilated|thickened"
                r"|seen|involved|affected|intact|necrotic|inflamed|dead)$"),
     "The {0} are {1}.", "The {0} are not {1}."),
    (re.compile(r"^does (?:the |this )?(.+?) (show|contain|have) (.+)$"),
     "The {0} {1}s {2}.", "The {0} does not {1} {2}."),
    (re.compile(r"^do (?:the |these )?(.+?) (show|contain|have) (.+)$"),
     "The {0} {1} {2}.", "The {0} do not {1} {2}."),
    (re.compile(r"^(?:was|were) (.+)$"),
     "{0} was observed.", "{0} was not observed."),
    (re.compile(r"^(?:can|could) (?:you )?(?:see|identify) (.+)$"),
     "{0} can be seen.", "{0} cannot be seen."),
    (re.compile(r"^(?:has|have) (?:the |this )?(.+)$"),
     "The {0} is present.", "The {0} is absent."),
]

OPEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # ---- exact-match forms, listed FIRST because the generic patterns
    # below would otherwise swallow them and emit nonsense.
    #
    # These two are the most frequent questions in the whole dataset
    # (~6,800 and ~1,150 occurrences). The generic "what is X" rule turned
    # "what is present?" into "The present is lymph node." and the generic
    # "where is X" rule turned "where is this?" into "The this is located
    # in the urinary." Together they malformed ~24% of all clauses.
    (re.compile(r"^what is present$"), "{ans} is present."),
    (re.compile(r"^what are present$"), "{ans} are present."),
    (re.compile(r"^what is seen$"), "{ans} is seen."),
    (re.compile(r"^what is shown$"), "{ans} is shown."),
    (re.compile(r"^where is this$"), "This is located {ans_loc}."),
    (re.compile(r"^where is it$"), "It is located {ans_loc}."),
    (re.compile(r"^where are these$"), "These are located {ans_loc}."),
    (re.compile(r"^what is this$"), "This is {ans}."),
    (re.compile(r"^what are these$"), "These are {ans}."),
    (re.compile(r"^what type is this$"), "This is {ans}."),
    # "where does this occur?" / "how does this happen?" are the two
    # largest open-ended fallback classes (~500 combined).
    (re.compile(r"^where does (?:this|the) (.+)$"), "This {0} in the {ans}."),
    (re.compile(r"^how does (?:this|the) (.+)$"), "This {0} by {ans}."),
    (re.compile(r"^what does (?:the |this )?(.+?) show$"), "The {0} shows {ans}."),
    (re.compile(r"^what does (?:the|this) (.+)$"), "The {0} {ans}."),
    (re.compile(r"^what stain$"), "The stain is {ans}."),
    (re.compile(r"^what is (?:the |this )?(.+)$"), "The {0} is {ans}."),
    (re.compile(r"^what are (?:the |these )?(.+)$"), "The {0} are {ans}."),
    (re.compile(r"^what type of (.+?) (?:is|are) (?:this|these)$"), "This is {ans} {0}."),
    (re.compile(r"^what kind of (.+?) (?:is|are) (?:this|these)$"), "This is {ans} {0}."),
    # Trailing participles must be stripped ("where is X located?" captured
    # "X located" and produced "The X located is located in..."), and the
    # answer is routed through {ans_loc} so answers that are already
    # locative do not yield "in the in the canals of hering".
    (re.compile(r"^where (?:is|are) (?:the |this )?(.+?)"
                r"(?: located| found| seen| situated| present)?$"),
     "The {0} is located {ans_loc}."),
    # The trailing copula clause must be dropped, or "how many nuclei are
    # visible?" became "There are two nuclei are visible."
    (re.compile(r"^how many (.+?)(?: (?:are|is|can be) [\w ]+)?$"),
     "There are {ans} {0}."),
    (re.compile(r"^how much (.+?)(?: (?:are|is|can be) [\w ]+)?$"),
     "The amount of {0} is {ans}."),
    (re.compile(r"^which (.+?)(?: (?:is|are) [\w ]+)?$"), "The {0} is {ans}."),
    (re.compile(r"^who (.+)$"), "{ans} {0}."),
    (re.compile(r"^when (.+)$"), "{0} occurs {ans}."),
    (re.compile(r"^why (.+)$"), "{0} because {ans}."),
]


@dataclass
class CaptionStats:
    """Diagnostics for the rewrite, reported in the evaluation."""
    total: int = 0
    yesno: int = 0
    open_ended: int = 0
    matched_pattern: int = 0
    fell_back: int = 0
    unmatched_examples: list[str] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        """Fraction of QA pairs rewritten by a real pattern (not the fallback)."""
        return self.matched_pattern / self.total if self.total else 0.0

    def summary(self) -> str:
        return (
            f"QA pairs       : {self.total:,}\n"
            f"  yes/no       : {self.yesno:,} ({self.yesno / max(self.total,1):.1%})\n"
            f"  open-ended   : {self.open_ended:,} ({self.open_ended / max(self.total,1):.1%})\n"
            f"pattern matched: {self.matched_pattern:,} ({self.coverage:.1%})\n"
            f"fell back      : {self.fell_back:,} ({self.fell_back / max(self.total,1):.1%})"
        )


def is_yesno(answer: str) -> bool:
    return answer.strip().lower() in YES | NO


def _stem(question: str) -> str:
    """Lowercase, strip trailing punctuation and whitespace."""
    return question.strip().rstrip("?.!").strip().lower()


def _tidy(text: str) -> str:
    """Collapse whitespace, fix spacing before punctuation, capitalise."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    if text and not text.endswith((".", "!", "?")):
        text += "."
    return text


# Grammatical inversion only survives on SHORT captures. PathVQA contains
# long descriptive questions ("is embolus derived from a lower-extremity
# deep venous thrombus lodged in a pulmonary artery branch?") where moving
# the auxiliary verb produces word salad. Past this many words in the
# captured groups we stop trying to be clever and keep the question intact.
#
# This deliberately LOWERS measured pattern coverage. Coverage was only ever
# a proxy; readable evidence for the LLM is the actual goal, and chasing
# coverage produced captions like "The liver stem cells (oval cells) located
# is located in the in the canals of hering."
MAX_INVERT_WORDS = 8

_PREPOSITIONS = ("in ", "on ", "at ", "within ", "near ", "around ",
                 "under ", "above ", "below ", "between ", "along ",
                 "throughout ", "adjacent ", "beneath ", "inside ")


def _invertible(match: re.Match[str]) -> bool:
    """True when every captured group is short enough to rearrange safely."""
    words = sum(len(g.split()) for g in match.groups() if g)
    return words <= MAX_INVERT_WORDS


def _as_location(answer: str) -> str:
    """
    Render an answer as a locative phrase without doubling prepositions.

    "cortex"            -> "in the cortex"
    "in the canals ..." -> "in the canals ..."   (already locative)
    """
    low = answer.lower()
    if low.startswith(_PREPOSITIONS):
        return answer
    return f"in the {answer}"


def _question_form(question: str, answer: str) -> str:
    """
    Fallback: keep the question verbatim and append the answer.

    Always grammatical, never invents structure, and loses no information
    -- which makes it a safer default than a botched inversion.
    """
    q = question.strip()
    if not q.endswith("?"):
        q += "?"
    q = q[0].upper() + q[1:] if q and q[0].islower() else q
    a = answer.strip().rstrip(".")
    a = a[0].upper() + a[1:] if a and a[0].islower() else a
    return f"{q} {a}."


def qa_to_clause(question: str, answer: str,
                 stats: CaptionStats | None = None) -> str:
    """
    Rewrite one question/answer pair as a declarative clause (strategy B).

    Returns a readable fallback ("stem: answer") when no pattern applies,
    so no supervision is ever silently dropped.
    """
    stem = _stem(question)
    ans = answer.strip().rstrip(".").strip()
    ans_l = ans.lower()

    if stats:
        stats.total += 1

    # ---- yes/no ----------------------------------------------------------
    if ans_l in YES | NO:
        if stats:
            stats.yesno += 1
        affirmative = ans_l in YES
        for pattern, yes_tpl, no_tpl in YESNO_PATTERNS:
            m = pattern.match(stem)
            if m and _invertible(m):
                if stats:
                    stats.matched_pattern += 1
                tpl = yes_tpl if affirmative else no_tpl
                return _tidy(tpl.format(*m.groups()))
        if stats:
            stats.fell_back += 1
            if len(stats.unmatched_examples) < 15:
                stats.unmatched_examples.append(f"[{ans_l}] {question}")
        return _question_form(question, "Yes" if affirmative else "No")

    # ---- open-ended ------------------------------------------------------
    if stats:
        stats.open_ended += 1
    for pattern, tpl in OPEN_PATTERNS:
        m = pattern.match(stem)
        if m and _invertible(m):
            if stats:
                stats.matched_pattern += 1
            # Original answer casing is preserved: lowercasing turned the
            # stain name "H and E" into "h and e".
            return _tidy(tpl.format(*m.groups(), ans=ans, ans_loc=_as_location(ans)))

    if stats:
        stats.fell_back += 1
        if len(stats.unmatched_examples) < 15:
            stats.unmatched_examples.append(f"[{ans_l}] {question}")
    return _question_form(question, ans)


def build_declarative(qa: list[tuple[str, str]],
                      stats: CaptionStats | None = None) -> str:
    """
    STRATEGY B: one image's QA pairs -> a descriptive passage.

    Order is preserved (it is the dataset's own order) but duplicate
    clauses are removed -- PathVQA repeats near-identical questions on the
    same image fairly often, and repeated sentences waste prompt budget.
    """
    seen: set[str] = set()
    clauses: list[str] = []
    for question, answer in qa:
        clause = qa_to_clause(question, answer, stats)
        key = clause.lower()
        if key in seen:
            continue
        seen.add(key)
        clauses.append(clause)
        if len(clauses) >= MAX_CLAUSES:
            break

    caption = " ".join(clauses)
    if len(caption) > MAX_CHARS:
        caption = caption[:MAX_CHARS].rsplit(".", 1)[0] + "."
    return caption


def build_verbatim(qa: list[tuple[str, str]]) -> str:
    """
    STRATEGY A: raw concatenation, the ablation baseline.

    Deliberately lossless and deliberately unpolished -- the point of the
    comparison is to find out whether the rewrite in strategy B actually
    buys anything downstream.
    """
    parts = [
        f"Q: {q.strip()} A: {a.strip().rstrip('.')}"
        for q, a in qa[:MAX_CLAUSES]
    ]
    caption = " | ".join(parts)
    return caption[:MAX_CHARS] if len(caption) > MAX_CHARS else caption

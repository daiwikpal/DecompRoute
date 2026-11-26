"""Deterministic answer scorers, one per pool `scorer` value.

score(scorer, gold, pred, query) returns True / False, or None if the
prediction couldn't be parsed (for example, no option letter in an MC answer).
Callers treat None as incorrect but should count it separately.

`math` uses math-verify, whose timeouts rely on SIGALRM: call it from the main
thread only.
"""
from __future__ import annotations

import re
import string

from .build_pool import LETTERS, last_boxed

_OPTION_LINE = re.compile(r"^([A-J])\. (.*)$", re.M)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def _strip_markup(text: str) -> str:
    return text.strip().strip("*_`").strip()


# ---------------------------------------------------------------- multiple choice


def mc_letter(pred: str, query: str) -> str | None:
    """Option letter in `pred`. `query` supplies the options ('A. ...' lines)."""
    options = dict(_OPTION_LINE.findall(query))
    valid = "".join(options) or LETTERS
    text = _strip_markup(pred)
    standalone = set(re.findall(rf"(?<![A-Za-z])\(?([{valid}])\)?(?![A-Za-z])", text))
    m = re.match(rf"^\(?([{valid}])\)?(?:[.):\s]|$)", text)
    if m and standalone <= {m.group(1)}:
        return m.group(1)
    m = re.search(rf"(?:answer|option)\s*(?:is|:)?\s*\(?([{valid}])\)?(?![A-Za-z])", text, re.I)
    if m:
        return m.group(1).upper()
    norm = normalize_qa(text)
    for letter, option in options.items():
        if norm and norm == normalize_qa(option):
            return letter
    return standalone.pop() if len(standalone) == 1 else None


def score_mc(gold: str, pred: str, query: str) -> bool | None:
    letter = mc_letter(pred, query)
    return None if letter is None else letter == gold.strip().upper()


# ---------------------------------------------------------------- numeric (GSM8K)


def last_number(text: str) -> float | None:
    nums = _NUMBER.findall(text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def score_numeric(gold: str, pred: str) -> bool | None:
    value = last_number(pred)
    if value is None:
        return None
    target = float(gold.replace(",", ""))
    return abs(value - target) < 1e-6 or abs(value - target) <= 1e-4 * abs(target)


# ---------------------------------------------------------------- math (MATH)


def _norm_latex(text: str) -> str:
    text = re.sub(r"\\(left|right|!|,|;|displaystyle)", "", text)
    text = text.replace("dfrac", "frac").replace("tfrac", "frac").replace("$", "")
    return re.sub(r"\s+", "", text).rstrip(".")


def score_math(gold: str, pred: str) -> bool | None:
    from math_verify import parse, verify

    boxed = last_boxed(pred)
    answer = boxed if boxed is not None else _strip_markup(pred)
    if not answer:
        return None
    if _norm_latex(answer) == _norm_latex(gold):
        return True
    parsed = parse(f"${answer}$")
    if not parsed:
        return None
    return bool(verify(parse(f"${gold}$"), parsed))


# ---------------------------------------------------------------- short-answer QA (HotpotQA)


def normalize_qa(text: str) -> str:
    """SQuAD normalization: lowercase, drop punctuation and articles, squash spaces."""
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def score_qa(gold: str, pred: str) -> bool | None:
    """Exact match after normalization, or the gold tokens appear contiguously in the prediction."""
    g, p = normalize_qa(gold).split(), normalize_qa(_strip_markup(pred)).split()
    if not p:
        return None
    if not g:
        return False
    return any(p[i : i + len(g)] == g for i in range(len(p) - len(g) + 1))


def score(scorer: str, gold: str, pred: str | None, query: str = "") -> bool | None:
    if pred is None:
        return None
    if scorer == "mc":
        return score_mc(gold, pred, query)
    if scorer == "numeric":
        return score_numeric(gold, pred)
    if scorer == "math":
        return score_math(gold, pred)
    if scorer == "qa":
        return score_qa(gold, pred)
    raise ValueError(f"unknown scorer {scorer!r}")

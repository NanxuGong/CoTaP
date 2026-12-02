"""Strict answer parsing and the reward of a multiple-choice question.

    parse_letters(text, n_options, multi) -> sorted list of option letters, or None (unparseable / out of range)
    reward(question, response)            -> float in [0, 1]

The response must consist only of option letters (optionally in parentheses) separated by commas, spaces or semicolons, with an optional trailing period:
"B", "(B)", "B.", "A, C", "A,C".  Anything else (free text, "Answer: B", "B. Drusen", letters outside the option range) scores 0.
Single-answer types (T1 T2 T6 T7): exact match 1 / 0.  Multi-answer (T3): set F1 between the predicted and the gold letters (1 only for an exact set).
Ordinal (T4 T5): 1 exact, 0.25 when the chosen option is exactly one grade / stage away, else 0 (a non-grade distractor is 0).
"""
from __future__ import annotations

import re

LETTERS = "ABCDEFGH"
_ONE = r"\(?\s*([A-H])\s*\)?"
_STRICT = re.compile(rf"^\s*{_ONE}(?:\s*[,\uff0c;/]\s*{_ONE}|\s+{_ONE})*\s*\.?\s*$", re.I)


def parse_letters(text: str, n_options: int, multi: bool = False):
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r"^<answer>\s*|\s*</answer>$", "", t, flags=re.I)
    if not _STRICT.match(t):
        return None
    got = sorted(set(re.findall(r"[A-H]", t.upper())))
    if not got or any(LETTERS.index(g) >= n_options for g in got):
        return None
    if not multi and len(got) != 1:
        return None
    return got


def f1(pred, gold):
    p, g = set(pred), set(gold)
    tp = len(p & g)
    if tp == 0:
        return 0.0
    pr, rc = tp / len(p), tp / len(g)
    return 2 * pr * rc / (pr + rc)


def reward(q: dict, response: str) -> float:
    n = len(q["options"])
    rt = q["reward_type"]
    pred = parse_letters(response, n, multi=(rt == "multi"))
    if pred is None:
        return 0.0
    gold = q["gt_letters"]
    if rt == "multi":
        return f1(pred, gold)
    if rt == "ordinal":
        ordv = q["ordinal"]
        p = ordv[LETTERS.index(pred[0])]
        g = q["gt_ordinal"]
        if p is None:
            return 0.0
        return 1.0 if p == g else (0.25 if abs(p - g) == 1 else 0.0)
    return 1.0 if pred == gold else 0.0

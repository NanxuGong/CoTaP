"""The paper's metrics from the episodes files of ``cotap.eval.evaluate``: accuracy (strict exact match) and macro-F1 over option letters, per benchmark and overall.

    python -m cotap.eval.score <out>.episodes.jsonl [<out2>.episodes.jsonl ...]

With several files (the sampled runs of one model) the mean and the sample standard deviation over the files are printed as well.  Values are percentages.
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple

BENCHMARKS = ("FunBench", "OmniMedVQA")


def letters(x: Any) -> List[str]:
    """Option letters of a gold / predicted answer: a list, or a string such as ``"A"``, ``"AC"`` or ``"['A', 'C']"``."""
    if x is None:
        return []
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("["):
            try:
                x = ast.literal_eval(s)
            except Exception:  # noqa: BLE001
                x = re.findall(r"[A-H]", s)
        else:
            x = re.findall(r"[A-H]", s.upper())
    return [str(a).strip().upper() for a in x]


def normalise(episodes: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Episode records -> ``{qid, bench, gt, pred, correct}``: ``pred`` = the strict letters, ``correct`` = the strict exact match of the episode."""
    return [{"qid": str(r["qid"]), "bench": r["bench"], "gt": letters(r["gt"]), "pred": letters(r.get("strict_letters")), "correct": int(bool(r.get("strict_exact")))}
            for r in episodes]


def accuracy_f1(rows: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """(accuracy, macro-F1) in %.  Every option letter is a class; its F1 comes from the true / false positives and false negatives summed over the rows, and the mean is over the letters
    that occur in a gold or a predicted answer."""
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        g, p = set(letters(r["gt"])), set(letters(r.get("pred")))
        for c in g & p:
            tp[c] += 1
        for c in p - g:
            fp[c] += 1
        for c in g - p:
            fn[c] += 1
    f1 = []
    for c in sorted(set(tp) | set(fp) | set(fn)):
        d = 2 * tp[c] + fp[c] + fn[c]
        f1.append(2 * tp[c] / d if d else 0.0)
    return 100 * sum(bool(r["correct"]) for r in rows) / len(rows), 100 * sum(f1) / len(f1)


def cells(rows: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], float]:
    """{(benchmark | "Overall", "Acc" | "F1"): value} of normalised rows (the benchmarks present in the rows, then all of them)."""
    groups = [(b, [r for r in rows if r["bench"] == b]) for b in BENCHMARKS]
    out = {}
    for name, rs in [g for g in groups if g[1]] + [("Overall", list(rows))]:
        out[(name, "Acc")], out[(name, "F1")] = accuracy_f1(rs)
    return out


def mean_std(v: Sequence[float]) -> Tuple[float, float]:
    """mean and sample standard deviation (n - 1); nan for a single value."""
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")


def score_file(path: str) -> Dict[Tuple[str, str], float]:
    with open(path, encoding="utf-8") as fh:
        return cells(normalise(json.loads(l) for l in fh if l.strip()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episodes", nargs="+", help="episodes.jsonl files written by cotap.eval.evaluate (one per sampled run)")
    args = ap.parse_args()
    runs = [score_file(p) for p in args.episodes]
    keys = sorted(runs[0], key=lambda k: (k[0] == "Overall", k))
    print("| file | " + " | ".join(f"{b} {m}" for b, m in keys) + " |\n|---|" + "---|" * len(keys))
    for p, c in zip(args.episodes, runs):
        print(f"| {p} | " + " | ".join(f"{c[k]:.2f}" for k in keys) + " |")
    if len(runs) > 1:
        ms = [mean_std([c[k] for c in runs]) for k in keys]
        print("| mean +- std (n-1) | " + " | ".join(f"{m:.2f} +- {s:.2f}" for m, s in ms) + " |")


if __name__ == "__main__":
    main()

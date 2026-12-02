"""Unit tests of the paper metrics (cotap/eval/score.py): accuracy by strict exact match and macro-F1 over option letters, per benchmark and overall."""
from __future__ import annotations

import json

import pytest

from cotap.eval import score as SC


def ep(qid, bench, gt, pred, exact):
    return {"qid": qid, "bench": bench, "gt": gt, "strict_letters": pred, "strict_exact": exact}


EPS = [ep("a1", "FunBench", ["A"], ["A"], 1.0), ep("a2", "FunBench", ["A"], ["B"], 0.0), ep("a3", "FunBench", ["B"], ["B"], 1.0), ep("a4", "FunBench", ["B"], [], 0.0),
       ep("o1", "OmniMedVQA", ["A", "C"], ["A", "C"], 1.0), ep("o2", "OmniMedVQA", ["C"], ["C"], 1.0)]


def test_letters_accepts_lists_and_strings():
    assert SC.letters(["a", " B "]) == ["A", "B"] and SC.letters("AC") == ["A", "C"] and SC.letters("['A', 'C']") == ["A", "C"] and SC.letters(None) == [] and SC.letters("") == []


def test_normalise_keeps_the_strict_letters_and_the_strict_exact_match():
    rows = SC.normalise(EPS)
    assert rows[1] == {"qid": "a2", "bench": "FunBench", "gt": ["A"], "pred": ["B"], "correct": 0} and rows[3]["pred"] == [] and rows[4]["gt"] == ["A", "C"]


def test_accuracy_and_macro_f1():
    rows = SC.normalise(EPS[:4])
    acc, f1 = SC.accuracy_f1(rows)
    # letter A: tp 1, fp 0, fn 1 -> 2/3; letter B: tp 1, fp 1, fn 1 -> 1/2
    assert acc == pytest.approx(50.0) and f1 == pytest.approx(100 * (2 / 3 + 1 / 2) / 2)


def test_cells_report_each_benchmark_and_all_rows():
    c = SC.cells(SC.normalise(EPS))
    assert set(c) == {(b, m) for b in ("FunBench", "OmniMedVQA", "Overall") for m in ("Acc", "F1")}
    assert c[("FunBench", "Acc")] == pytest.approx(50.0) and c[("OmniMedVQA", "Acc")] == 100.0 and c[("OmniMedVQA", "F1")] == 100.0 and c[("Overall", "Acc")] == pytest.approx(400 / 6)
    assert set(SC.cells([r for r in SC.normalise(EPS) if r["bench"] == "FunBench"])) == {(b, m) for b in ("FunBench", "Overall") for m in ("Acc", "F1")}


def test_mean_std_is_the_sample_std():
    m, s = SC.mean_std([1.0, 2.0, 4.0])
    assert m == pytest.approx(7 / 3) and s == pytest.approx(((1 - 7 / 3) ** 2 + (2 - 7 / 3) ** 2 + (4 - 7 / 3) ** 2) ** 0.5 / 2 ** 0.5)
    assert SC.mean_std([5.0])[0] == 5.0 and SC.mean_std([5.0])[1] != SC.mean_std([5.0])[1]


def test_the_command_line_scores_files_and_averages_them(tmp_path, capsys, monkeypatch):
    files = []
    for i, k in enumerate((0, 1)):
        p = tmp_path / f"s{i}.episodes.jsonl"
        p.write_text("".join(json.dumps(dict(e, strict_exact=1.0 if k else e["strict_exact"])) + "\n" for e in EPS))
        files.append(str(p))
    monkeypatch.setattr("sys.argv", ["score", *files])
    SC.main()
    out = capsys.readouterr().out
    assert "FunBench Acc" in out and "mean +- std" in out and out.count("s0.episodes.jsonl") == 1

"""The gate (cotap/optim/gate.py): the adoption rule on exact question-equivalent nets, the paired sampled evaluation, the call-rate log and the staged gate set.  No model, no data."""
from __future__ import annotations

import json

import pytest

from cotap.optim import gate


def per(**nets):
    return {t.replace("_", " "): {"changed": 10, "mean_old": 0.5, "mean_new": 0.5, "net": float(n)} for t, n in nets.items()}


def _fractional_per_type(n_samples, right_old, right_new):
    """paired_eval on ONE question with n_samples answers per library: old / new = the number of right answers (run_pairs fake keyed by the library path)."""
    q = {"qid": "q1", "family": "T4", "modality": "CFP"}

    def run_pairs(jobs):
        out = {"old": right_old, "new": right_new}
        seen = {}
        res = []
        for _q, lib, _sp in jobs:
            i = seen.get(lib, 0)
            seen[lib] = i + 1
            res.append({"correct": i < out[lib]})
        return res
    return gate.paired_eval([q], "old", "new", run_pairs, n_samples=n_samples)


def gate_rows(n_types=10, per_type=7, dup=False):
    fams = [("T1", "CFP"), ("T1", "OCT"), ("T1", "UWF"), ("T2", "CFP"), ("T2", "OCT"), ("T3", "CFP"), ("T3", "UWF"), ("T4", "CFP"), ("T5", "OCT"), ("T6", "CFP")][:n_types]
    rows = [{"qid": f"GATE_{f}_{m}_{i:03d}", "family": f, "modality": m, "path": f"/x/{f}{m}{i}.jpg"} for f, m in fams for i in range(per_type)]
    if dup:
        rows[1]["qid"] = rows[0]["qid"]
    return rows


def test_sampled_paired_eval_is_paired_by_seed_and_reports_question_equivalents():
    """no data needed: n_samples sampled answers per question and library, the same seed for old and new, net = sum over questions of (mean new - mean old)."""
    qs = [{"qid": f"q{i}", "family": "T4", "modality": "cfp"} for i in range(10)] + [{"qid": f"o{i}", "family": "T5", "modality": "OCT"} for i in range(4)]
    seen = []

    def run_pairs(jobs):
        seen.extend(jobs)
        out = []
        for q, lib, sp in jobs:
            assert sp["temperature"] == 1.0 and 0 <= sp["seed"] < 2 ** 31
            if q["qid"].startswith("q"):                       # T4: old right on 1 of 4 samples, new on 3 of 4, for every question
                out.append({"correct": sp["sample"] < (3 if lib == "new" else 1)})
            else:                                              # T5: both libraries right on the same samples (same seed -> same outcome)
                out.append({"correct": sp["seed"] % 2 == 0})
        return out

    per = gate.paired_eval(qs, "old", "new", run_pairs)
    assert len(seen) == 2 * 14 * 4 and seen[:len(seen) // 2] == [(q, "old", sp) for q, _, sp in seen[:len(seen) // 2]]
    assert per["T4 CFP"] == {"changed": 10, "n": 10, "samples": 4, "mean_old": 0.25, "mean_new": 0.75, "net": 5.0}
    assert per["T5 OCT"]["net"] == 0.0 and per["T5 OCT"]["mean_old"] == per["T5 OCT"]["mean_new"]
    old_sp = {(q["qid"], sp["sample"]): sp["seed"] for q, lib, sp in seen if lib == "old"}
    new_sp = {(q["qid"], sp["sample"]): sp["seed"] for q, lib, sp in seen if lib == "new"}
    assert old_sp == new_sp and len(set(old_sp.values())) == len(old_sp) == 56                      # paired, and one seed per (question, sample)
    # reproducible, and different for another step / seed
    assert gate.sample_seed(3, "q1", 2) == gate.sample_seed(3, "q1", 2) != gate.sample_seed(4, "q1", 2) and gate.sample_seed(3, "q1", 2) != gate.sample_seed(3, "q1", 2, seed=2)
    assert gate.sampling_spec(3, "q1", 2) == {"temperature": 1.0, "seed": gate.sample_seed(3, "q1", 2), "sample": 2}
    assert gate.N_SAMPLES == 4 and gate.paired_eval(qs[:2], "old", "new", lambda jobs: [{"correct": True}] * len(jobs), n_samples=3)["T4 CFP"]["samples"] == 3
    with pytest.raises(RuntimeError):
        gate.paired_eval(qs[:2], "old", "new", lambda jobs: [{"correct": True}])


def test_net_comes_from_exact_totals_not_from_rounded_means():
    """49 questions: (mean_new - mean_old) rounded to 4 places times 49 would give 1.999 for an exact +2 (and -2.999 for an exact -3)."""
    qs = [{"qid": f"q{i}", "family": "T4", "modality": "CFP"} for i in range(49)]

    def run(old_n, new_n):                               # `old_n` / `new_n` questions answered right on sample 0 only (so old_n / 4 and new_n / 4 question-equivalents)
        def f(jobs):
            return [{"correct": int(q["qid"][1:]) < (old_n if lib == "old" else new_n) and sp["sample"] == 0} for q, lib, sp in jobs]
        return f

    up = gate.paired_eval(qs, "old", "new", run(8, 16))["T4 CFP"]             # 8 more correct answers over 4 samples = +2.0
    assert up["net"] == 2.0 and (up["mean_new"] - up["mean_old"]) * 49 != 2.0        # the rounded means could not give it back
    assert gate.decide({"T4 CFP": up}, "T4 CFP")["adopt"]
    down = gate.paired_eval(qs, "old", "new", run(12, 0))["T4 CFP"]           # exactly -3
    assert down["net"] == -3.0
    assert not gate.decide({"T4": {"net": 5}, "T4 CFP": down}, "T4")["adopt"]       # an exact -3 on another affected type blocks adoption


def test_changed_tool_call_rates_are_logged_per_type_and_reported():
    """logging only: how often the changed tool is called in the new (and old) answers, per type, over all questions and samples; the adoption rule is untouched."""
    qs = [{"qid": f"q{i}", "family": "T4", "modality": "CFP"} for i in range(10)] + [{"qid": f"o{i}", "family": "T5", "modality": "OCT"} for i in range(5)]

    def run(jobs):
        out = []
        for q, lib, sp in jobs:
            calls = ["gen_T4_CFP_s5", "gen_T4_CFP_s5", "cfp_flair"] if lib == "new" and q["qid"].startswith("q") and sp["sample"] < 3 else ["cfp_flair"]
            if lib == "old" and q["qid"].startswith("q") and sp["sample"] == 0:
                calls = ["gen_T4_CFP_s5"]
            out.append({"correct": lib == "new" and q["qid"].startswith("q"), "calls": calls})
        return out

    per = gate.paired_eval(qs, "old", "new", run, tool="gen_T4_CFP_s5")
    tc = per["T4 CFP"]["tool_calls"]
    assert tc["tool"] == "gen_T4_CFP_s5"
    assert tc["new"] == {"answers": 40, "answers_calling": 30, "calls": 60, "share": 0.75} and tc["old"] == {"answers": 40, "answers_calling": 10, "calls": 10, "share": 0.25}
    assert per["T5 OCT"]["tool_calls"]["new"]["share"] == 0.0 and per["T4 CFP"]["net"] == 10.0 and per["T4 CFP"]["mean_new"] == 1.0           # the rule's numbers are the same
    assert "tool_calls" not in gate.paired_eval(qs, "old", "new", run)["T4 CFP"]                                                   # no tool (hide / delete): nothing logged
    assert "tool_calls" not in gate.paired_eval(qs, "old", "new", lambda jobs: [{"correct": True}] * len(jobs), tool="x")["T4 CFP"]             # a runner that reports no calls
    rep = gate.optimizer_report({"target": "T4 CFP", "adopt": True, "reason": "r", "per_type": per})
    assert rep["per_type"]["T4 CFP"]["tool_calls"] == tc
    assert gate.decide(per, "T4 CFP")["adopt"]
    # which tool an action logs
    ct = gate.changed_tool
    assert ct({"kind": "generate", "name": "gen_T4_CFP_s5"}) == "gen_T4_CFP_s5" and ct({"kind": "code", "tool": "gen_T4_CFP_s5"}) == "gen_T4_CFP_s5"
    assert ct({"kind": "render", "tool": "cfp_glaucoma_workup"}) == ct({"kind": "description", "tool": "cfp_glaucoma_workup"}) == "cfp_glaucoma_workup"
    assert ct({"kind": "scope", "tool": "x"}) is None and ct({"kind": "delete", "tool": "x"}) is None

    from cotap.optim import tool_optimizer as HO

    txt = HO.gate_text({"T4 CFP": {**per["T4 CFP"]}})
    assert "gen_T4_CFP_s5 called in 30 of 40 new answers (60 calls) vs 10 of 40 old" in txt


def test_a_gain_adopts_and_net_zero_or_a_loss_rejects():
    assert not gate.decide(per(T4_CFP=0), "T4 CFP")["adopt"]                         # net 0: not a gain
    assert not gate.decide(per(T4_CFP=-0.25), "T4 CFP")["adopt"]
    d = gate.decide(per(T4_CFP=0.25), "T4 CFP")
    assert d["adopt"] and d["net"] == 0.25 and d["reason"] == "target T4 CFP net +0.25"
    assert gate.decide(per(T4_CFP=1e-12), "T4 CFP")["adopt"] is False              # inside the float slack: still zero
    r = gate.decide(per(T4_CFP=0), "T4 CFP")
    assert "not above 0" in r["reason"] and r["net"] == 0


def test_every_other_affected_type_must_stay_above_the_floor():
    assert gate.decide(per(T4_CFP=0.25, T1_CFP=-2.75), "T4 CFP")["adopt"]
    r = gate.decide(per(T4_CFP=3, T1_CFP=-3), "T4 CFP")
    assert not r["adopt"] and "lose 3 or more" in r["reason"] and r["net"] == 3                  # an exact -3 on another affected type blocks
    assert not gate.decide(per(T4_CFP=3, T1_CFP=-4, T2_CFP=1), "T4 CFP")["adopt"]
    assert gate.decide(per(T4_CFP=0.5, T1_CFP=-2, T2_CFP=-2, T3_CFP=-2), "T4 CFP")["adopt"]    # no pooling across types
    assert not gate.decide(per(T1_CFP=6), "T4 CFP")["adopt"]                                  # target not affected: never adopted
    assert not gate.decide({}, "T4 CFP")["adopt"]


def test_decide_compares_the_raw_net_not_the_rounded_one():
    per3 = _fractional_per_type(3, 0, 1)                                                           # net 1/3 = 0.333333 (6 decimals)
    assert per3["T4 CFP"]["net"] == 0.333333
    assert gate.decide(per3, "T4 CFP")["adopt"] and gate.decide(per3, "T4 CFP")["net"] == 0.333333
    assert not gate.decide(_fractional_per_type(3, 1, 1), "T4 CFP")["adopt"]                    # net exactly 0
    assert not gate.decide(_fractional_per_type(3, 2, 1), "T4 CFP")["adopt"]                    # net -1/3
    assert gate.decide(per(T4_CFP=5e-7), "T4 CFP")["adopt"]                                    # a tiny positive net is a gain
    assert not gate.decide(per(T4_CFP=5e-10), "T4 CFP")["adopt"]                               # below the float slack it is noise


def test_gate_one_adopts_on_a_gain_of_the_target(monkeypatch):
    q = [{"qid": "q1", "family": "T4", "modality": "CFP"}]
    monkeypatch.setattr(gate, "affected", lambda *a, **k: {"qids": ["q1"], "counts": {"T4 CFP": 1}, "by_type": {"T4 CFP": ["q1"]}})
    monkeypatch.setattr(gate, "paired_eval", lambda *a, **k: per(T4_CFP=0.25))
    r = gate.gate_one("old", "new", "T4 CFP", q, None)
    assert r["adopt"] and r["per_type"]["T4 CFP"]["net"] == 0.25 and r["samples"] == 4
    monkeypatch.setattr(gate, "paired_eval", lambda *a, **k: per(T4_CFP=0))
    assert not gate.gate_one("old", "new", "T4 CFP", q, None)["adopt"]
    monkeypatch.setattr(gate, "affected", lambda *a, **k: {"qids": [], "counts": {}, "by_type": {}})
    assert "does not alter what the 4B sees on any validation question" in gate.gate_one("old", "new", "T4 CFP", q, None)["reason"]


def test_the_optimizer_report_names_no_question_and_no_label():
    rep = gate.optimizer_report({"target": "T4", "adopt": False, "reason": "r", "per_type": {"T4": {"changed": 50, "n": 50, "samples": 4, "mean_old": 0.4, "mean_new": 0.44, "net": 2.0}}})
    assert rep["per_type"]["T4"] == {"changed": 50, "mean_old": 0.4, "mean_new": 0.44, "net": 2.0} and rep["adopted"] is False


def test_the_tool_a_change_logs():
    ct = gate.changed_tool
    assert ct({"kind": "generate", "name": "gen_T4_CFP_s5"}) == "gen_T4_CFP_s5" and ct({"kind": "code", "tool": "gen_T4_CFP_s5"}) == "gen_T4_CFP_s5"
    assert ct({"kind": "render", "tool": "cfp_glaucoma_workup"}) == ct({"kind": "description", "tool": "cfp_glaucoma_workup"}) == "cfp_glaucoma_workup"
    assert ct({"kind": "scope", "tool": "x"}) is None and ct({"kind": "delete", "tool": "x"}) is None


def test_stage_valset_accepts_a_gate_set_of_unique_qids_and_refuses_a_bad_one(tmp_path):
    src = tmp_path / "gate.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in gate_rows()))
    dst = gate.stage_valset(tmp_path / "data", src)
    assert dst.read_bytes() == src.read_bytes() and gate.stage_valset(tmp_path / "data", src) == dst            # idempotent
    src.write_text("".join(json.dumps(r) + "\n" for r in gate_rows(dup=True)))
    with pytest.raises(ValueError, match="unique qids"):
        gate.stage_valset(tmp_path / "data3", src)
    src.write_text("")
    with pytest.raises(ValueError):
        gate.stage_valset(tmp_path / "data4", src)


def test_the_sample_seed_is_reproducible_and_differs_by_step_question_and_sample():
    s = gate.sample_seed
    assert s(3, "q1", 2) == s(3, "q1", 2) and len({s(3, "q1", 2), s(4, "q1", 2), s(3, "q2", 2), s(3, "q1", 3), s(3, "q1", 2, seed=2)}) == 5 and 0 <= s(3, "q1", 2) < 2 ** 31

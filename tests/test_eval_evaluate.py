"""Unit tests of the evaluation driver (no GPU, no vLLM): jobs, request seeds, the prompt fingerprint and the summaries."""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest

from cotap.eval import evaluate as EV


def _q(i, **kw):
    return {"qid": f"q{i}", "image_id": f"img{i}", "path": "", "family": "T1", "modality": "CFP", "prompt": "p", "options": ["a", "b"], "gt_letters": ["A"], "multi": False,
            "reward_type": "single", "gt_text": "a", **kw}


def test_load_questions_keeps_the_first_of_a_qid(tmp_path):
    f1, f2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    f1.write_text("\n".join(json.dumps(_q(i)) for i in range(3)) + "\n")
    f2.write_text("\n".join(json.dumps(_q(i, prompt="other")) for i in range(2, 5)) + "\n")
    qs = EV.load_questions([str(f1), str(f2)], None)
    assert [q["qid"] for q in qs] == ["q0", "q1", "q2", "q3", "q4"] and qs[2]["prompt"] == "p"


def test_build_jobs_runs_every_question_n_times(tmp_path):
    f = tmp_path / "q.jsonl"
    f.write_text("\n".join(json.dumps(_q(i)) for i in range(5)) + "\n")
    qs, jobs = EV.build_jobs(Namespace(questions=[str(f)], n=3), None)
    assert len(qs) == 5 and len(jobs) == 5 * 3
    assert {(j[0]["qid"], j[1]) for j in jobs} == {(f"q{i}", k) for i in range(5) for k in range(3)}


def test_request_seed_depends_on_seed_question_episode_and_turn_only():
    assert EV._seed(3, "q005#2", 1) == EV._seed(3, "q005#2", 1)
    assert len({EV._seed(3, "q005#2", 1), EV._seed(4, "q005#2", 1), EV._seed(3, "q006#2", 1), EV._seed(3, "q005#1", 1), EV._seed(3, "q005#2", 2)}) == 5


def test_prompt_fingerprint_follows_messages_tools_and_tool_code():
    m, t = [{"role": "system", "content": "s"}], [{"function": {"name": "x", "description": "d"}}]
    f = EV._prompt_fingerprint(m, t, {})
    assert f == EV._prompt_fingerprint(m, t, None) and len(f) == 64
    assert EV._prompt_fingerprint(m, [{"function": {"name": "x", "description": "d2"}}], {}) != f
    assert EV._prompt_fingerprint([{"role": "system", "content": "s2"}], t, {}) != f
    assert EV._prompt_fingerprint(m, t, {"gen:g": "abc"}) != f
    assert EV._prompt_fingerprint(m, t, {"gen:g": "abc"}) == EV._prompt_fingerprint(m, t, {"gen:g": "abc"})


def _ep(qid, score, calls=1, bench=None, task=None, letters=("A",), kind="atomic", name="cfp_eyeq", source="finalize"):
    return {"qid": qid, "k": 0, "family": "T1", "modality": "CFP", "source_group": "pool", "bench": bench, "task": task, "strict_score": score,
            "strict_exact": float(score == 1.0), "lenient_score": score, "lenient_exact": float(score == 1.0), "answer_source": source, "strict_letters": list(letters),
            "lenient_letters": list(letters), "n_calls": calls, "n_skill_calls": 0, "n_turns": 2, "cost_s": 0.1, "final_prompt_used": False, "end_reason": "finalize",
            "tools_shown": ["cfp_eyeq", "finalize"], "turns": [{"turn": 1, "kind": kind, "name": name}], "image_id": f"i_{qid}", "sample_id": f"i_{qid}__{qid}", "answer": "A",
            "cache_hit": True}


def test_summarize_and_per_sample():
    eps = [_ep("q1", 1.0), _ep("q2", 0.0, source="text", letters=()), _ep("q3", 1.0, kind="skill", name="gen_T1_CFP_s1")]
    s = EV.summarize(eps, {})
    o = s["overall"]
    assert o["n_episodes"] == 3 and o["n_items"] == 3 and o["strict_exact"] == pytest.approx(2 / 3) and o["finalize_rate"] == pytest.approx(2 / 3)
    assert s["tools"]["cfp_eyeq"]["kind"] == "atomic" and s["tools"]["gen_T1_CFP_s1"]["kind"] == "generated"
    assert s["by_family"]["T1"]["n_episodes"] == 3 and s["cache_miss"] == 0
    rows = EV.per_sample(eps)
    assert [r["qid"] for r in rows] == ["q1", "q2", "q3"] and rows[0]["hit"] == 1.0 and rows[1]["score"] == 0.0


def test_fb_f1_is_class_balanced():
    opts = {"x", "y"}
    rows = [({"x"}, {"x"}, opts), ({"x"}, {"y"}, opts), ({"y"}, {"y"}, opts)]
    # class x: sensitivity 1/2, specificity 1 -> 2/3; class y: sensitivity 1, specificity 1/2 -> 2/3
    assert EV.fb_f1(rows) == pytest.approx(2 / 3)
    assert EV.fb_f1([]) is None


def test_render_md_lists_slices_and_tools():
    eps = [_ep("q1", 1.0), _ep("q2", 0.0)]
    res = {"lib": "L", "summary": EV.summarize(eps, {})}
    md = EV.render_md(res, "# head")
    assert md.startswith("# head") and "library `L`" in md and "| ALL |" in md and "| cfp_eyeq | atomic |" in md


def test_the_driver_reads_no_environment_variables():
    assert "os.environ.get" not in Path(EV.__file__).read_text()

"""The policy side's pilot instructions (cotap/optim/communication.py): the system prompt, the program's checks, the per-question and per-step budgets and the trim, the protocol with a
scripted LLM.  CPU only."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import pytest

from cotap.optim import communication as C
from cotap.optim import ledger as L
from tests.test_optim_communication import BATCH, ROLLOUTS, Mock, hop, lines, led, r1, resp, world

PILOT = {"per_q": 4, "per_step": 48}
STEP = 3


def with_uids(lv):
    """the synthetic world's records carry no uid / session_id (the training records do): number the answers of each question like the agent loop (uid per question, session = position)."""
    for st in lv.steps.values():
        for qid, es in st.E.items():
            for k, e in enumerate(es):
                e.setdefault("uid", "u" + re.sub(r"\W", "", qid))
                e.setdefault("session_id", k)
    return lv


def pilot_ctx(lv):
    return C.Ctx(with_uids(lv), STEP, PILOT)


def find_cases(lv):
    """-> (right_only, judge_ok, judge_notool, mixed): question numbers n and, for the judge cases, the j of a wrong answer WITH a tool output / a wrong answer WITHOUT any tool call."""
    st = lv.steps[STEP]
    out: Dict[str, Any] = {}
    for n, qid in enumerate(st.qids, 1):
        es = lv.ordered(STEP, qid)
        for j, e in enumerate(es, 1):
            if e["strict_exact"]:
                out.setdefault("right", (n, j))
                continue
            real = any(C.obs_real_flags(e))
            out.setdefault("wrong_tool" if real else "wrong_notool", (n, j))
    return out


def pop(i, op, n, k=2, j=None, tools=("pdr",), hint="Look at the cascade category first and compare it with the lesion counts.", ty=None, lv=None, **over):
    d = {"q": n, "k": k, "tools": list(tools), "hint": hint}
    if j is not None:
        d["from_rollout"] = j
    op_ = {"id": i, "type": ty, "op": op, "problem": f"problem of {i} with enough words", "evidence": f"evidence of {i}: 7/8 wrong, numbers 0.52", "details": d}
    op_.update(over)
    return op_


def typed(lv, n):
    return lv.steps[STEP].E[lv.steps[STEP].qids[n - 1]][0]["family"] + " " + lv.steps[STEP].E[lv.steps[STEP].qids[n - 1]][0]["modality"]


def good_ops(lv):
    """a valid explore + route + judge instruction on questions of THIS world (tools: a tool called this step on the type)."""
    c = pilot_ctx(lv)
    cases = find_cases(lv)
    nj, j = cases["wrong_tool"]
    ty = typed(lv, nj)
    tool = sorted(t for t in c.called if t in c.off_type[ty])[0]
    return c, nj, j, ty, tool


def test_the_pilot_prompt_describes_only_what_each_operator_does():
    for side in ("model",):
        t = C.system_prompt(side, BATCH, ROLLOUTS, PILOT)
        assert "PILOT INSTRUCTION" in t and "HINT RULES. A hint is at most 400 characters" in t
        assert "add up to at most 4" in t and "at most 48" in t
        # the three operators: what they do ; no when-to-use / usage hints
        assert "explore: steer the 4B toward a suitable tool it rarely uses" in t
        assert "route: change which tools the 4B calls, in what order, and when it stops and answers" in t
        assert "judge: keep the tool calls and change the judgement made from their evidence" in t
        for forbidden in ("use it when", "when to use", "should be used", "if the answers", "typical", "good for"):
            assert forbidden not in t.lower()
        # the conflict rules
        assert "(a) Every tool in an instruction's \"tools\" must appear in this step's answers" in t
        assert "(b) Deleting or hiding a tool that the model side's pilot instructions use this step (an instruction lists it) is postponed one step." in t
        assert "and the gate (harness changes) and the scores of the answers decide later" in t
        assert "a pilot instruction makes the 4B generate extra answers to its question with your hint in view" in t
        assert "left out of the 4B's input" in t                                              # the mechanism: the update is computed without the hint
        assert not re.search(r"\bnotes?\b", t), re.findall(r".{30}\bnotes?\b.{30}", t)         # the prompt speaks of instructions and hints only
    assert C.system_prompt("model", 3, 4, {"per_q": 2, "per_step": 6}).count("add up to at most 2") == 1


def test_pilot_budgets_in_the_prompt_follow_the_config():
    t = C.system_prompt("model", BATCH, ROLLOUTS, {"per_q": 3, "per_step": 24})
    assert "add up to at most 3, and all k of a step to at most 24" in t


def test_a_valid_instruction_of_each_operator_passes(led):
    c, n, j, ty, tool = good_ops(led)
    nr, _jr = find_cases(led)["right"]
    assert C.check_op(c, "model", pop("M1", "explore", n, ty=ty, tools=(tool,))) == []
    assert C.check_op(c, "model", pop("M2", "route", n, ty=ty, tools=(tool,))) == []
    assert C.check_op(c, "model", pop("M3", "judge", n, j=j, ty=ty, tools=(tool,))) == []
    assert C.check_op(c, "harness", hop("H1", "describe")) == []                    # the harness side is checked by the verbatim check_op


def test_the_checks_name_every_violation(led):
    c, n, j, ty, tool = good_ops(led)
    cases = find_cases(led)
    nr, jr = cases["right"]
    ok = lambda **kw: C.check_op(c, "model", pop("M1", kw.pop("op", "route"), kw.pop("n", n), ty=kw.pop("ty", ty), tools=kw.pop("tools", (tool,)), **kw))         # noqa: E731
    assert any("details.q" in e and "1..48" in e for e in ok(n=99))                                 # a question of another step / out of range
    assert any("details.q must be the integer" in e for e in ok(n="Q3"))
    assert any("k must be an integer 1..4" in e for e in ok(k=5)) and any("k must be an integer 1..4" in e for e in ok(k=0)) and any("k must be an integer" in e for e in ok(k=True))
    assert any("k must be an integer" in e for e in ok(k="2"))
    assert any("hint must be 1..400" in e for e in ok(hint="x" * 401)) and any("hint must be 1..400" in e for e in ok(hint=""))
    assert any("question numbers or state an answer" in e for e in ok(hint="Compare with Q7 and choose the correct answer is B."))
    assert any("details.tools" in e for e in ok(op="explore", tools=("uwf_vessel_segmentation_zz",)))                 # an unknown tool name
    assert any("only judge takes" in e for e in ok(op="explore", j=3)) and any("only judge takes" in e for e in ok(j=1))
    assert any("judge needs details.from_rollout" in e for e in ok(op="judge"))
    assert any("details.tools" in e or "rule (a)" in e or "RIGHT answer" in e for e in C.check_op(c, "model", pop("M1", "judge", nr, j=jr, ty=typed(led, nr), tools=(tool,))))
    assert any("type is" in e for e in ok(ty="T7 CFP" if ty != "T7 CFP" else "T1 CFP"))              # the type is the question's type
    assert any("is not a type of this step" in e for e in ok(ty="T9 CFP"))
    assert any("details.tools must be a non-empty list" in e for e in ok(tools=()))
    bad_j = ok(op="judge", j=99)
    assert any("judge needs details.from_rollout" in e for e in bad_j)


def test_a_judge_must_cite_a_wrong_answer_that_called_a_tool(led):
    c, n, j, ty, tool = good_ops(led)
    cases = find_cases(led)
    # a RIGHT answer
    nr, jr = cases["right"]
    er = C.check_op(c, "model", pop("M1", "judge", nr, j=jr, ty=typed(led, nr), tools=(sorted(t for t in c.called if t in c.off_type[typed(led, nr)])[0],)))
    assert any("is a RIGHT answer" in e for e in er)
    # a wrong answer with no executed tool
    if "wrong_notool" in cases:
        nn, jn = cases["wrong_notool"]
        t2 = typed(led, nn)
        er = C.check_op(c, "model", pop("M1", "judge", nn, j=jn, ty=t2, tools=(sorted(t for t in c.called if t in c.off_type[t2])[0],)))
        assert any("called no tool" in e for e in er)
    else:                                                                                  # (the synthetic world always has a wrong answer without a tool; keep the test honest if it ever stops)
        pytest.skip("the world has no wrong answer without a tool")


def test_budget_errors_and_the_deterministic_trim(led):
    c, n, j, ty, tool = good_ops(led)
    c2 = C.Ctx(led, STEP, {"per_q": 4, "per_step": 6})
    ops = [pop("M1", "route", n, k=3, ty=ty), pop("M2", "explore", n, k=2, ty=ty)]
    er = C.pilot_budget_errors(c, ops)
    assert len(er) == 1 and er[0].startswith("cap:") and f"Q{n}" in er[0] and "at most 4 pilot answers per question" in er[0]
    assert C.pilot_budget_errors(c, [ops[0], dict(ops[1], details=dict(ops[1]["details"], k=1))]) == []                # 3 + 1 = 4 is fine
    many = [pop(f"M{i}", "route", i, k=4, ty=None) for i in range(1, 14)]                                                 # 13 questions x 4 = 52 > 48
    assert any("all k of the step add up to 52" in e and e.startswith("cap:") for e in C.pilot_budget_errors(c, many))
    assert C.pilot_budget_errors(c2, [pop("M1", "route", 1, k=4), pop("M2", "route", 2, k=4)])[0].startswith("cap:") is True
    kept, log = C.pilot_trim([pop("M1", "route", n, k=3), pop("M2", "explore", n, k=2), pop("M3", "route", n + 1, k=2)], 4, 5)
    assert [(o["id"], o["details"]["k"]) for o in kept] == [("M1", 3), ("M2", 1), ("M3", 1)]            # question budget (3 + 1), then the step budget (5)
    assert [(l["id"], l["k_asked"], l["k_kept"]) for l in log] == [("M2", 2, 1), ("M3", 2, 1)]
    assert kept[0]["details"]["k"] == 3 and kept[1] is not None and [o["id"] for o in C.pilot_trim([pop("M1", "route", 1, k=4), pop("M2", "route", 1, k=1)], 4, 48)[0]] == ["M1"]     # k' = 0 drops the instruction
    assert [o["details"]["k"] for o in C.pilot_trim([pop("M1", "route", n, k=3)], 4, 48)[0]] == [3] and C.pilot_trim([], 4, 48) == ([], [])


def test_the_protocol_runs_pilot_instructions_end_to_end_with_retry_and_budgets(led, tmp_path):
    c, n, j, ty, tool = good_ops(led)
    m_ops = [pop("M1", "explore", n, k=2, ty=ty, tools=(tool,)), pop("M2", "judge", n, k=2, j=j, ty=ty, tools=(tool,)), pop("M3", "route", n, k=1, ty=ty, tools=(tool,))]       # 2 + 2 + 1 = 5 on one question
    seen_m: List[str] = []

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if side == "model" and "ROUND 1 of 2" in user:
            seen_m.append(user)
            return r1(m_ops)                                                              # over the per-question budget, also after the retry: the program trims
        if "ROUND 2 of 2" in user:
            if side == "harness":
                return json.dumps({"responses": [resp("M1"), resp("M2"), resp("M3")], "final_operations": [hop("H1", "describe")], "open_disagreements": []})
            return json.dumps({"responses": [resp("H1")], "final_operations": m_ops, "open_disagreements": []})
        return r1([hop("H1", "describe")])
    mock = Mock(script)
    comm = C.Communication(led, tmp_path / "comm", mock, 48, 8, PILOT)
    st = comm.joint(STEP, "v0001")
    sys_prompt = [cl for cl in mock.calls if cl["side"] == "model"][0]["system"]
    assert sys_prompt == C.system_prompt("model", BATCH, ROLLOUTS, PILOT)
    assert any(cl["user"].startswith("YOUR PREVIOUS REPLY WAS INVALID") and "cap: the k of the instructions on Q" in cl["user"] for cl in mock.calls if cl["side"] == "model")      # the retry names the budget
    ps = comm.pilots(st, STEP)
    assert sum(p["k"] for p in ps) == 4 and [l["id"] for l in comm.pilot_trim_log] == ["M3"] and comm.pilot_trim_log[0]["k_kept"] == 0 and {p["id"] for p in ps} == {"M1", "M2"}
    pj = next(p for p in ps if p["op"] == "judge")
    es = led.ordered(STEP, led.steps[STEP].qids[n - 1])
    assert pj["from_rollout"] == j and pj["source"] == {"uid": str(es[j - 1]["uid"]), "session_id": int(es[j - 1]["session_id"])} and pj["qid"] == led.steps[STEP].qids[n - 1]
    assert next(p for p in ps if p["op"] == "explore")["source"] is None and pj["hint"] == m_ops[1]["details"]["hint"] and pj["tools"] == [tool]
    assert all(o["executes_this_step"] for o in st["joint"]["model"])
    assert comm.taught(comm.model_ops(st), STEP) == C.tools_by_type(C.Ctx(led, STEP, PILOT), comm.model_ops(st))          # conflict rule (b) input still works with instructions


def test_an_invalid_reply_goes_through_the_existing_retry(led, tmp_path):
    c, n, j, ty, tool = good_ops(led)
    bad = pop("M1", "judge", n, k=1, ty=ty, tools=(tool,))                              # no from_rollout
    good = pop("M1", "judge", n, k=1, j=j, ty=ty, tools=(tool,))

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if side == "model" and "ROUND 1 of 2" in user:
            return r1([good if mock.retry else bad])
        if "ROUND 2 of 2" in user:
            return json.dumps({"responses": [resp("M1")] if side == "harness" else [], "final_operations": [good] if side == "model" else [], "open_disagreements": []})
        return r1([])
    mock = Mock(script)
    st = C.run_joint(led, STEP, "v0001", tmp_path / "o", mock, BATCH, ROLLOUTS, PILOT)
    retry = [cl for cl in mock.calls if cl["side"] == "model" and cl["user"].startswith("YOUR PREVIOUS REPLY WAS INVALID")]
    assert retry and "judge needs details.from_rollout" in retry[0]["user"]
    assert st["round1"]["model"]["operations"][0]["details"]["from_rollout"] == j and not st["failures"]


def test_d2_an_over_budget_reply_gets_one_more_correction_request_after_the_retry_then_the_program_trims(led, tmp_path):
    c, n, j, ty, tool = good_ops(led)
    over = [pop("M1", "route", n, k=3, ty=ty, tools=(tool,)), pop("M2", "explore", n, k=2, ty=ty, tools=(tool,))]           # 5 on one question
    fixed = [pop("M1", "route", n, k=3, ty=ty, tools=(tool,)), pop("M2", "explore", n, k=1, ty=ty, tools=(tool,))]

    def run_with(fix_at):
        n_r1 = []

        def script(side, user, k, mock):
            if "STEP DONE" in user:
                return lines()
            if side == "model" and "ROUND 1 of 2" in user:
                n_r1.append(user)
                return r1(fixed if len(n_r1) >= fix_at else over)
            if "ROUND 2 of 2" in user:
                if side == "harness":
                    return json.dumps({"responses": [resp("M1"), resp("M2")], "final_operations": [], "open_disagreements": []})
                return json.dumps({"responses": [], "final_operations": over if fix_at > 3 else fixed, "open_disagreements": []})
            return r1([])
        mock = Mock(script)
        comm = C.Communication(led, tmp_path / f"c{fix_at}", mock, 48, 8, PILOT)
        st = comm.joint(STEP, "v0001")
        return mock, comm, st, n_r1

    mock, comm, st, n_r1 = run_with(3)                                                           # fixed on the THIRD request: accepted, nothing trimmed
    assert len(n_r1) == 3 and [p["k"] for p in comm.pilots(st, STEP)] == [3, 1] and comm.pilot_trim_log == []
    assert [cl["tag"].split("_", 1)[1] for cl in mock.calls if cl["side"] == "model"][:3] == ["model_r1_t1", "model_r1_t1_retry", "model_r1_t1_retry2"]
    mock, comm, st, n_r1 = run_with(99)                                                          # never fixed: exactly 3 requests in round 1, then the trim in list order, logged
    assert len(n_r1) == 3
    assert [(p["id"], p["k"]) for p in comm.pilots(st, STEP)] == [("M1", 3), ("M2", 1)] and comm.pilot_trim_log == [{"id": "M2", "q": n, "k_asked": 2, "k_kept": 1}]


def test_the_ledger_reads_the_stored_tool_outputs_and_reports_no_reader_opinion(world, tmp_path):
    """the evidence map holds the stored output text of a tool on a question; the ledger prints it for an uncalled tool and says that no reader opinion is available"""
    from cotap.optim import ledger as L

    src = [json.loads(l) for l in open(world["evidence"])]
    run = world["run"]
    lv = L.Ledger(lambda s: world["rows"][(s - 1) * world["batch"]: s * world["batch"]], lambda s: None, str(world["evidence"]), run / "train" / "trajectories", L.CardLines())
    lv.load_history(3)
    qid, tool = src[0]["qid"], src[0]["tool"]
    assert lv.evidence[(qid, tool)]["output"] == src[0]["output"]
    for s_ in (1, 2, 3):
        if qid in lv.steps[s_].qids:
            out = lv.q_tool_output(s_, f"Q{lv.steps[s_].qids.index(qid) + 1}", tool)
            assert "reader opinion: not available for this tool on this question." in out
    for ty in lv.types(3):
        lv.q_uncalled(3, ty)                                                                       # no exception

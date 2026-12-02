"""Pilot expansion (cotap/optim/pilot.py ``plan_expansion`` / ``generate_pilots``): an instruction's hint is applied to more answers of the same type, in the ledger order, within the caps;
and the one factual sentence about it in the optimizers' system prompt.  CPU only: character tokens and a toy environment."""
from __future__ import annotations

import json
from typing import Dict, Optional, Sequence, Tuple

import pytest

torch = pytest.importorskip("torch")

from cotap.optim import communication as C  # noqa: E402
from cotap.optim import pilot as P  # noqa: E402
from cotap.train import rollout_access as RA  # noqa: E402
from tests.optim_toys import LIM, PAD, Env2, FakeStoreTQ, FakeStream, FakeTok, Gen, Stream2, TKit, call, finalize, instr, question, rollout_from_record  # noqa: E402

HINT = "HINTTXT use the grade tool then compare"

@pytest.fixture(autouse=True)
def _clean():
    P.clear()
    P._LAST.clear()
    yield
    P.clear()
    P._LAST.clear()


def roll(kit, qid: str, j: int, letter: str, tool: Optional[str], ty: Tuple[str, str]) -> RA.Rollout:
    """one normal answer: [call tool] -> observation -> finalize letter (tool None: finalize only); family / modality = ``ty``."""
    env = Env2()
    env.reset(kit.questions[qid])
    prompt = [ord(c) for c in "SYS|"] + [PAD] * 3 + [ord(c) for c in f"|QUESTION {qid}"]
    texts = ([call(tool)] if tool else []) + [finalize(letter)]
    resp, mask, gen_tokens, obs_names = [], [], [], []
    for k, t in enumerate(texts):
        g = [ord(c) for c in t]
        resp += g
        mask += [1] * len(g)
        gen_tokens.append(len(g))
        obs, done = env.step_text(t)
        if done:
            break
        add = FakeStream().append_obs(None, obs, env.obs_role)
        resp += add
        mask += [0] * len(add)
        obs_names.append([x["name"] for x in env.turns if x["turn"] == k + 1])
    r = RA.Rollout(uid=f"u{qid}", session_id=j, qid=qid, strict_score=env.scores()["strict_score"], family=ty[0], modality=ty[1], image_path=f"/x/{qid}.png", key=f"u{qid}_{j}_0", prompt_ids=prompt,
                   response_ids=resp, response_mask=mask, rollout_log_probs=[-1.0] * len(resp), obs_names=obs_names, gen_tokens=gen_tokens)
    return RA.attach_segments(r)


T4, T2, T4O = ("T4", "CFP"), ("T2", "CFP"), ("T4", "OCT")


def world(spec: Dict[str, Tuple[Tuple[str, str], Sequence[Tuple[str, Optional[str]]]]]):
    """spec: qid -> (type, [(letter, tool), ...] one per answer, session ids 0..)  -> kit, rollouts (replayed)."""
    kit = TKit("x", FakeTok(), Stream2(), {q: question(q) for q in spec}, env_factory=Env2, workers=4)
    rolls = [roll(kit, q, j, letter, tool, ty) for q, (ty, answers) in spec.items() for j, (letter, tool) in enumerate(answers)]
    kit.replay_all(rolls)
    assert all(r.ok for r in rolls), [r.replay_info for r in rolls if not r.ok]
    return kit, rolls


def ids(jobs):
    return [(ins["id"], i, src.qid, src.session_id) for ins, i, src in jobs]


def same_type_world(n=4):
    return world({f"q{i}": (T4, [("C", "tA")] * 3) for i in range(n)} | {"q9": (T2, [("C", "tA")] * 3)})


# ================================================================================================ the order of the questions
def test_question_order_is_the_ledger_order_with_the_rest_sorted_and_names_its_source():
    _kit, rolls = same_type_world(3)
    assert P.question_order(rolls, ["q2", "q0", "q1", "q9"]) == (["q2", "q0", "q1", "q9"], "ledger")
    assert P.question_order(rolls, ["q2", "nope", "q2"]) == (["q2", "q0", "q1", "q9"], "ledger")                    # unknown ids are ignored, duplicates once, the rest sorted by id
    assert P.question_order(rolls, None) == (["q0", "q1", "q2", "q9"], "sorted_qid")


# ================================================================================================ explore / route targets
@pytest.mark.parametrize("op", ["explore", "route"])
def test_explore_and_route_expand_to_every_other_question_of_the_type_in_ledger_order(op):
    kit, rolls = same_type_world(4)
    ins = [instr(op, "q0", k=2)]
    base, _d = P.plan_jobs(rolls, ins)
    jobs, info = P.plan_expansion(rolls, ins, base, ["q3", "q1", "q0", "q2", "q9"])
    assert ids(jobs) == [("M1", 2, "q3", 0), ("M1", 3, "q1", 0), ("M1", 4, "q2", 0)]                                    # not q0 (its own), not q9 (another type); ledger order; index continues k; first usable answer
    assert info["order_source"] == "ledger" and info["planned"] == 3 and info["per_instruction"] == {"M1": {"targets": 3, "planned": 3}} and info["step_cap_reached"] is False
    jobs2, info2 = P.plan_expansion(rolls, ins, base, None)
    assert [j[2].qid for j in jobs2] == ["q1", "q2", "q3"] and info2["order_source"] == "sorted_qid"


def test_a_question_without_a_usable_normal_answer_is_not_a_target():
    kit, rolls = same_type_world(3)
    for r in rolls:
        if r.qid == "q1":
            r.replay_info = {"ok": False}                                                                          # the replay disagreed with every answer of q1
    ins = [instr("route", "q0", k=1)]
    base, _ = P.plan_jobs(rolls, ins)
    jobs, _ = P.plan_expansion(rolls, ins, base, ["q0", "q1", "q2"])
    assert ids(jobs) == [("M1", 1, "q2", 0)]


def test_an_instruction_dropped_as_a_whole_is_not_expanded():
    kit, rolls = same_type_world(3)
    ins = [instr("explore", "q77", k=2, iid="M1"), instr("judge", "q0", k=1, j=1, source={"uid": "nobody", "session_id": 9}, iid="M2")]
    base, drops = P.plan_jobs(rolls, ins)
    jobs, info = P.plan_expansion(rolls, ins, base)
    assert base == [] and len(drops) == 2 and jobs == [] and info["per_instruction"] == {}


# ================================================================================================ judge targets
def judge_world():
    """q0: all wrong, calls tA (the instruction's question); q1: right, wrong with tZ, wrong with tA, wrong with tA (-> session 2); q2: all right; q3: wrong but called no tool; q4: another type, wrong with tA."""
    return world({"q0": (T4, [("C", "tA")] * 3), "q1": (T4, [("B", "tA"), ("C", "tZ"), ("C", "tA"), ("C", "tA")]), "q2": (T4, [("B", "tA")] * 3), "q3": (T4, [("C", None)] * 3),
                  "q4": (T2, [("C", "tA")] * 3), "q5": (T4, [("C", "tZ")] * 3)})


def test_judge_expansion_takes_the_first_wrong_answer_that_called_a_named_tool_with_a_replayable_output():
    kit, rolls = judge_world()
    ins = [instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 0}) | {"tools": ["tA"]}]
    base, drops = P.plan_jobs(rolls, ins)
    assert drops == [] and ids(base) == [("M1", 0, "q0", 0)]
    jobs, info = P.plan_expansion(rolls, ins, base, ["q0", "q1", "q2", "q3", "q4", "q5"])
    # q0: the first wrong answer that is not the cited one (session 1); q1: session 2 (0 is right, 1 called tZ); q2 all right; q3 no tool; q4 another type; q5 called only tZ
    assert ids(jobs) == [("M1", 1, "q0", 1), ("M1", 2, "q1", 2)] and info["per_instruction"]["M1"]["targets"] == 2
    for ins_, _i, src in jobs:
        assert src.strict_score == 0.0 and "tA" in P.called_tools(src) and P.replayable_tool_output(src)
    # the tools of the instruction decide: tZ instead of tA
    ins2 = [dict(ins[0], tools=["tZ"])]
    base2, _ = P.plan_jobs(rolls, ins2)
    jobs2, _ = P.plan_expansion(rolls, ins2, base2, ["q0", "q1", "q2", "q3", "q4", "q5"])
    assert ids(jobs2) == [("M1", 1, "q1", 1), ("M1", 2, "q5", 0)]


def test_judge_expansion_needs_a_replayable_tool_output():
    kit, rolls = judge_world()
    ins = [instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 0}) | {"tools": ["tA"]}]
    base, _ = P.plan_jobs(rolls, ins)
    for r in rolls:
        if r.qid == "q1" and r.session_id == 2:
            for sg in r.obs_segs():
                sg.tokens_match = False                                                                            # the replay did not reproduce the stored tool output of that answer
    jobs, _ = P.plan_expansion(rolls, ins, base, ["q0", "q1"])
    assert ids(jobs) == [("M1", 1, "q0", 1), ("M1", 2, "q1", 3)]                                                      # the next eligible wrong answer of q1


def test_called_tools_counts_only_executed_tools_when_the_record_says_so():
    kit, rolls = judge_world()
    r = next(x for x in rolls if x.qid == "q1" and x.session_id == 2)
    assert P.called_tools(r) == {"tA"}
    r.obs_real = [False]                                                                                           # an observation that only answered an invalid call
    assert P.called_tools(r) == set()


def test_a_rejected_call_in_a_parallel_turn_is_not_a_called_tool():
    """one observation holds tA (executed) and tB (rejected): the observation-level flag is true, the per-call view says only tA ran"""
    rec = {"uid": "u", "session_id": 0, "qid": "q", "strict_score": 0.0, "family": "T4", "modality": "CFP", "gen_tokens": [10, 10],
           "turns": [{"turn": 1, "name": "tA", "kind": "atomic"}, {"turn": 1, "name": "tB", "kind": "skipped"}, {"turn": 2, "name": "finalize", "kind": "finalize"}]}
    r = rollout_from_record(rec)
    assert r.obs_real == [True] and r.exec_names == [["tA"]] and P.called_tools(r) == {"tA"}
    kit, rolls = judge_world()
    for x in rolls:
        if x.qid == "q1" and x.session_id == 2:
            x.obs_names, x.obs_real, x.exec_names = [["tA", "tB"]], [True], [["tA"]]                               # tB was rejected in that turn
    ins_b = [instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 0}) | {"tools": ["tB"]}]
    base, _ = P.plan_jobs(rolls, ins_b)                                                                           # (q0's cited answer is a base source regardless of the tools)
    jobs, _ = P.plan_expansion(rolls, ins_b, base, ["q0", "q1"])
    assert [(j[2].qid, j[2].session_id) for j in jobs] == []                                                       # naming only tB selects nothing: q1 session 2 did not execute it
    ins_a = [dict(ins_b[0], tools=["tB", "tA"])]
    base, _ = P.plan_jobs(rolls, ins_a)
    jobs, _ = P.plan_expansion(rolls, ins_a, base, ["q0", "q1"])
    assert [(j[2].qid, j[2].session_id) for j in jobs] == [("q0", 1), ("q1", 2)]                                   # naming tA (the executed one) selects it


# ================================================================================================ allocation: round robin, caps
def cap_world():
    return world({f"q{i}": (T4, [("C", "tA")] * 8) for i in range(4)})


def test_round_robin_over_the_instructions_and_the_per_step_cap():
    kit, rolls = cap_world()
    ins = [instr("explore", "q0", k=4, iid="M1"), instr("route", "q1", k=4, iid="M2")]
    base, _ = P.plan_jobs(rolls, ins)
    order = ["q0", "q1", "q2", "q3"]
    # q0 and q1 hold 4 pilot answers each: the per-question cap skips them; M1's first target is q2, M2's q2 too, then q3 for M1, q3 for M2
    jobs, info = P.plan_expansion(rolls, ins, base, order, per_question=4, per_step=100)
    assert ids(jobs) == [("M1", 4, "q2", 0), ("M2", 4, "q2", 0), ("M1", 5, "q3", 0), ("M2", 5, "q3", 0)] and info["skipped_question_at_cap"] == 2 and info["step_cap_reached"] is False
    jobs, info = P.plan_expansion(rolls, ins, base, order, per_question=4, per_step=10)                              # 8 base + 2 left
    assert ids(jobs) == [("M1", 4, "q2", 0), ("M2", 4, "q2", 0)] and info["step_cap_reached"] is True
    jobs, _ = P.plan_expansion(rolls, ins, base, order, per_question=4, per_step=11)
    assert ids(jobs) == [("M1", 4, "q2", 0), ("M2", 4, "q2", 0), ("M1", 5, "q3", 0)]
    jobs, _ = P.plan_expansion(rolls, ins, base, order, per_question=4, per_step=8)                                  # the base jobs fill the step: no expansion
    assert jobs == []


def test_the_per_question_cap_counts_base_and_expansion_answers_together():
    kit, rolls = cap_world()
    ins = [instr("explore", "q0", k=2, iid="M1"), instr("route", "q1", k=2, iid="M2"), instr("explore", "q2", k=2, iid="M3")]
    base, _ = P.plan_jobs(rolls, ins)
    jobs, _ = P.plan_expansion(rolls, ins, base, ["q0", "q1", "q2", "q3"], per_question=4, per_step=48)
    per_q: Dict[str, int] = {}
    for _i, _n, src in base + jobs:
        per_q[src.qid] = per_q.get(src.qid, 0) + 1
    assert max(per_q.values()) <= 4 and per_q == {"q0": 4, "q1": 4, "q2": 4, "q3": 3}                                 # q3 gets one from each instruction; the others 2 base + 2 expansion
    assert len({(j[0]["id"], j[2].qid) for j in jobs}) == len(jobs)                                                  # at most one expansion per (instruction, question)


def test_judge_instructions_fill_the_per_step_budget_in_round_robin_with_explore():
    kit, rolls = judge_world()
    ins = [instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 0}, iid="M1") | {"tools": ["tA"]}, instr("explore", "q2", k=1, iid="M2")]
    base, _ = P.plan_jobs(rolls, ins)
    jobs, _ = P.plan_expansion(rolls, ins, base, ["q0", "q1", "q2", "q3", "q4", "q5"], per_step=4)                      # 2 base + 2 left: one each in the first round
    assert ids(jobs) == [("M1", 1, "q0", 1), ("M2", 1, "q0", 0)]


# ================================================================================================ the stage: samples, tags, injection, statistics
def run_stage(kit, rolls, ins, gen=None, order=None, **kw):
    samples, drops, st = P.generate_pilots(kit, rolls, ins, gen or Gen(letter="B"), LIM, expand=True, qid_order=order, **kw)
    tq = FakeStoreTQ(rolls)
    pid, nkeys, ntags = RA.step_keys(None, 7, "train", tq)
    keys, tags, ok, failed = P.inject(samples, step=7, partition_id=pid, tq=tq, to_tensordict=lambda rows: rows, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)))
    return tq, samples, drops, st, keys, tags, ok, failed


def test_expanded_pilots_join_their_questions_group_with_tags_and_the_template_of_that_question():
    kit, rolls = world({"q0": (T4, [("C", "tA")] * 8), "q1": (T4, [("C", "tA")] * 8), "q2": (T4, [("C", "tA")] * 8)})
    tq, samples, drops, st, keys, tags, ok, failed = run_stage(kit, rolls, [instr("route", "q0", k=2)], order=["q2", "q0", "q1"])
    assert failed == [] and drops == [] and st["jobs_base"] == 2 and st["jobs_expanded"] == 2 and st["jobs"] == 4
    assert [(s.qid, s.expanded, s.index) for s in samples] == [("q0", False, 0), ("q0", False, 1), ("q2", True, 2), ("q1", True, 3)]
    assert keys == ["uq0_8_0", "uq0_9_0", "uq2_8_0", "uq1_8_0"]                                                       # the question's uid, its next free session id
    for s, key, tag in zip(ok, keys, tags):
        assert s.target_qid == s.qid and s.instruction == "M1" and s.source == {"uid": s.uid, "session_id": 0}
        assert s.template_key == f"{s.uid}_0_0" and tq.rows[key]["uid"] == s.uid and tq.rows[key]["extra_info"] == {"qid": s.qid}        # the template row is a normal answer of the TARGET question
        assert tag["pilot"] == 1 and tag["pilot_instruction"] == "M1" and tag["pilot_expanded"] == int(s.expanded) and tag["pilot_target_qid"] == s.qid and tag["global_steps"] == 7
        assert int(tq.rows[key]["session_id"]) == s.session_id and tq.rows[key]["prompts"].tolist() == s.prompt_ids
    # the hint was in view of every generated start, and none of it is in a sample
    assert all("HINTTXT" not in "".join(chr(t) for t in s.prompt_ids + s.response_ids) for s in samples)


def test_an_expanded_judge_pilot_continues_the_targets_own_wrong_answer():
    kit, rolls = judge_world()
    ins = [instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 0}) | {"tools": ["tA"]}]
    tq, samples, drops, st, keys, tags, ok, failed = run_stage(kit, rolls, ins, order=["q0", "q1", "q2", "q3", "q4", "q5"])
    assert failed == [] and [(s.qid, s.expanded, s.source["session_id"]) for s in samples] == [("q0", False, 0), ("q0", True, 1), ("q1", True, 2)]
    exp = ok[2]
    src = next(r for r in rolls if r.qid == "q1" and r.session_id == 2)
    n = src.obs_segs()[MOd_last(src)].end
    assert exp.template_key == src.key and exp.response_ids[:n] == src.response_ids[:n] and exp.response_mask[:n] == [0] * n and all(m == 1 for m in exp.response_mask[n:]) and exp.cut == src.prompt_len + n
    assert keys == ["uq0_3_0", "uq0_4_0", "uq1_4_0"] and tags[2]["pilot_expanded"] == 1 and tags[2]["pilot_target_qid"] == "q1"


def MOd_last(r):
    from cotap.optim import policy_io as MO

    return MO.last_tool_obs_index(r)


def test_a_failed_expanded_pilot_is_reported_with_its_tags_and_costs_no_base_pilot():
    kit, rolls = same_type_world(3)

    class Flaky(Gen):
        def __call__(self, ids_, image, sampling):
            if "QUESTION q2" in "".join(chr(t) for t in ids_ if t != PAD):
                raise RuntimeError("server hiccup")
            return super().__call__(ids_, image, sampling)
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=1)], Flaky(letter="B"), LIM, expand=True, qid_order=["q0", "q1", "q2"], workers=1)
    assert [(s.qid, s.expanded) for s in samples] == [("q0", False), ("q1", True)]
    assert len(drops) == 1 and drops[0]["expanded"] is True and drops[0]["target_qid"] == "q2" and drops[0]["id"] == "M1" and "server hiccup" in drops[0]["reason"]


def test_expansion_is_off_by_default_and_on_with_the_flag():
    kit, rolls = same_type_world(3)
    ins = [instr("route", "q0", k=1)]
    s_def, _d, st_def = P.generate_pilots(kit, rolls, ins, Gen(), LIM)                                            # default arguments: base jobs only
    assert len(s_def) == 1 and st_def["jobs_expanded"] == 0 and st_def["expansion"] == {"enabled": False}
    s_on, _d, st_on = P.generate_pilots(kit, rolls, ins, Gen(), LIM, expand=True)
    assert len(s_on) == 3 and st_on["jobs_expanded"] == 2 and st_on["expansion"]["order_source"] == "sorted_qid"


def test_step_statistics_split_base_and_expanded_and_count_the_rescued_groups(tmp_path):
    # q0 all wrong (the instruction's question), q1 all wrong, q2 mixed (4 right, 4 wrong), q3 all right
    kit, rolls = world({"q0": (T4, [("C", "tA")] * 8), "q1": (T4, [("C", "tA")] * 8), "q2": (T4, [("B", "tA")] * 4 + [("C", "tA")] * 4), "q3": (T4, [("B", "tA")] * 8)})
    tq, samples, drops, st, keys, tags, ok, failed = run_stage(kit, rolls, [instr("explore", "q0", k=2)], order=["q0", "q1", "q2", "q3"])        # the pilots always answer right (B)
    s = P.step_stats(ok, rolls, drops, st)
    assert s["pilots"] == 5 and s["by_kind"]["base"]["count"] == 2 and s["by_kind"]["expanded"]["count"] == 3 and s["by_kind"]["base"]["questions"] == 1 and s["by_kind"]["expanded"]["questions"] == 3
    assert s["by_kind"]["base"]["mean_minus_normal_mean"] == pytest.approx(1.0)                                           # q0: pilots 1.0, normal mean 0
    assert s["by_kind"]["expanded"]["mean_minus_normal_mean"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)                    # q1 1.0, q2 0.5, q3 0.0 (relative to the TARGET question's own normal mean)
    assert s["by_kind"]["expanded"]["generated_tokens"] > 0 and s["by_operator"]["explore"]["count"] == 5 and s["generation"]["jobs_expanded"] == 3
    g = s["groups"]
    assert g["no_signal_groups"] == 3 and g["no_signal_groups_with_pilots"] == 3 and s["rescued_groups"] == 2 and g["rescued_groups"] == 2 and g["rescued_questions"] == ["q0", "q1"]      # q3 (all right, pilots right) is not rescued
    assert g["rescued_groups_base_only"] == 1                                                                              # without the expansion only q0 would have signal
    assert sorted((t["instruction"], t["expanded"], t["target_qid"]) for t in s["sample_tags"]) == [("M1", False, "q0")] * 2 + [("M1", True, "q1"), ("M1", True, "q2"), ("M1", True, "q3")]
    # pilots.jsonl rows carry the tags
    f = P.write_trajectories(tmp_path / "run", 7, ok)
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    assert [(r["instruction"], r["expanded"], r["target_qid"], r["qid"]) for r in recs] == [("M1", False, "q0", "q0")] * 2 + [("M1", True, "q1", "q1"), ("M1", True, "q2", "q2"), ("M1", True, "q3", "q3")]
    assert all(r["instruction_qid"] == "q0" and r["pilot_instruction"] == "M1" for r in recs) and recs[2]["from_rollout"] is None and recs[2]["start_source"] == {"uid": "uq1", "session_id": 0}


def test_pilots_jsonl_of_an_expanded_judge_names_the_continued_answer(tmp_path):
    kit, rolls = judge_world()
    ins = [instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 0}) | {"tools": ["tA"]}]
    tq, samples, drops, st, keys, tags, ok, failed = run_stage(kit, rolls, ins, order=["q0", "q1"])
    for i, s in enumerate(ok):
        s.session_id = 8 + i
    recs = [json.loads(l) for l in P.write_trajectories(tmp_path / "run", 7, ok).read_text().splitlines()]
    assert recs[0]["from_rollout"] == 1 and recs[0]["from_source"] == {"uid": "uq0", "session_id": 0} and recs[0]["expanded"] is False
    assert recs[2]["expanded"] is True and recs[2]["from_rollout"] is None and recs[2]["from_source"] == {"uid": "uq1", "session_id": 2} and recs[2]["insertion"] == "after_last_tool_output"


# ================================================================================================ the prompt

def test_the_system_prompt_has_the_one_factual_sentence_only_when_the_run_expands():
    sentence = ("The program also applies each instruction's hint to more answers of the same type in this step (explore / route: one extra answer to each other question of that type; judge: one continued "
                "answer per question of that type, from a wrong answer, not the cited one, that called one of the instruction's tools), within the same per-question and per-step limits.")
    for side in ("model", "harness"):
        on = C.system_prompt(side, 48, 8, {"per_q": 4, "per_step": 48, "expand": True})
        off = C.system_prompt(side, 48, 8, {"per_q": 4, "per_step": 48})
        assert on.count(sentence) == 1 and sentence not in off
        assert on.replace(" " + sentence, "") == off == C.system_prompt(side, 48, 8, {"per_q": 4, "per_step": 48, "expand": False})
    for advice in ("should", "prefer", "use ", "when to", "how many", "budget"):
        assert advice not in sentence

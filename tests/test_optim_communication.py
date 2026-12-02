"""The communication protocol (cotap/optim/communication.py) against a scripted LLM: round 1 in parallel, round 2 sequential (tool side first), the optional third turn, the program's merge and
conflict rules, one resumed session per side, retries on invalid replies, card lines, deadlines.  CPU only; the LLM is a scripted function, the Anthropic API is never reached."""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List

import pytest

from cotap.optim import communication as C
from cotap.optim import ledger as L
from tests.optim_world import GEN, TYPES, make_world
from tests.test_optim_ledger import CARDS, make_ledger

BATCH, ROLLOUTS = 48, 8
PILOT = {"per_q": 4, "per_step": 48, "expand": False}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("comm_world"))


@pytest.fixture()
def led(world):
    lv = make_ledger(world, [c for c in CARDS if c["step"] < 3])
    lv.load_history(3)
    return lv


def run_joint(lv, s, library_before, outdir, call):
    return C.run_joint(lv, s, library_before, outdir, call, BATCH, ROLLOUTS, PILOT)


class Mock:
    """a SessionCall: ``script(side, user, k, mock)`` -> the reply text (k = how many calls this side made before); every call is recorded.  After an "INVALID" message the script sees the
    message of the phase that was being retried (``user``) and ``mock.retry`` is True; ``mock.raw`` is what was really sent."""

    def __init__(self, script, barrier: bool = False):
        self.script, self.calls, self.lock = script, [], threading.Lock()
        self.barrier = threading.Barrier(2, timeout=20) if barrier else None
        self.replied: List[str] = []
        self.phase: Dict[str, str] = {}
        self.retry = False
        self.raw = ""

    def __call__(self, system, user, tag, resume):
        side = "harness" if "_harness_" in tag else "model"
        with self.lock:
            k = sum(1 for c in self.calls if c["side"] == side)
            self.calls.append({"side": side, "system": system, "user": user, "resume": resume, "tag": tag, "k": k})
            self.retry = user.startswith("YOUR PREVIOUS REPLY WAS INVALID")
            self.raw = user
            if not self.retry:
                self.phase[side] = user
            eff = self.phase[side]
        if self.barrier is not None and k == 0:
            self.barrier.wait()                                                              # both first calls must be in flight at the same time (round 1 in parallel)
        text = self.script(side, eff, k, self)
        with self.lock:
            self.replied.append(f"{side}:{k}")
        return text, {"session_id": f"{side}-s{k}", "row": {"tag": tag, "input_tokens": len(user)}}


def called_tools(lv, s):
    return [t for t, _ in lv.tools_called(s).most_common()]


def hop(i, op, ty="T4 CFP", **details):
    d = {"describe": {"tool": "pdr", "text": "Reports the cascade category of proliferative diabetic retinopathy; facts only."}, "hide": {"tool": "efiqa"}, "delete": {"tool": "efiqa"},
         "generate": {"spec": "From the fundus image compute a lesion count per quadrant and print the numbers; no verdict, no grade label."}, "render": {"tool": "dr421", "spec": "Print the severity first."},
         "modify": {"tool": GEN, "spec": "Also print the neovascularisation proxy and the exudate area."}}[op]
    d.update(details)
    return {"id": i, "type": "all" if op == "delete" else ty, "op": op, "problem": f"problem of {i} with enough words", "evidence": f"evidence of {i}: Q6 7/8 wrong, numbers 0.52", "details": d}


def mop(i, op="route", ty="T4 CFP", tools=("pdr", "dr421"), hint="Call the grade tools first and stop when they agree.", evidence=None, q=4, k=2, **details):
    """a policy operation (a pilot instruction): Q4 of step 3 of the synthetic world is a T4 CFP question"""
    d = {"q": q, "k": k, "tools": list(tools), "hint": hint}
    d.update(details)
    return {"id": i, "type": ty, "op": op, "problem": f"problem of {i} with enough words", "evidence": evidence or f"evidence of {i}: Q6 7/8 wrong", "details": d}


def r1(ops, reqs=(), analysis="a"):
    return json.dumps({"analysis": analysis, "operations": ops, "requests": list(reqs)})


def resp(to, answer="agree", detail="ok"):
    return {"to": to, "answer": answer, "detail": detail}


def lines(text="Step 3: T4 CFP accuracy 0.52 on 6 questions; dr421 called in 71%."):
    return json.dumps({"card_lines": [{"card": "T4 CFP", "text": text}]})


def agree_script(h_ops, m_ops, extra=None):
    """both sides propose, answer every item with agree, and finalize what they proposed"""
    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if "ROUND 2 of 2" in user:
            if side == "harness":
                return json.dumps({"responses": [resp(o["id"]) for o in m_ops], "final_operations": h_ops, "open_disagreements": []})
            return json.dumps({"responses": [resp(o["id"]) for o in h_ops], "final_operations": m_ops, "open_disagreements": []})
        return r1(h_ops if side == "harness" else m_ops)
    return script


def test_round_one_runs_in_parallel_and_round_two_is_sequential_harness_first(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    mock = Mock(agree_script(h_ops, m_ops), barrier=True)                                    # the barrier fails if the two first calls are not concurrent
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)
    order = [(c["side"], c["tag"]) for c in mock.calls]
    i_h2 = next(i for i, c in enumerate(mock.calls) if c["side"] == "harness" and "ROUND 2" in c["user"])
    i_m2 = next(i for i, c in enumerate(mock.calls) if c["side"] == "model" and "ROUND 2" in c["user"])
    assert i_h2 < i_m2 and mock.replied.index("harness:1") < mock.replied.index("model:1")      # the model's round 2 starts only after the harness replied
    m2 = mock.calls[i_m2]["user"]
    assert "THE HARNESS OPTIMIZER'S ROUND-2 REPLY (its responses to your plan, its FINAL operations):\n" + json.dumps({"responses": [resp("M1")], "final_operations": h_ops, "open_disagreements": []}, ensure_ascii=False) in m2
    assert "THE OTHER OPTIMIZER'S ROUND-1 PLAN (harness)" in m2 and "ROUND 2 of 2 (you go second)" in m2
    h2 = mock.calls[i_h2]["user"]
    assert "THE OTHER OPTIMIZER'S ROUND-1 PLAN (model):" in h2 and "ROUND 2 of 2 (you go first)" in h2 and "FINAL operations of" not in h2.split("ROUND 2 of 2")[0]
    assert not st["round3"] and st["open_before_r3"] == []                                   # no open item: no third turn
    assert [o["id"] for o in st["joint"]["harness"]] == ["H1"] and [o["id"] for o in st["joint"]["model"]] == ["M1"]
    assert all(o["executes_this_step"] for o in st["joint"]["harness"] + st["joint"]["model"])


def test_the_third_turn_is_the_harness_only_and_response_only(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe"), hop("H2", "generate")], [mop("M1"), mop("M2", "explore", tools=("flair",))]
    third: List[Any] = []

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if "THIRD TURN" in user:
            third.append(user)
            if not mock.retry:                                                               # first try adds an operation: invalid, the program asks again
                return json.dumps({"responses": [resp("M1"), resp("M2", "reject", "no")], "withdraw": [], "open_disagreements": [], "final_operations": [hop("H3", "describe")]})
            return json.dumps({"responses": [resp("M1"), resp("M2", "reject", "no")], "withdraw": ["H2"], "open_disagreements": [{"with": "M2", "why": "weak evidence"}]})
        if "ROUND 2 of 2" in user:
            if side == "harness":
                return json.dumps({"responses": [resp("M1"), resp("M2")], "final_operations": h_ops, "open_disagreements": []})
            return json.dumps({"responses": [resp("H1"), resp("H2", "reject", "too long")], "final_operations": m_ops, "open_disagreements": [{"with": "H2", "why": "too long"}]})
        return r1(h_ops if side == "harness" else m_ops)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)
    assert len(third) == 2 and any("the third turn cannot add or change operations" in c["user"] for c in mock.calls if c["user"].startswith("YOUR PREVIOUS REPLY WAS INVALID"))
    t3 = [c for c in mock.calls if c["side"] == "harness" and "THIRD TURN" in c["user"]]
    assert len(t3) == 1 and "no queries; response only" in t3[0]["user"] and "THE MODEL OPTIMIZER'S ROUND-2 REPLY (its responses, its FINAL operations):" in t3[0]["user"]
    assert not any(c["side"] == "model" and "THIRD TURN" in c["user"] for c in mock.calls)         # the model side takes no third turn
    assert st["round3"]["withdraw"] == ["H2"]
    assert [o["id"] for o in st["joint"]["harness"]] == ["H1"]                                    # withdrawn by its own author: not run
    assert any(i["with"] == "H2" and "withdrawn by the harness" in i["why"] for i in st["open_final"])


def test_no_default_owner_a_contested_operation_runs_unless_its_author_withdrew_it(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if "THIRD TURN" in user:
            return json.dumps({"responses": [resp("M1", "reject", "disagree")], "withdraw": [], "open_disagreements": [{"with": "M1", "why": "no"}]})
        if "ROUND 2 of 2" in user:
            if side == "harness":
                return json.dumps({"responses": [resp("M1", "reject", "bad idea")], "final_operations": h_ops, "open_disagreements": [{"with": "M1", "why": "bad"}]})
            return json.dumps({"responses": [resp("H1", "reject", "bad idea")], "final_operations": m_ops, "open_disagreements": [{"with": "H1", "why": "bad"}]})
        return r1(h_ops if side == "harness" else m_ops)
    st = run_joint(led, 3, "v0001", tmp_path / "o", Mock(script))
    h, m = st["joint"]["harness"][0], st["joint"]["model"][0]
    assert h["executes_this_step"] and m["executes_this_step"] and h["contested"] and m["contested"]            # both run, both recorded as contested
    assert h["status"] == "runs; other side: reject" and m["status"] == "runs; other side: reject"
    assert {i["with"] for i in st["open_final"]} >= {"H1", "M1"} and not any("owner" in json.dumps(o).lower() for o in st["joint"]["harness"] + st["joint"]["model"])


def test_the_harness_cap_of_three_operations_is_enforced_with_a_retry(led, tmp_path):
    four = [hop(f"H{i}", "describe") for i in range(1, 5)]
    seen: List[str] = []

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if side == "harness" and "ROUND 1 of 2" in user:
            seen.append(user)
            return r1(four)
        if "ROUND 2 of 2" in user:
            return json.dumps({"responses": [], "final_operations": four if side == "harness" else [], "open_disagreements": []})
        return r1([])
    st = run_joint(led, 3, "v0001", tmp_path / "o", Mock(script))
    assert any("cap: at most 3 harness operations per step (you listed 4)" in e for f in st["failures"] for e in [f])  # still over after the retry
    assert [o["id"] for o in st["joint"]["harness"]] == ["H1", "H2", "H3"] and any(d["id"] == "H4" for d in st["dropped_harness"])
    assert st["round1"]["harness"]["operations"] and len(st["round1"]["harness"]["operations"]) == 3


def test_rules_a_and_b_are_the_programs_not_the_optimizers(led, tmp_path):
    never = next(t for t in L.CODE.values() if t not in {L.code(x) for x in called_tools(led, 3)})
    c = C.Ctx(led, 3, PILOT)
    bad = mop("M1", "route", tools=(never,))
    assert any("rule (a)" in e for e in C.check_op(c, "model", bad))                      # a tool nobody called this step
    h_del, h_hide, h_hide_other = hop("H1", "delete", tool="pdr"), hop("H2", "hide", tool="pdr"), hop("H3", "hide", ty="T1 CFP", tool="pdr")
    m_teach = mop("M1", "route", tools=("pdr", "dr421"))
    p1 = {"harness": {"operations": [h_del, h_hide, h_hide_other], "requests": []}, "model": {"operations": [m_teach], "requests": []}}
    p2 = {"harness": {"responses": [], "final_operations": [h_del, h_hide, h_hide_other], "open_disagreements": []}, "model": {"responses": [], "final_operations": [m_teach], "open_disagreements": []}}
    joint, reqs, open_final, resp_ = C.merge(c, p1, p2, None)
    st = {o["id"]: o for o in joint["harness"]}
    assert st["H1"]["status"].startswith("POSTPONED one step (rule b)") and not st["H1"]["executes_this_step"]      # delete of a taught tool, any type
    assert st["H2"]["status"].startswith("POSTPONED") and st["H3"]["status"].startswith("runs")                       # hide: only on the taught type
    ex = C.tools_by_type(c, [m_teach])
    assert ex == {"cfp_dr_421_assessment": ["T4 CFP"], "cfp_pdr_cascade": ["T4 CFP"]}
    # the same decision as rule (b) of the tool optimizer
    from cotap.optim.tool_optimizer import ToolOptimizer as HO
    acts = C.harness_actions(led, 3, [h_del, h_hide, h_hide_other])
    assert HO.postponement(acts[0], ex)[0] and HO.postponement(acts[1], ex)[0] and HO.postponement(acts[2], ex)[0] is None        # the hide on another type goes ahead


def test_one_resume_session_per_side_the_prefix_is_byte_identical_and_messages_only_append(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    qn = {"query": {"name": "type_errors", "args": {"type": "T4 CFP"}, "why": "look"}}

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if "ROUND 1 of 2" in user and "Queries used this round: 0 of 5" in user:
            return json.dumps(qn)
        if "ROUND 2 of 2" in user:
            return agree_script(h_ops, m_ops)(side, user, k, mock)
        return r1(h_ops if side == "harness" else m_ops)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)
    head = led.head(3, "v0001")
    for side in ("harness", "model"):
        cs = [c for c in mock.calls if c["side"] == side]
        assert [c["resume"] for c in cs] == [None] + [f"{side}-s{i}" for i in range(len(cs) - 1)]            # call k resumes the session of reply k-1
        assert len({c["system"] for c in cs}) == 1 and cs[0]["system"] == C.system_prompt(side, BATCH, ROLLOUTS, PILOT)                # the system prompt is byte-identical in every call
        assert cs[0]["user"].startswith(head + "\n\nROUND 1 of 2.\nQueries used this round: 0 of 5.")
        for c in cs[1:]:
            assert head not in c["user"] and "LEDGER FOR STEP" not in c["user"]                              # the overview is never sent again
        assert cs[1]["user"].startswith("QUERY RESULT 1/5:\ntype_errors T4 CFP") and cs[1]["user"].endswith("Queries used this round: 1 of 5. Reply with ONE query or with your round-1 plan.")
        assert st["sessions"][side] == f"{side}-s{len(cs) - 1}"
    assert mock.calls[0]["user"].split("ROUND 1")[0] == [c for c in mock.calls if c["side"] == "model"][0]["user"].split("ROUND 1")[0]      # both sides start from the same head
    conv = json.load(open(tmp_path / "o" / "transcripts" / "conversation_harness.json"))
    assert [m["role"] for m in conv] == ["user", "assistant"] * (len(conv) // 2) and conv[0]["text"].startswith(head)


def test_a_failed_first_call_is_sent_again_with_the_overview(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    base = agree_script(h_ops, m_ops)
    state = {"n": 0}

    def script(side, user, k, mock):
        if side == "harness" and state["n"] == 0:
            state["n"] = 1
            return ""                                                                         # the LLM returned nothing
        return base(side, user, k, mock)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)
    cs = [c for c in mock.calls if c["side"] == "harness"]
    assert cs[0]["user"] == cs[1]["user"] and cs[1]["resume"] is None and cs[0]["user"].startswith(led.head(3, "v0001"))      # same message again, no "invalid" text, not "resumed"
    assert [o["id"] for o in st["joint"]["harness"]] == ["H1"]


def test_card_lines_are_written_validated_stored_and_shown_next_step(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    bad = {"n": 0}

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            if side == "harness" and bad["n"] == 0:
                bad["n"] = 1
                return lines("no digits in this line at all, only words and nothing else")
            return lines("Step 3: T4 CFP accuracy 0.52 on 6 questions; dr421 called in 71%." if side == "harness" else "Step 3: pdr called in 58% of T4 CFP answers (n=24).")
        return agree_script(h_ops, m_ops)(side, user, k, mock)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)
    memo = [c for c in mock.calls if "STEP DONE" in c["user"]]
    assert len(memo) == 2 and any(c["user"].startswith("YOUR PREVIOUS REPLY WAS INVALID") and "line text must include numbers" in c["user"] for c in mock.calls)
    assert "Joint plan (id, op, type, status):\n" + json.dumps({"harness": [["H1", "describe", "T4 CFP", "runs; other side: agree"]], "model": [["M1", "route", "T4 CFP", "runs; other side: agree"]]}) in memo[0]["user"]
    assert {(l["side"], l["card"]) for l in st["card_lines"]} == {("harness", "T4 CFP"), ("model", "T4 CFP")} and all(l["step"] == 3 for l in st["card_lines"])
    store = L.CardLines(tmp_path / "cl.json")
    store.add(st["card_lines"])
    led.cards = store
    ov = led.overview(4) if 4 in led.steps else None
    led.cards.lines += []                                                                      # the next step's overview carries them: directory + the previous step's lines
    lv4 = make_ledger(make_world(tmp_path / "w4", steps=4), store.lines)
    lv4.load_history(4)
    text = lv4.overview(4)
    assert "Cards that also carry optimizer-written lines: T4 CFP." in text and "written by the optimizers at the previous step (step 3):\n[step 3, harness] (T4 CFP) Step 3: T4 CFP accuracy 0.52" in text


def test_a_sixth_query_is_refused_and_the_plan_is_asked_for(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    base = agree_script(h_ops, m_ops)
    qn = json.dumps({"query": {"name": "card", "args": {"name": "T4 CFP"}, "why": "x"}})

    def script(side, user, k, mock):
        if side == "harness" and "ROUND 1 of 2" in user:
            return qn if k < 7 else r1(h_ops)
        return base(side, user, k, mock)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)
    users = [c["user"] for c in mock.calls if c["side"] == "harness" and "ROUND 1 of 2" in c["user"]]
    assert any("The query budget is used up. Reply with your round-1 plan now." in u for u in users)
    assert len([q for q in st["queries"]["harness"] if q["round"] == 1]) == 5 and any("query budget (5) is used up" in c["user"] for c in mock.calls)


def test_a_failed_round_two_runs_nothing_of_that_side_and_a_round_two_may_query(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    base = agree_script(h_ops, m_ops)

    def script(side, user, k, mock):
        if side == "harness" and "ROUND 2 of 2" in user:
            return "not json at all"
        return base(side, user, k, mock)
    st = run_joint(led, 3, "v0001", tmp_path / "o", Mock(script))
    assert st["joint"]["harness"] == [] and st["round2_ok"]["harness"] is False and any("r2_" in str(f) for f in st["failures"])    # the plan of round 1 is not final
    assert [d["id"] for d in st["dropped_harness"]] == ["H1"]
    qn = json.dumps({"query": {"name": "type_errors", "args": {"type": "T4 CFP"}, "why": "x"}})

    def script2(side, user, k, mock):
        if side == "harness" and "ROUND 2 of 2" in user:
            return qn if "Queries used this round: 0 of 5" in user else json.dumps({"responses": [resp("M1")], "final_operations": [], "open_disagreements": []})
        return base(side, user, k, mock)
    st2 = run_joint(led, 3, "v0001", tmp_path / "o2", Mock(script2))
    assert [q["round"] for q in st2["queries"]["harness"]] == [2] and st2["joint"]["harness"] == []          # round 2 has its own query budget and may drop the plan


def test_harness_operations_become_harness_actions(led):
    ops = [hop("H1", "generate", ty="T4 CFP"), hop("H2", "modify"), hop("H3", "render", tool="dr421"), hop("H4", "describe"), hop("H5", "hide", tool="efiqa"), hop("H6", "delete", tool="efiqa")]
    a = C.harness_actions(led, 3, ops)
    assert (a[0]["op"], a[0]["family"], a[0]["modality"], a[0]["idea"]) == ("generate", "T4", "CFP", ops[0]["details"]["spec"])
    assert (a[1]["op"], a[1]["change"], a[1]["tool"], a[1]["target"]) == ("modify", "code", GEN, "T4 CFP")
    assert (a[2]["change"], a[2]["tool"], a[2]["types"], a[2]["target"]) == ("render", "cfp_dr_421_assessment", ["T4 CFP"], "T4 CFP")
    assert (a[3]["change"], a[3]["tool"], a[3]["text"]) == ("description", "cfp_pdr_cascade", ops[3]["details"]["text"])
    assert (a[4]["change"], a[4]["remove"], a[4]["target"]) == ("scope", ["T4 CFP"], "T4 CFP")
    assert a[5]["op"] == "delete" and a[5]["tool"] == "cfp_efiqa" and a[5]["target"] in {f"{f} {m}" for f, m in TYPES}
    assert [x["item"] for x in a] == ["H1", "H2", "H3", "H4", "H5", "H6"] and all("Evidence:" in x["problem"] for x in a)


def test_model_operations_become_pilot_instructions(led):
    st = led.steps[3]
    ops = [mop("M1", "route", q=4, k=2), mop("M2", "explore", q=4, k=1, tools=("flair",)), mop("M3", "route", q=4, k=1, tools=("pdr",))]
    ins = C.model_pilots(led, 3, ops)
    assert [i["id"] for i in ins] == ["M1", "M2", "M3"] and [i["op"] for i in ins] == ["route", "explore", "route"]
    assert all(i["qid"] == st.qids[3] and i["q"] == 4 and i["from_rollout"] is None and i["source"] is None for i in ins)
    assert ins[0]["tools"] == ["cfp_pdr_cascade", "cfp_dr_421_assessment"] and ins[1]["tools"] == ["cfp_flair"] and [i["k"] for i in ins] == [2, 1, 1]
    assert ins[0]["hint"] == ops[0]["details"]["hint"] and ins[0]["problem"] == ops[0]["problem"] and ins[0]["evidence"] == ops[0]["evidence"]


def test_sessions_from_call_resends_the_conversation_for_plain_llm_calls():
    seen = []
    call = C.sessions_from_call(lambda system, user, tag: (seen.append((system, user, tag)), f"reply{len(seen)}")[1])
    t1, i1 = call("S", "first", "a", None)
    t2, i2 = call("S", "second", "b", i1["session_id"])
    assert (t1, t2) == ("reply1", "reply2") and seen[0][1] == "first" and seen[1][1] == "[USER]\nfirst\n\n[ASSISTANT]\nreply1\n\n[USER]\nsecond\n\n[ASSISTANT]\n"


def test_a_dead_cli_stops_the_asking_after_two_empty_replies(led, tmp_path):
    j = Mock(lambda side, user, k, m: "")
    stj = run_joint(led, 3, "v0001", tmp_path / "p", j)
    assert len(j.calls) <= 8 and stj["joint"] == {"harness": [], "model": []} and stj["card_lines"] == []                    # bounded: no ten minutes of retries per side


def test_a_pending_message_is_cleared_when_ANY_reply_arrives_including_a_retry(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    base = agree_script(h_ops, m_ops)
    qn = json.dumps({"query": {"name": "card", "args": {"name": "T4 CFP"}, "why": "x"}})

    def script(side, user, k, mock):
        if side == "harness" and "ROUND 1 of 2" in user:
            if k == 0:
                return qn
            if k == 1:
                return ""                                                                   # the call that carries QUERY RESULT 1/5 returns nothing ...
            return r1(h_ops)                                                                # ... the same message is re-sent and answered
        return base(side, user, k, mock)
    mock = Mock(script)
    run_joint(led, 3, "v0001", tmp_path / "o", mock)
    carrying = [c for c in mock.calls if c["side"] == "harness" and "QUERY RESULT 1/5" in c["user"]]
    assert len(carrying) == 2 and carrying[0]["user"] == carrying[1]["user"]               # re-sent once ...
    assert not any("QUERY RESULT 1/5" in c["user"] for c in mock.calls if c["side"] == "harness" and mock.calls.index(c) > mock.calls.index(carrying[1]))      # ... and never delivered again


MALFORMED = [{"analysis": "a", "operations": [dict(hop("H1", "describe"), type=["T4 CFP"])]}, {"analysis": "a", "operations": [dict(hop("H1", "describe"), id=["H1"])]},
             {"analysis": "a", "operations": "H1"}, {"analysis": "a", "operations": [dict(hop("H1", "describe"), details=["x"])]}, {"analysis": "a", "operations": [dict(hop("H1", "describe"), op={"a": 1})]},
             {"analysis": "a", "operations": [hop("H1", "hide", tool=["efiqa"])]}, {"analysis": "a", "operations": [mop("M1", tools="pdr")]}, {"analysis": "a", "operations": [None, 3]},
             {"analysis": "a", "operations": [dict(hop("H1", "describe"), from_request=["x"])]}, ["a list"], "text", {"query": {"name": ["card"], "args": {"name": "T4 CFP"}}},
             {"query": {"name": "card", "args": ["x"]}}, {"query": "card"}]


@pytest.mark.parametrize("bad", MALFORMED)
def test_a_malformed_reply_is_a_validation_error_that_goes_through_the_retry(led, tmp_path, bad):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    base = agree_script(h_ops, m_ops)

    def script(side, user, k, mock):
        if side == "harness" and "ROUND 1 of 2" in user and not mock.retry and k == 0:
            return json.dumps(bad)
        return base(side, user, k, mock)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)                                   # never raises
    assert [o["id"] for o in st["joint"]["harness"]] == ["H1"]
    assert any(c["user"].startswith("YOUR PREVIOUS REPLY WAS INVALID") for c in mock.calls) or "query" in bad       # (a malformed QUERY is answered with a "query error:" text instead)


def test_malformed_replies_in_the_joint_protocol_never_raise_and_never_discard_the_other_side(led, tmp_path):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]
    weird = {"responses": ["x", {"to": ["M1"], "answer": "agree"}], "final_operations": [dict(h_ops[0], id=["H1"])], "open_disagreements": "no"}

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if "THIRD TURN" in user:
            return json.dumps({"responses": [resp("M1")], "withdraw": "H1", "open_disagreements": {}})
        if "ROUND 2 of 2" in user:
            if side == "harness":
                return json.dumps(weird)
            return json.dumps({"responses": [], "final_operations": m_ops, "open_disagreements": []})            # (the harness's round 2 failed: nothing to answer)
        return r1(h_ops if side == "harness" else m_ops)
    st = run_joint(led, 3, "v0001", tmp_path / "o", Mock(script))
    assert [o["id"] for o in st["joint"]["model"]] == ["M1"] and st["joint"]["harness"] == [] and any("malformed twice" in f for f in st["failures"])


def test_a_modify_of_a_generated_tool_and_a_render_of_an_atomic_tool_are_checked(led):
    c = C.Ctx(led, 3, PILOT)
    assert C.check_op(c, "harness", hop("H1", "modify", ty="T4 CFP")) == []
    assert any("modify applies to a generated tool" in e for e in C.check_op(c, "harness", hop("H1", "modify", ty="T4 CFP", tool="dr421")))
    assert any("render applies to an atomic tool" in e for e in C.check_op(c, "harness", hop("H1", "render", ty="T4 CFP", tool=GEN)))
    acts = C.harness_actions(led, 3, [hop("H6", "delete", tool="efiqa")])
    cbt = acts[0]["delete_target_rule"]["calls_by_type"]
    assert cbt and acts[0]["target"] == sorted(cbt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def test_the_guarded_call_stops_at_the_deadline_and_on_cancel(led):
    seen: List[Any] = []

    def base(system, user, tag, resume, **kw):
        seen.append(kw)
        return "{}", {"session_id": "s", "row": {}}
    cm = C.Communication(led, "/nonexistent", base, BATCH, ROLLOUTS, PILOT, limits=True)
    import time as T
    g = cm.guarded(T.time() + 100, None)
    assert g("S", "u", "t", None)[0] == "{}" and seen[-1]["timeout_s"] == 600 and seen[-1]["attempts"] == 2 and 0 < seen[-1]["deadline"] - T.time() <= 100
    assert cm.guarded(T.time() - 1, None)("S", "u", "t", None)[0] is None
    ev = threading.Event()
    ev.set()
    n = len(seen)
    assert cm.guarded(None, ev)("S", "u", "t", None)[0] is None and len(seen) == n
    plain = C.Communication(led, "/nonexistent", lambda system, user, tag, resume: ("{}", {}), BATCH, ROLLOUTS, PILOT, limits=False)
    assert plain.guarded(None, None)("S", "u", "t", None)[0] == "{}"




def test_coverage_is_measured_against_the_sampled_number_not_the_mode(world):
    lv = make_ledger(world)
    lv.add_step(3, [r for r in world["records"][3] if r["strict_letters"] is not None][: 48 * 8])
    lv.rollouts = 8
    assert lv.coverage(3)["partial"] == {} and lv.coverage(3)["expected_answers"] == 8
    seven = make_ledger(world)
    drop, seen = [], set()
    recs = []
    for r in world["records"][3]:
        n = sum(1 for x in recs if x["qid"] == r["qid"])
        if n < 7:
            recs.append(r)
    seven.add_step(3, recs)
    cov = seven.coverage(3)
    assert cov["missing"] == [] and len(cov["partial"]) == 48 and set(cov["partial"].values()) == {7}          # every question is incomplete: reported, although 7 is the mode
    assert make_ledger(world).__class__ is L.Ledger and L.Ledger(lambda s: [], lambda s: None).rollouts == 8


@pytest.mark.parametrize("field", [{"open_disagreements": [{"with": "H1", "why": None}]}, {"responses": [{"to": "M1", "answer": "agree", "detail": None}]}, {"open_disagreements": [{"with": None, "why": "x"}]}])
def test_null_text_fields_are_validation_errors_not_downstream_crashes(led, tmp_path, field):
    h_ops, m_ops = [hop("H1", "describe")], [mop("M1")]

    def script(side, user, k, mock):
        if "STEP DONE" in user:
            return lines()
        if "THIRD TURN" in user:
            return json.dumps({"responses": [resp("M1")], "withdraw": [], "open_disagreements": []})
        if "ROUND 2 of 2" in user:
            if side == "harness" and not mock.retry:
                return json.dumps({"responses": [resp("M1")], "final_operations": h_ops, "open_disagreements": [], **field})
            if side == "harness":
                return json.dumps({"responses": [resp("M1")], "final_operations": h_ops, "open_disagreements": []})
            return json.dumps({"responses": [resp("H1")], "final_operations": m_ops, "open_disagreements": []})
        return r1(h_ops if side == "harness" else m_ops)
    mock = Mock(script)
    st = run_joint(led, 3, "v0001", tmp_path / "o", mock)                                       # no TypeError out of open_items_for_r3 / merge
    assert any(c["user"].startswith("YOUR PREVIOUS REPLY WAS INVALID") and "must be a string" in c["user"] for c in mock.calls)
    assert [o["id"] for o in st["joint"]["harness"]] == ["H1"] and [o["id"] for o in st["joint"]["model"]] == ["M1"]

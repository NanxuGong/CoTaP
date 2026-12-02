"""Pilot answers and their training rows (cotap/optim/pilot.py): the no-hint training sample, the judge prefix, drops, the stage, injection into the transfer queue, statistics.
CPU only: character tokens and a toy environment."""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cotap.optim import pilot as P  # noqa: E402
from cotap.optim import policy_io as MO  # noqa: E402
from cotap.train import rollout_access as RA  # noqa: E402
from tests.optim_toys import (HINT, LIM, Env2, FakeStoreTQ, Gen, call, finalize, instr, make_world, stage, template_row, text_of)  # noqa: E402



# ================================================================================================ the training sample
@pytest.mark.parametrize("op", ["explore", "route"])
def test_explore_and_route_samples_train_on_the_no_hint_prompt_and_contain_no_hint(op):
    kit, rolls = make_world()
    r = rolls[0]
    gen = Gen(letter="B")
    s = P.run_pilot(kit, r, instr(op), gen, LIM)
    assert s.prompt_ids == r.prompt_ids                                                           # the training prompt tokens are EXACTLY the normal answers'
    train = text_of(s.prompt_ids + s.response_ids)
    assert "HINTTXT" not in train and "Guidance" not in train                                   # nothing of the hint is in the sample
    first = gen.calls[0]
    assert "QUESTION q0\n\nGuidance: " + HINT in first["ctx"]                                     # ... but the generation saw it, appended to the question, before the first call
    assert first["ctx"].count("§") == 3 and first["image"] == "IMG"                               # placeholders expanded exactly as stored
    # response: generated tool call (1) + the tool output (0) + generated finalize (1)
    segs = RA.segments_from_mask(s.response_mask)
    assert [x.kind for x in segs] == ["gen", "obs", "gen"] and s.score == 1.0 and s.dropped is None
    assert text_of(s.response_ids[segs[0].start:segs[0].end]) == call("tB") and text_of(s.response_ids[segs[2].start:segs[2].end]) == finalize("B")
    assert s.response_ids[segs[1].start:segs[1].end] == [ord("\n")] + [ord(c) for c in "<tool_response>- tB: out</tool_response>"]
    assert s.response_logprobs[:segs[0].end] == [-0.5] * segs[0].end and set(s.response_logprobs[segs[1].start:segs[1].end]) == {0.0}      # the log-probs of the HINT context; 0 at the tool output
    assert s.cut == r.prompt_len and len(s.response_ids) == len(s.response_mask) == len(s.response_logprobs)
    # the training sampler: temperature 1, top_p 1, top_k -1, repetition_penalty 1, logprobs on, and NO seed
    for c in gen.calls:
        sp = c["sampling"]
        assert sp["temperature"] == 1.0 and sp["top_p"] == 1.0 and sp["top_k"] == -1 and sp["repetition_penalty"] == 1.0 and sp["logprobs"] is True and "seed" not in sp and sp["max_tokens"] <= 2048
    assert s.traj["strict_score"] == 1.0 and s.n_turns == 4                 # = n_assistant + n_env + 1 like the agent loop


def test_a_judge_sample_keeps_the_wrong_prefix_with_mask_zero_and_trains_only_the_continuation():
    kit, rolls = make_world()
    r = rolls[0]
    k = MO.last_tool_obs_index(r)
    seg = r.obs_segs()[k]
    gen = Gen(letter="B")
    s = P.run_pilot(kit, r, instr("judge", j=1, source={"uid": r.uid, "session_id": 0}), gen, LIM)
    n = seg.end
    assert s.prompt_ids == r.prompt_ids and s.response_ids[:n] == r.response_ids[:n] and s.response_mask[:n] == [0] * n and s.response_logprobs[:n] == [0.0] * n          # the copied prefix: mask 0, no log-prob
    assert all(m == 1 for m in s.response_mask[n:]) and len(s.response_ids) > n and text_of(s.response_ids[n:]) == finalize("B")                                     # the continuation: trained
    assert "HINTTXT" not in text_of(s.prompt_ids + s.response_ids) and "Guidance" not in text_of(s.response_ids)                                                       # the hint message is NOT in the sample
    ctx = gen.calls[0]["ctx"]
    assert ctx.endswith("<tool_response>- tA: out</tool_response><tool_response>Guidance: " + HINT + "\n" + P.JUDGE_ANSWER_NOW + "</tool_response>") and ctx.startswith(text_of(r.prompt_ids))      # ... but the generation saw it as one more tool message
    assert len(gen.calls) == 1 and s.cut == r.prompt_len + seg.end and s.score == 1.0 and s.dropped is None
    assert s.response_logprobs[n:] == [-0.5] * (len(s.response_ids) - n)


def test_a_judge_pilot_that_tries_a_tool_is_dropped_never_trained():
    kit, rolls = make_world()
    r = rolls[0]
    Env2.executed.clear()
    s = P.run_pilot(kit, r, instr("judge", j=1, source={"uid": r.uid, "session_id": 0}), Gen(always_tool=True), LIM)
    assert s.dropped == "tool_call_forbidden" and s.score == 0.0
    assert call("tB") not in Env2.executed and not any("<function=tB>" in t for t in Env2.executed)          # generation stopped AT the call; the tool was NOT executed (the replay of the cited answer ran only its own tA call)
    assert [t for t in Env2.executed if "<function=" in t and "finalize" not in t] == [call("tA")]
    assert text_of(s.response_ids).endswith(call("tB"))                                              # the offending turn is the last thing generated


def test_the_prefix_must_match_the_stored_tokens_and_the_prompt_must_reproduce():
    kit, rolls = make_world()
    r = rolls[0]
    bad = copy.copy(r)
    bad.response_ids = list(r.response_ids)
    bad.response_ids[r.obs_segs()[0].start + 3] += 1                                              # a stored tool-output token that the rebuilt one does not reproduce
    with pytest.raises(ValueError, match="differ from the stored"):
        P.run_pilot(kit, bad, instr("judge", j=1), Gen(), LIM)
    odd = copy.copy(r)
    odd.prompt_ids = [ord("x")] + list(r.prompt_ids)
    with pytest.raises(ValueError, match="prompt_mismatch"):
        P.run_pilot(kit, odd, instr("explore"), Gen(), LIM)


def test_no_room_raises_and_the_response_is_cut_to_the_limit():
    kit, rolls = make_world()
    with pytest.raises(MO.NoRoom):
        P.run_pilot(kit, rolls[0], instr("route"), Gen(), MO.Limits(response_length=0, max_model_len=16384, max_tokens_per_turn=2048))
    s = P.run_pilot(kit, rolls[0], instr("route"), Gen(), MO.Limits(response_length=60, max_model_len=16384, max_tokens_per_turn=2048))
    assert len(s.response_ids) <= 60 and len(s.response_mask) == len(s.response_ids)


# ================================================================================================ the stage
def test_the_stage_samples_k_pilots_per_instruction_in_parallel_and_counts_every_drop():
    kit, rolls = make_world()
    r00 = rolls[0]
    ins = [instr("explore", "q0", k=2, iid="M1"), instr("route", "q1", k=1, iid="M2"), instr("judge", "q0", k=2, j=1, source={"uid": r00.uid, "session_id": 0}, iid="M3"),
           instr("judge", "q1", k=1, j=1, source={"uid": "nobody", "session_id": 9}, iid="M4"), instr("explore", "q9", k=1, iid="M5")]
    gen = Gen()
    samples, drops, st = P.generate_pilots(kit, rolls, ins, gen, LIM)
    assert [(s.instr["id"], s.index) for s in samples] == [("M1", 0), ("M1", 1), ("M2", 0), ("M3", 0), ("M3", 1)]            # (instruction, index) order
    assert {d["id"] for d in drops} == {"M4", "M5"} and st["jobs"] == 5 and st["generated"] == 5 and st["dropped"] == 2
    assert all(s.template_key == (r00.key if s.instr["id"] in ("M1", "M3") else rolls[3].key) for s in samples)              # the template = a normal answer of the question (judge: the cited one)
    # a failing request drops that pilot only; a pilot that tries a tool is counted
    class Flaky(Gen):
        def __call__(self, ids, image, sampling):
            if len(self.calls) == 1:
                self.calls.append({})
                raise RuntimeError("server hiccup")
            return super().__call__(ids, image, sampling)
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=3)], Flaky(), LIM, workers=1)
    assert len(samples) == 2 and len(drops) == 1 and "server hiccup" in drops[0]["reason"]
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("judge", "q0", k=2, j=1, source={"uid": r00.uid, "session_id": 0})], Gen(always_tool=True), LIM)
    assert samples == [] and st["tool_attempts_dropped"] == 2 and [d["reason"] for d in drops] == ["tool_call_forbidden"] * 2


def test_the_stage_workers_are_daemons_and_a_stuck_one_is_counted_and_never_blocks_the_next_stage():
    kit, rolls = make_world()
    release = threading.Event()

    def stuck(ids, image, sampling):
        release.wait(30)                                                                            # blocked beyond the deadline (an image read, a hung request)
        return [ord(c) for c in finalize("B")], [-0.1] * len(finalize("B"))
    t0 = time.time()
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=2)], stuck, LIM, request_timeout_s=0.3, stage_deadline_s=0.3)
    assert time.time() - t0 < 5 and samples == [] and st["abandoned"] == 2 and st["workers_still_alive"] >= 1 and st["stuck_workers_before"] == 0
    assert all(t.daemon for t in P._STUCK) and len(P._STUCK) >= 1                                  # daemon threads: they cannot hold the interpreter at exit
    t1 = time.time()
    samples, drops, st2 = P.generate_pilots(kit, rolls, [instr("route", "q1", k=1)], Gen(), LIM)       # the next stage runs normally and reports the stuck workers of the earlier one
    assert time.time() - t1 < 5 and len(samples) == 1 and st2["stuck_workers_before"] >= 1
    release.set()
    for t in list(P._STUCK):
        t.join(5)
    st3 = P.generate_pilots(kit, rolls, [], Gen(), LIM)[2]
    assert st3["stuck_workers_before"] == 0 and st3["jobs"] == 0                                    # finished workers leave the registry


def test_after_the_deadline_a_late_worker_makes_no_further_request():
    kit, rolls = make_world()
    seen = []
    gate = threading.Event()

    def slow(ids, image, sampling):
        seen.append(1)
        gate.wait(5)
        return [ord(c) for c in call("tB")], [-0.1] * len(call("tB"))                               # a tool call: the pilot would need a SECOND request
    P.generate_pilots(kit, rolls, [instr("route", "q0", k=1)], slow, LIM, request_timeout_s=0.2, stage_deadline_s=0.2)
    gate.set()
    time.sleep(0.5)
    assert len(seen) == 1                                                                           # the cancelled stage's worker was refused the second request


def test_the_stage_deadline_abandons_the_unfinished_pilots():
    kit, rolls = make_world()

    def slow(ids, image, sampling):
        if "_timeout_s" in sampling:
            assert sampling["_timeout_s"] <= 0.6                                                       # the request deadline = min(request timeout, what is left of the stage)
        time.sleep(1.5)
        return [ord(c) for c in finalize("B")], [-0.1] * len(finalize("B"))
    t0 = time.time()
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=2)], slow, LIM, request_timeout_s=0.6, stage_deadline_s=0.5)
    assert time.time() - t0 < 5 and samples == [] and all("abandoned" in d["reason"] for d in drops) and len(drops) == 2


# ================================================================================================ rows in the TransferQueue
def test_inject_puts_rows_with_the_questions_uid_new_session_ids_and_the_right_tags():
    kit, rolls = make_world(n_q=2, n_normal=8)
    r = rolls[0]
    ins = [instr("explore", "q0", k=2, iid="M1"), instr("judge", "q1", k=1, j=1, source={"uid": rolls[8].uid, "session_id": 0}, iid="M2")]
    tq, samples, keys, tags, ok, failed, nkeys = stage(kit, rolls, ins)
    assert len(nkeys) == 16 and failed == [] and len(ok) == 3
    assert keys == ["uq0_8_0", "uq0_9_0", "uq1_8_0"]                                                # session ids continue after the 8 normal answers; uid = the question's uid
    assert len(tq.puts) == 1 and tq.puts[0]["keys"] == keys                                          # ONE put
    for key, tag, s in zip(keys, tags, ok):
        assert tag["global_steps"] == 7 and tag["pilot"] == 1 and tag["pilot_op"] == s.op and tag["status"] == "success" and tag["min_global_steps"] == 7
        assert tag["prompt_len"] == len(s.prompt_ids) and tag["response_len"] == len(s.response_ids) and tag["seq_len"] == tag["prompt_len"] + tag["response_len"]
        row = tq.rows[key]
        assert row["uid"] == s.uid and int(row["session_id"]) == s.session_id and key == f"{s.uid}_{s.session_id}_0"
        assert row["prompts"].tolist() == s.prompt_ids and row["responses"].tolist() == s.response_ids and row["response_mask"].tolist() == s.response_mask
        assert row["loss_mask"].tolist() == s.response_mask and row["input_ids"].tolist() == s.prompt_ids + s.response_ids
        assert row["rollout_log_probs"].tolist() == pytest.approx(s.response_logprobs) and row["rollout_log_probs"].dtype == torch.float32
        assert row["rm_scores"][-1].item() == s.score and float(row["rm_scores"][:-1].abs().sum()) == 0.0
        assert row["position_ids"].shape == (4, len(s.prompt_ids) + len(s.response_ids))
        assert set(row) == set(template_row(r))                                                      # exactly the fields of a normal row: the batch's field set does not change
        assert row["extra_info"] == {"qid": s.qid} and row["global_steps"] == 7 and row["extra_fields"]["reward_extra_info"]["strict"] == s.score
    assert tq.rows["uq0_8_0"]["multi_modal_inputs"]["pixel_values"].equal(tq.rows[r.key]["multi_modal_inputs"]["pixel_values"]) and tq.rows["uq0_8_0"]["multi_modal_inputs"] is not tq.rows[r.key]["multi_modal_inputs"]
    assert tq.rows[r.key]["responses"].tolist() == r.response_ids                                    # the normal row is untouched


def test_position_ids_are_the_templates_prefix_plus_a_linear_continuation():
    kit, rolls = make_world(n_q=1, n_normal=2)
    r = rolls[0]
    tq, samples, keys, tags, ok, failed, _ = stage(kit, rolls, [instr("route", "q0", k=1), instr("judge", "q0", k=1, j=1, source={"uid": r.uid, "session_id": 0}, iid="M2")])
    tpl = tq.rows[r.key]["position_ids"]
    for key, s in zip(keys, ok):
        pos = tq.rows[key]["position_ids"]
        assert pos[:, :s.cut].equal(tpl[:, :s.cut])
        steps = torch.arange(1, pos.shape[1] - s.cut + 1)
        assert pos[:, s.cut:].equal(tpl[:, s.cut - 1:s.cut] + steps.unsqueeze(0))                    # +1 per token in all four rows
        assert pos.dtype == tpl.dtype
    with pytest.raises(ValueError):
        P.extend_position_ids(tpl, 0, 10)
    assert P.extend_position_ids(tpl[0], 5, 9).tolist() == list(range(9))                           # [L] ids too


def test_a_row_that_cannot_be_built_is_skipped_and_reported_without_using_a_session_id():
    kit, rolls = make_world(n_q=1, n_normal=2)
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=2)], Gen(), LIM)
    tq = FakeStoreTQ(rolls)
    del tq.rows[rolls[0].key]["position_ids"]                                                       # the template lacks a required field
    pid, nkeys, ntags = RA.step_keys(None, 7, "train", tq)
    keys, tags, ok, failed = P.inject(samples, step=7, partition_id=pid, tq=tq, to_tensordict=lambda rows: rows, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)))
    assert keys == [] and ok == [] and len(failed) == 2 and "position_ids" in failed[0]["reason"] and tq.puts == []
    samples[0].template_key = rolls[1].key
    keys, tags, ok, failed = P.inject(samples, step=7, partition_id=pid, tq=tq, to_tensordict=lambda rows: rows, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)))
    assert keys == ["uq0_2_0"] and len(failed) == 1                                                  # the skipped one used up no session id


def test_a_put_that_stores_rows_and_then_raises_leaves_no_orphans():
    """the candidate rows are cleared when kv_batch_put fails after storing them"""
    kit, rolls = make_world(n_q=1, n_normal=2)
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=2)], Gen(), LIM)

    class Boom(FakeStoreTQ):
        def kv_batch_put(self, keys, partition_id, fields=None, tags=None):
            super().kv_batch_put(keys, partition_id, fields, tags)
            raise ConnectionError("reply lost")
    tq = Boom(rolls)
    pid, nkeys, ntags = RA.step_keys(None, 7, "train", tq)
    before = set(tq.rows)
    with pytest.raises(ConnectionError):
        P.inject(samples, step=7, partition_id=pid, tq=tq, to_tensordict=lambda rows: rows, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)))
    assert set(tq.rows) == before and set(tq.tags) == before


def test_the_pending_slot_hands_keys_and_tags_to_the_trainer_wrapper_once():
    P.clear()
    P.set_pending(5, ["a_8_0"], [{"pilot": 1}], {"x": 1})
    p = P.take()
    assert p["step"] == 5 and p["keys"] == ["a_8_0"] and p["tags"] == [{"pilot": 1}] and P.take() is None
    P.set_pending(6, [], [])
    assert P.take() is None                                                                          # no rows: nothing pending
    P.set_pending(6, ["b_8_0"], [{}])
    P.clear()
    assert P.take() is None


# ================================================================================================ records and statistics
def test_pilot_trajectories_go_to_their_own_directory_and_no_reader_of_the_training_records_sees_them(tmp_path):
    from cotap.optim import ledger as LV4
    from cotap.train.trajectories import TrajectoryReader, trajectory_dir

    kit, rolls = make_world(n_q=1, n_normal=2)
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=2)], Gen(), LIM)
    for i, s in enumerate(samples):
        s.session_id = 8 + i
    run = tmp_path / "run"
    cfg = SimpleNamespace(run_dir=run)
    td = trajectory_dir(cfg)
    td.mkdir(parents=True)
    normal = {"uid": "uq0", "session_id": 0, "qid": "q0", "global_steps": 7, "training": True, "family": "T4", "modality": "CFP", "strict_score": 0.0, "strict_exact": False, "turns": [], "tools_shown": []}
    (td / "traj_1.jsonl").write_text(json.dumps(normal) + "\n")
    f = P.write_trajectories(run, 7, samples)
    assert f.parent == run / "train" / "pilot_trajectories" and f.parent != td and td not in f.parents                                     # a sibling directory, not inside trajectories/
    recs = [json.loads(l) for l in f.read_text().splitlines()]
    assert len(recs) == 2 and all(r["pilot"] is True and r["training"] is True and r["global_steps"] == 7 and r["pilot_op"] == "route" and r["insertion"] == "after_question" and r["hint"] == HINT for r in recs)
    assert [r["session_id"] for r in recs] == [8, 9] and all(r["uid"] == "uq0" and r["from_rollout"] is None and r["pilot_k"] == 2 for r in recs)
    # the readers
    assert [r["session_id"] for r in TrajectoryReader(td).take(7)] == [0]
    lv = LV4.Ledger(lambda s: ["q0"], lambda s: None, None, td, LV4.CardLines(), rollouts=8)
    lv.load_history(7)
    assert [e["session_id"] for e in lv.steps[7].E["q0"]] == [0]
    # and the judge insertion label
    j = [s for s in P.generate_pilots(kit, rolls, [instr("judge", "q0", k=1, j=1, source={"uid": rolls[0].uid, "session_id": 0})], Gen(), LIM)[0]]
    j[0].session_id = 10
    rec = json.loads(P.write_trajectories(run, 7, j).read_text().splitlines()[-1])
    assert rec["insertion"] == "after_last_tool_output" and rec["from_rollout"] == 1 and rec["from_source"] == {"uid": rolls[0].uid, "session_id": 0}


def test_step_statistics_by_operator_and_against_the_questions_normal_mean():
    kit, rolls = make_world(n_q=2, n_normal=4, letters={("q0", 0): "B", ("q0", 1): "B"})            # q0: 2 of 4 normal answers right (mean .5); q1: none (mean 0)
    ins = [instr("explore", "q0", k=2, iid="M1"), instr("route", "q1", k=1, iid="M2"), instr("judge", "q0", k=1, j=1, source={"uid": "uq0", "session_id": 2}, iid="M3")]
    samples, drops, gs = P.generate_pilots(kit, rolls, ins, Gen(letter="B"), LIM)
    st = P.step_stats(samples, rolls, drops, gs)
    assert st["pilots"] == 4 and st["by_operator"]["explore"]["count"] == 2 and st["by_operator"]["route"]["count"] == 1 and st["by_operator"]["judge"]["count"] == 1
    assert st["by_operator"]["explore"]["mean_score"] == 1.0 and st["by_operator"]["explore"]["mean_minus_normal_mean"] == pytest.approx(0.5)
    assert st["by_operator"]["route"]["mean_minus_normal_mean"] == pytest.approx(1.0) and st["mean_score"] == 1.0 and st["mean_minus_normal_mean"] == pytest.approx((0.5 + 0.5 + 1.0 + 0.5) / 4)
    assert st["dropped"] == 0 and st["questions"] == 2 and st["generation"]["generated"] == 4 and st["tool_attempts_dropped"] == 0
    assert P.step_stats([], rolls, [], {})["mean_score"] is None


def test_w_distribution_from_the_actors_summed_metrics():
    m = {"actor/pilot_n": 100.0, "actor/pilot_pi_sum": 80.0, **{f"actor/pilot_pibin_{i}": v for i, v in enumerate([5, 5, 10, 10, 10, 10, 50])}}
    w = P.w_stats(m)
    assert w["mean_pi"] == pytest.approx(0.8) and w["mean_shaping_weight"] == pytest.approx(0.0)
    assert w["share_pi_lt_0.1"] == pytest.approx(0.1) and w["share_pi_lt_0.5"] == pytest.approx(0.3) and w["share_pi_ge_0.9"] == pytest.approx(0.5)
    assert sum(w["bins"].values()) == pytest.approx(1.0) and P.w_stats({})["pilot_tokens_in_loss"] == 0.0


# ================================================================================================ position ids against the real processor's get_rope_index
PROC = os.path.join(os.environ.get("COTAP_MODELS", "/nonexistent"), "Qwen3.5-4B")


@pytest.mark.skipif(not os.path.isdir(PROC), reason="needs the Qwen3.5-4B processor under COTAP_MODELS")
def test_extended_position_ids_equal_the_real_processors_get_rope_index():
    pytest.importorskip("transformers")
    from PIL import Image
    from verl.utils.tokenizer import hf_processor

    from cotap.env.token_stream import MMTokenStream

    proc = hf_processor(PROC)
    assert proc is not None and hasattr(proc, "get_rope_index")
    stream = MMTokenStream(proc, enable_thinking=False)
    img = Image.new("RGB", (448, 336), (120, 60, 30))
    msgs = [{"role": "system", "content": "You are a tester."}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is in the picture? Answer with a letter."}]}]
    collapsed = stream.initial(msgs, None)
    inp = proc(text=[proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)], images=[img], return_tensors="pt")
    prompt = inp["input_ids"][0]
    assert int((prompt == stream.image_pad_id).sum()) > 1 and collapsed.count(stream.image_pad_id) == 1                    # the processor expands the placeholder
    mm = {"image_grid_thw": inp["image_grid_thw"]}
    tok = proc.tokenizer
    tail_a = tok("<tool_call>\n<function=tool_a>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nresult one\n</tool_response><|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    tail_b = tok("Final answer: B<|im_end|>", add_special_tokens=False)["input_ids"]
    full_a = torch.cat([prompt, torch.tensor(tail_a)])
    pos_a = P.rope_reference(proc, full_a, mm)                                                         # what the agent loop stores for a normal answer
    assert pos_a.shape == (4, len(full_a))
    # (1) explore / route: the same prompt, another continuation of ANOTHER length
    full_b = torch.cat([prompt, torch.tensor(tail_a[:7] + tail_b + tail_a[3:])])
    ext = P.extend_position_ids(pos_a, len(prompt), len(full_b))
    assert ext.equal(P.rope_reference(proc, full_b, mm)), "explore / route: the linear continuation differs from get_rope_index"
    # (2) judge: the stored sequence up to a cut inside the response, then new tokens
    cut = len(prompt) + 10
    full_c = torch.cat([full_a[:cut], torch.tensor(tail_b * 3)])
    ext_c = P.extend_position_ids(pos_a, cut, len(full_c))
    assert ext_c.equal(P.rope_reference(proc, full_c, mm)), "judge: the linear continuation differs from get_rope_index"
    assert pos_a[:, :cut].equal(P.rope_reference(proc, full_c, mm)[:, :cut])
    # (3) build_row cross-checks with the processor and raises on a corrupted row
    r_ids = full_a[len(prompt):].tolist()
    smp = P.PilotSample(instr={"id": "M1", "op": "route", "k": 1, "hint": "h"}, index=0, uid="u", qid="q", template_key="k", prompt_ids=prompt.tolist(), response_ids=tail_b, response_mask=[1] * len(tail_b),
                        response_logprobs=[-0.1] * len(tail_b), cut=len(prompt), score=1.0, traj={}, n_turns=2)
    tpl = {"prompts": prompt, "responses": torch.tensor(r_ids), "response_mask": torch.ones(len(r_ids), dtype=torch.long), "rollout_log_probs": torch.zeros(len(r_ids)), "rm_scores": torch.zeros(len(r_ids)),
           "input_ids": full_a, "loss_mask": torch.ones(len(r_ids), dtype=torch.long), "position_ids": pos_a, "uid": "u", "session_id": 0, "multi_modal_inputs": mm}
    row = P.build_row(tpl, smp, 8, proc)
    assert row["position_ids"].equal(P.rope_reference(proc, row["input_ids"], mm))
    bad = dict(tpl, position_ids=pos_a.clone())
    bad["position_ids"][1, len(prompt) - 1] += 1                                                          # a template whose position ids are wrong at the last prompt token
    with pytest.raises(ValueError, match="get_rope_index"):
        P.build_row(bad, smp, 8, proc)

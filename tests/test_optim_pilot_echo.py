"""Pilot sampling and training side: the no-mention sentence at sampling only and the echo mask on generated text; CPU only."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from cotap.optim import pilot as P  # noqa: E402
from cotap.train import rollout_access as RA  # noqa: E402
from tests.optim_toys import HINT, LIM, FakeStoreTQ, Gen, call, finalize, instr, make_world, text_of  # noqa: E402

SENT = P.NO_MENTION

# ---- the rule on text
HINT6 = "For a grading question call the lesion counter and compare hemorrhages with exudates before you answer"


def spans_text(text, hint=HINT6):
    return [text[a:b] for a, b in P.echo_spans(text, hint)]


@pytest.mark.parametrize("phrase", ["hint", "Hints", "guidance", "the guideline given", "guidelines given", "an instruction", "instructions", "as suggested", "AS ADVISED", "the note", "the notes",
                                    "according to the guidance", "According to the hint", "according to the instruction", "according to the note", "according to the advice", "according to the given",
                                    "according to the recommendation", "according to the recommendations", "according to the suggestion", "according to the suggestions", "according to the rules given",
                                    "according to the rule above", "according to the rules above", "according to the above", "according to the above guidance", "the above guidance", "above guidance",
                                    "as recommended", "As Recommended", "the rule given", "the rules above", "according to the provided"])
def test_the_lexicon_marks_the_sentence(phrase):
    text = f"The lesion count is high, {phrase} here. Moderate NPDR is the answer."
    assert spans_text(text) == [f"The lesion count is high, {phrase} here."]


@pytest.mark.parametrize("phrase", ["hinted", "a hinterland", "guidances", "misinstruction", "the footnote", "according to the ETDRS scale", "according to the lesion counts", "the noted lesions", "as suggestive", "according to the ETDRS scale", "according to the ICDR recommendations", "according to the AAO guidelines", "according to the grading rules of the ICDR",
                                    "according to the recommended threshold", "the recommended dose", "according to the aboveground", "a rule of thumb", "the rules of the game"])
def test_the_lexicon_matches_whole_words_only(phrase):
    assert spans_text(f"The scan shows {phrase} in the macula.") == []


def test_a_run_of_six_words_shared_with_the_hint_marks_the_sentence_and_five_do_not():
    six = "I will call the lesion counter and compare hemorrhages."            # 'call the lesion counter and compare' = 6 consecutive hint words
    five = "I will call the lesion counter and then look."                       # 'call the lesion counter and' = 5
    assert spans_text(six) == [six] and spans_text(five) == []
    assert spans_text("CALL THE LESION COUNTER AND COMPARE, ok.") == ["CALL THE LESION COUNTER AND COMPARE, ok."]          # case-insensitive, punctuation does not matter
    assert spans_text("call the lesion counter, and compare things.") == ["call the lesion counter, and compare things."]  # punctuation inside the run is not a word


def test_only_the_echo_sentence_is_marked_sentences_split_at_dot_bang_question_mark_and_newline():
    text = "The macula looks swollen. Call the lesion counter and compare hemorrhages! Is that clear?\nAccording to the guidance I choose B\nFinal."
    assert spans_text(text) == [" Call the lesion counter and compare hemorrhages!", "According to the guidance I choose B\n"]          # (a sentence keeps its leading space and its terminator)


def test_tool_call_markup_and_finalize_arguments_are_never_marked():
    fin = "<tool_call>\n<function=finalize>\n<parameter=answer>\nB\n</parameter>\n</function>\n</tool_call>"
    text = "According to the guidance the answer is B. " + fin
    flags = P.echo_token_flags(list(text), HINT6)                                  # one token per character
    cut = text.index("<tool_call>")
    assert all(flags[:cut - 1]) and not any(flags[cut:])                          # the sentence is masked, every character of the call is not
    odd = "<tool_call><function=hint_lookup><parameter=q>the hint guidance instruction</parameter></function></tool_call>"
    assert P.echo_spans(odd, HINT6) == [] and not any(P.echo_token_flags(list(odd), HINT6))                   # a lexicon word INSIDE a call is not a reference
    unclosed = "ok. <tool_call><function=tB> guidance hint"
    assert not any(P.echo_token_flags(list(unclosed), HINT6)[unclosed.index("<tool_call>"):])
    both = "As advised, I call it. <tool_call><function=tB></function></tool_call> The hint said so."
    sp = spans_text(both)
    assert sp == ["As advised, I call it.", " The hint said so."]
    assert not any(P.echo_token_flags(list(both), HINT6)[both.index("<tool_call>"):both.index("</tool_call>") + 12])
    assert not any(P.echo_token_flags(["hint guidance.", "<|im_end|>"], HINT6)[1:])                              # a special token is never masked


# ---- on a sample
def mk_sample(ids, mask):
    return P.PilotSample(instr={"id": "M1", "op": "judge", "k": 1, "hint": "h"}, index=0, uid="u", qid="q", template_key="k", prompt_ids=[1], response_ids=list(ids), response_mask=list(mask),
                         response_logprobs=[-0.1] * len(ids), cut=1, score=0.0, traj={}, n_turns=1)


def test_apply_echo_mask_masks_generated_echo_tokens_only_and_keeps_prefix_and_outputs_at_zero():
    prefix = "According to the guidance wrong prefix."                         # a copied judge prefix: mask 0, however echo-like
    tool_out = "<tool_response>hint guidance</tool_response>"
    gen = "As advised I pick B. " + "<tool_call><function=finalize><parameter=answer>B</parameter></function></tool_call>"
    ids = [ord(c) for c in prefix + tool_out + gen]
    mask = [0] * (len(prefix) + len(tool_out)) + [1] * len(gen)
    s = mk_sample(ids, mask)
    n = P.apply_echo_mask(s, lambda t: "".join(chr(i) for i in t), "unrelated hint text")
    start = len(prefix) + len(tool_out)
    assert n == len("As advised I pick B.") and s.echo_masked == n and s.n_generated == len(gen) and s.n_trained == len(gen) - n
    assert s.response_mask[:start] == [0] * start                                  # the prefix and the tool output: untouched (0 before, 0 after)
    assert s.response_mask[start:start + n] == [0] * n and s.response_mask[start + n:start + n + 1] == [1]                      # the space after the terminator stays a trained token
    assert s.response_mask[start + len(gen) - len("<tool_call><function=finalize><parameter=answer>B</parameter></function></tool_call>"):] == [1] * len("<tool_call><function=finalize><parameter=answer>B</parameter></function></tool_call>")


# ---- run_pilot
class EchoGen(Gen):
    """turn 1: an echo sentence + the call to tB; turn 2: finalize B"""
    def __call__(self, ids, image, sampling):
        ctx = text_of(ids)
        with self.lock:
            self.calls.append({"ctx": ctx, "sampling": dict(sampling), "image": image})
        out = ("Per the guidance, the lesion counter is needed. We use the grade tool then compare. " + call("tB")) if ctx.count("<tool_response>") == 0 else ("According to the hint it is B. " + finalize("B"))
        return [ord(c) for c in out], [self.lp] * len(out)


def test_the_no_mention_sentence_ends_the_hint_at_sampling_and_is_not_in_the_training_sample():
    kit, rolls = make_world()
    r = rolls[0]
    for op in ("explore", "route"):
        gen = Gen()
        s = P.run_pilot(kit, r, instr(op), gen, LIM, no_mention=True)
        assert "QUESTION q0\n\nGuidance: " + HINT + " " + SENT in gen.calls[0]["ctx"] and gen.calls[0]["ctx"].count(SENT) == 1                # sampling: the hint, then the sentence
        train = text_of(s.prompt_ids + s.response_ids)
        assert "HINTTXT" not in train and "Apply this guidance" not in train and "Guidance" not in train and s.prompt_ids == r.prompt_ids          # the training context holds none of it
        plain = Gen()
        P.run_pilot(kit, r, instr(op), plain, LIM)
        assert SENT not in plain.calls[0]["ctx"]                                                                                                  # off (default): unchanged
    gen = Gen()
    s = P.run_pilot(kit, r, instr("judge", j=1, source={"uid": r.uid, "session_id": 0}), gen, LIM, no_mention=True)
    ctx = gen.calls[0]["ctx"]
    assert ctx.endswith("<tool_response>Guidance: " + HINT + " " + SENT + "\n" + P.JUDGE_ANSWER_NOW + "</tool_response>")                       # the end of the hint message, before the answer-now sentence
    train = text_of(s.prompt_ids + s.response_ids)
    assert "HINTTXT" not in train and "Apply this guidance" not in train and "Guidance" not in train and s.response_ids[:r.obs_segs()[-1].end] == r.response_ids[:r.obs_segs()[-1].end]


def test_the_echo_mask_in_run_pilot_masks_the_echo_sentences_but_not_the_calls_or_the_answer():
    kit, rolls = make_world()
    r = rolls[0]
    off = P.run_pilot(kit, r, instr("route"), EchoGen(), LIM)
    on = P.run_pilot(kit, r, instr("route"), EchoGen(), LIM, echo_mask=True)
    assert off.echo_masked == 0 and on.echo_masked > 0 and off.response_ids == on.response_ids and off.n_generated == on.n_generated
    txt = text_of(on.response_ids)
    masked = "".join(ch for ch, m, m0 in zip(txt, on.response_mask, off.response_mask) if m0 and not m)
    assert masked == "Per the guidance, the lesion counter is needed. We use the grade tool then compare.According to the hint it is B."          # turn 1: lexicon + 6-word run; turn 2: lexicon
    assert "We use the grade tool then compare." in masked and "According to the hint it is B." in masked and "<" not in masked                      # (ii) the 6-word run, (i) the lexicon; no markup
    segs = RA.segments_from_mask(on.response_mask)
    kept = "".join(txt[sg.start:sg.end] for sg in segs if sg.kind == "gen")
    assert call("tB") in kept and finalize("B") in kept                                                                                           # the call and the finalize arguments are trained
    assert on.score == 1.0 and on.n_trained == off.n_generated - on.echo_masked
    jd = P.run_pilot(kit, r, instr("judge", j=1, source={"uid": r.uid, "session_id": 0}), EchoGen(), LIM, echo_mask=True)
    n = r.obs_segs()[-1].end
    assert jd.response_mask[:n] == [0] * n                                                                                                        # the copied judge prefix stays 0


def test_the_stage_passes_the_flags_the_rows_carry_the_masked_mask_and_the_stats_report_the_share(tmp_path):
    kit, rolls = make_world(n_q=1, n_normal=2)
    samples, drops, st = P.generate_pilots(kit, rolls, [instr("route", "q0", k=2)], EchoGen(), LIM, no_mention=True, echo_mask=True)
    assert st["no_mention"] is True and st["echo_mask"] is True and all(s.echo_masked > 0 for s in samples)
    tq = FakeStoreTQ(rolls)
    pid, nkeys, ntags = RA.step_keys(None, 7, "train", tq)
    keys, tags, ok, failed = P.inject(samples, step=7, partition_id=pid, tq=tq, to_tensordict=lambda rows: rows, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)))
    assert failed == [] and len(keys) == 2
    for key, s in zip(keys, ok):
        row = tq.rows[key]
        assert row["response_mask"].tolist() == s.response_mask and row["loss_mask"].tolist() == s.response_mask and sum(s.response_mask) == s.n_trained
        assert row["rollout_log_probs"].tolist() == pytest.approx(s.response_logprobs) and len(row["responses"]) == len(s.response_mask)
    stats = P.step_stats(ok, rolls, drops, st)
    e = stats["echo_mask"]
    assert e["masked_tokens"] == sum(s.echo_masked for s in ok) > 0 and e["generated_tokens"] == sum(s.n_generated for s in ok) and 0 < e["share"] < 1
    assert e["by_operator"]["route"] == pytest.approx(e["share"]) and e["by_operator"]["explore"] is None and stats["by_operator"]["route"]["echo_masked_share"] == pytest.approx(e["share"])
    assert stats["by_operator"]["route"]["generated_tokens"] == e["generated_tokens"]
    rec = json.loads(P.write_trajectories(tmp_path / "run", 7, ok).read_text().splitlines()[0])
    assert rec["response_tokens_echo_masked"] == ok[0].echo_masked and rec["response_tokens_generated"] == ok[0].n_generated

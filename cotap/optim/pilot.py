"""Pilot rollouts: the policy optimizer's lever is a PILOT INSTRUCTION per question of the step (explore / route / judge, k extra answers, a hint).

One step (run by the training loop with the replicas awake and the pre-update weights; this module needs no verl except the TransferQueue calls):

    1. ``generate``      for every instruction k pilot answers are SAMPLED (temperature 1, top_p 1, top_k -1, no seed: the training sampler) through the environment, with the per-token
                         log-probs of the hint context kept:
                           explore / route  the hint is appended to the question (``policy_io.question_prompt_ids``), the answer is generated from the start (it may call tools);
                           judge            the cited WRONG answer is replayed to its last real tool output, the hint is added there as one more tool message (``policy_io.with_hint``), tools are
                                            forbidden (a pilot that tries one is dropped), the policy writes its own judgement and answer.
    2. the training sample of a pilot (what the actor sees): the question WITHOUT the hint.  explore / route: the stored prompt of the question's normal answers, response = the generated
       tokens (mask 1) and the tool outputs (mask 0).  judge: the stored prompt and the stored response up to the end of the last tool output (mask 0, log-prob 0) followed by the
       continuation (mask 1).  Nothing of the hint appears in it.
    3. ``inject``        the rows are put into the TransferQueue like verl's own padding rows (padding_utils.upsample_batch_to_divisible_size): the fields of a normal answer of the same
                         question are copied and replaced (prompts, responses, response_mask, rollout_log_probs = the log-probs WITH the hint, rm_scores, input_ids, loss_mask, position_ids,
                         session_id, ...).  uid = the question's uid, session_id = 8, 9, ...; tags: global_steps = this step, pilot = 1.  ``set_pending`` hands keys and tags to the trainer
                         wrapper (cotap/train/pilot_hook.py) that appends them to the step's batch meta before ``_balance_batch``.
    4. the update: standard GRPO over the 8 + k answers of a question, the policy-shaping weight on the pilot rows only (loss cotap_pilot, cotap/train/loss.py), ONE optimizer step.

Expansion: the instructions the policy optimizer writes are the BASE jobs, generated exactly as above.  Then the program applies every instruction's hint to the OTHER questions of the same
type in the step (``plan_expansion``): explore / route, one answer per other question of the type that has a usable normal answer; judge, one continued answer per other question of the type,
from its first (by session id) wrong answer that called one of the instruction's tools and has a replayable last tool output.  Round-robin over the instructions, targets in the ledger order of
the questions, under the per-question cap (base + expansion) and the per-step cap.  An expanded pilot answer joins ITS question's group; loss, hint removal and weighting are the base pilots' own.

Pilot trajectory records go to ``<run>/train/pilot_trajectories/`` (never ``trajectories/``: every reader of the training records, the ledger, the call statistics and the tool optimizer reads
only that directory), with ``pilot: true``.  Nothing here changes a normal answer.
"""
from __future__ import annotations

import collections
import copy
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from cotap.optim import policy_io
from cotap.train.rollout_access import Rollout

OPS = ("explore", "route", "judge")
# A judge continuation must not call a tool.  The judge hint message ends with the answer-now sentence of the protocol's own final prompt (cotap/env/agent_env.py: "[env] You have used all
# {t} turns. Please give your answer now: call finalize with the option letter(s).") without its turn-count clause, which would not be true here.  It is part of the hint message, so it is
# not in the training sample either.
JUDGE_ANSWER_NOW = "[env] Please give your answer now: call finalize with the option letter(s)."
# At SAMPLING only, this sentence ends the hint (explore / route: the end of the hint after the question; judge: the end of the hint message, before JUDGE_ANSWER_NOW).  The training context
# removes the whole hint, the sentence with it.
NO_MENTION = "Apply this guidance directly; do not mention, quote or refer to it in your answer."
ECHO_WORDS = 6                                # a generated sentence sharing a run of this many consecutive words with the hint is an echo
ECHO_LEXICON = re.compile(
    r"\b(?:hints?|guidance|(?:the )?above guidance|guidelines? given|instructions?|as suggested|as advised|as recommended|the notes?|rules? (?:given|above)|"
    r"according to the (?:hints?|guidance|instructions?|notes?|advice|suggestions?|recommendations?|rules? (?:given|above)|above(?: guidance)?|given|provided))\b", re.I)
DEFAULT_PER_QUESTION = 4                     # the caps of the run config (pilot_max_per_question / pilot_max_per_step); the loop passes its own
DEFAULT_PER_STEP = 48
INSERTION = {"explore": "after_question", "route": "after_question", "judge": "after_last_tool_output"}
DIR_NAME = "pilot_trajectories"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}     # the training sampler (temperature / top_p / top_k of the run, repetition_penalty 1.0); no seed


def trajectory_dir(run_dir: Any) -> Path:
    """where the pilot trajectory records go (NOT ``train/trajectories``)."""
    return Path(run_dir) / "train" / DIR_NAME


# =========================================================================== one pilot answer
@dataclass
class PilotSample:
    instr: Dict[str, Any]                 # the pilot instruction (communication.model_pilots)
    index: int                            # 0 .. k - 1 within the instruction
    uid: str
    qid: str
    template_key: str                     # TransferQueue key of the normal answer whose fields are copied (judge: the cited answer)
    prompt_ids: List[int]                 # the NO-hint prompt (the stored one)
    response_ids: List[int]
    response_mask: List[int]
    response_logprobs: List[float]        # log-probs of the generated tokens in the HINT context; 0.0 where the mask is 0
    cut: int                              # first sequence position (prompt included) that is not a copy of the template's sequence: the position ids are extended from here
    score: float
    traj: Dict[str, Any]
    n_turns: int
    dropped: Optional[str] = None         # reason: such a sample is not injected (judge: a tool call was tried)
    session_id: Optional[int] = None
    seconds: float = 0.0
    expanded: bool = False                # False: a base job (the instruction's own question / cited answer); True: the program applied the instruction to another question of its type
    target_qid: str = ""                  # the question whose group the pilot answer joins (= qid; the instruction's own question for a base job)
    source: Optional[Dict[str, Any]] = None   # {"uid", "session_id"} of the normal answer the pilot started from (the question's first usable answer, or the continued wrong answer)
    echo_masked: int = 0                  # generated tokens whose loss mask the echo rule set to 0 (``response_mask`` is the mask AFTER it; the copied judge prefix was 0 already)

    @property
    def op(self) -> str:
        return self.instr["op"]

    @property
    def instruction(self) -> str:
        return str(self.instr["id"])

    @property
    def n_generated(self) -> int:
        """generated tokens (the ones the model wrote: mask 1, plus the ones the echo rule took out of the loss)"""
        return int(sum(self.response_mask)) + int(self.echo_masked)

    @property
    def n_trained(self) -> int:
        return int(sum(self.response_mask))


def episode_extra_info(traj: Mapping[str, Any], score: float) -> Dict[str, float]:
    """``reward_extra_info`` of a pilot answer, built like the agent loop's (same keys; ``hinted`` stays 0)."""
    return {"strict": score, "exact": float(score >= 1.0), "lenient": float(traj.get("lenient_score") or 0.0),
            "finalize": float(str(traj.get("answer_source")).startswith("finalize")), "format_ok": float(bool(traj.get("format_ok"))), "truncated": float(bool(traj.get("truncated"))),
            "n_calls": float(traj.get("n_calls") or 0), "n_skill_calls": float(traj.get("n_skill_calls") or 0), "n_invalid": float(traj.get("n_invalid") or 0),
            "n_alias": float(traj.get("n_alias_resolved", 0) or 0), "reminder": float(bool(traj.get("reminder_used"))), "final_prompt": float(bool(traj.get("final_prompt_used"))),
            "n_turns": float(traj.get("n_turns") or 0), "cost_s": float(traj.get("cost_s") or 0.0),
            "hinted": 0.0}


def tries_a_tool(text: str, env: Any) -> bool:
    """does the generated turn contain a tool call other than finalize?  Parsed with the environment's own parser BEFORE the turn is handed to the environment, so a forbidden call is never executed."""
    from cotap.env.tool_calls import parse_tool_calls

    calls, _err = parse_tool_calls(text, getattr(env, "tools", None))
    return any(str(c.get("name")) != "finalize" for c in calls)


# =========================================================================== the echo mask
_PROTECTED = re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)|<function=[^>]*>.*?(?:</function>|\Z)|<\|[^|<>]*\|>", re.S)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?\n]*")


def words_of(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def protected_spans(text: str) -> List[Tuple[int, int]]:
    """the character spans that are never masked: tool-call markup with everything inside it (the call's name, its arguments, finalize's answer), up to the end of the text for an unclosed one, and special tokens such as <|im_end|>."""
    return [(m.start(), m.end()) for m in _PROTECTED.finditer(text)]


def echo_spans(text: str, hint: str) -> List[Tuple[int, int]]:
    """the character spans of the SENTENCES of ``text`` (split at . ! ? and newline; a sentence keeps its terminator) that (i) contain an explicit reference to the guidance (``ECHO_LEXICON``:
    hint, guidance, the above guidance, guideline given, instruction, as suggested / advised / recommended, the note, rule(s) given / above, according to the hint / guidance / instruction / note / advice / suggestion(s) / recommendation(s) / rule(s) given or above / the above / given / provided; case-insensitive,
    whole words) or (ii) share a run of at least ``ECHO_WORDS`` consecutive words (letters and digits, lower-cased) with the hint text.  Tool-call markup is cut out first (``protected_spans``): the
    sentences are those of the text between the calls, so a call is never part of an echo sentence."""
    hw = words_of(hint)
    grams = {tuple(hw[i:i + ECHO_WORDS]) for i in range(len(hw) - ECHO_WORDS + 1)}
    out: List[Tuple[int, int]] = []
    pos = 0
    pieces = [(a, b) for a, b in protected_spans(text)] + [(len(text), len(text))]
    for a, b in pieces:
        for m in _SENTENCE.finditer(text, pos, a):
            sent = m.group(0)
            w = words_of(sent)
            if ECHO_LEXICON.search(sent) or any(tuple(w[i:i + ECHO_WORDS]) in grams for i in range(len(w) - ECHO_WORDS + 1)):
                out.append((m.start(), m.end()))
        pos = b
    return out


def echo_token_flags(pieces: Sequence[str], hint: str) -> List[bool]:
    """per token of ONE generated turn (``pieces``: the text of each token): True where the token lies in an echo sentence (any overlap) and not in protected markup; empty pieces (special tokens) are False."""
    text = "".join(pieces)
    echo, prot = echo_spans(text, hint), protected_spans(text)
    flags: List[bool] = []
    x = 0
    for pc in pieces:
        y = x + len(pc)
        hit = y > x and any(x < b and y > a for a, b in echo) and not any(x < b and y > a for a, b in prot)
        flags.append(bool(hit))
        x = y
    return flags


def apply_echo_mask(sample: PilotSample, decode: Callable[[Sequence[int]], str], hint: str) -> int:
    """set the loss mask of the echo tokens of the generated turns of ``sample`` to 0 (the copied judge prefix and the tool outputs are 0 already) -> the number of tokens masked.  A generated turn = a run of
    mask-1 tokens; each token is decoded on its own, so the character offsets agree with the text the sentences are cut from."""
    ids, mask = sample.response_ids, list(sample.response_mask)
    n, i = 0, 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        flags = echo_token_flags([decode([t]) for t in ids[i:j]], hint)
        for k, f in enumerate(flags):
            if f:
                mask[i + k] = 0
                n += 1
        i = j
    sample.response_mask = mask
    sample.echo_masked += n
    return n


def run_pilot(kit: Any, r: Rollout, instr: Mapping[str, Any], generate: Callable[[List[int], Any, Dict[str, Any]], Tuple[Sequence[int], Sequence[float]]], limits: policy_io.Limits,
              no_mention: bool = False, echo_mask: bool = False) -> PilotSample:
    """ONE pilot answer.  ``no_mention``: ``NO_MENTION`` ends the hint the policy SEES (sampling only; the training sample never holds the hint); ``echo_mask``: ``apply_echo_mask`` on the result.  ``r`` supplies the question (explore / route: any usable normal answer of the question) or the cited wrong answer (judge).  ``generate(ids, image, sampling) -> (token ids,
    their log-probs)`` is the injected, thread-safe LLM call (``policy_io.make_generate_lp``).  The generation loop steps the environment, appends the observation tokens to the stream and keeps the response / context
    budgets, recording the tokens, the mask and the log-probs.  Raises ValueError (prompt / prefix mismatch), ``policy_io.NoRoom`` or the generate call's errors."""
    t0 = time.time()
    op, hint = instr["op"], str(instr["hint"])
    shown = hint + " " + NO_MENTION if no_mention else hint            # the hint as the policy sees it while sampling
    image = kit.image(r.image_path)
    env = kit.start_env(r)
    forbid = op == "judge"
    if forbid:
        k = policy_io.last_tool_obs_index(r)
        if k is None:
            raise ValueError("judge: the cited answer has no tool output")
        gens, obss = r.gen_segs(), r.obs_segs()
        obs, role = None, "tool"
        for g in gens[:k + 1]:
            obs, _done = env.step_text(kit.decode(r.response_ids[g.start:g.end]))
            role = env.obs_role
        seg = obss[k]
        prefix = r.ids[:r.prompt_len + seg.start]
        plain = prefix + kit.stream.append_obs(prefix, list(obs), role, env.tools)
        if plain != r.ids[:r.prompt_len + seg.end]:
            raise ValueError("judge: the rebuilt tool-output tokens differ from the stored ones")
        hinted = policy_io.with_hint(obs, role, shown)
        hinted[-1] = hinted[-1] + "\n" + JUDGE_ANSWER_NOW                                                      # the answer-now sentence closes the hint message (see JUDGE_ANSWER_NOW)
        ids = prefix + kit.stream.append_obs(prefix, hinted, role, env.tools)                                 # the hint = one more tool message in the last tool group
        resp_ids = list(r.response_ids[:seg.end])                                                              # the copied prefix: NO hint, mask 0, log-prob 0
        mask = [0] * len(resp_ids)
        lps = [0.0] * len(resp_ids)
        cut = r.prompt_len + seg.end
        n_turns = 2 * (k + 1)
        prompt_ids = list(r.prompt_ids)
        resp = len(ids) - r.prompt_len
    else:
        ids = policy_io.question_prompt_ids(kit, r, shown, env)
        resp_ids, mask, lps = [], [], []
        cut = r.prompt_len
        n_turns = 0
        prompt_ids = list(r.prompt_ids)
        resp = 0
    n0 = len(env.turns)
    guard, tried = 0, False
    while not env.done and guard < 4 * kit.max_turns + 8:
        guard += 1
        room = min(limits.response_length - resp, limits.max_model_len - len(ids) - 1)
        if room <= 0:
            raise policy_io.NoRoom(f"no generation budget left (response {resp}/{limits.response_length}, context {len(ids)}/{limits.max_model_len})")
        sampling = dict(SAMPLING, max_tokens=max(1, min(limits.max_tokens_per_turn, room)), logprobs=True)
        g_ids, g_lp = generate(ids, image, sampling)
        g_ids, g_lp = [int(t) for t in g_ids], [float(x) for x in g_lp]
        if len(g_ids) != len(g_lp):
            raise RuntimeError(f"pilot generation returned {len(g_ids)} tokens but {len(g_lp)} log-probs")
        ids += g_ids
        resp += len(g_ids)
        resp_ids += g_ids
        mask += [1] * len(g_ids)
        lps += g_lp
        n_turns += 1
        text = kit.decode(g_ids)
        if forbid and tries_a_tool(text, env):          # a judge continuation that emits a tool call stops AT that call (the tool is NOT executed) and the pilot is dropped
            env.abort("tool_call_forbidden")
            tried = True
            break
        obs, done = env.step_text(text)
        if done:
            break
        add = kit.stream.append_obs(ids, obs, env.obs_role, env.tools)
        if resp + len(add) >= limits.response_length or len(ids) + len(add) >= limits.max_model_len - 8:
            env.abort("response_length")
            break
        ids += add
        resp += len(add)
        resp_ids += list(add)
        mask += [0] * len(add)
        lps += [0.0] * len(add)
        n_turns += 1
    if not env.done:
        env.abort("response_length")
    sc = env.scores()
    score = float(sc["strict_score"] or 0.0)
    if len(resp_ids) > limits.response_length:                         # the training agent loop cuts the response to response_length
        resp_ids, mask, lps = resp_ids[:limits.response_length], mask[:limits.response_length], lps[:limits.response_length]
    traj = env.trajectory()
    sample = PilotSample(instr=dict(instr), index=0, uid=r.uid, qid=r.qid, template_key=str(r.key), prompt_ids=prompt_ids, response_ids=resp_ids, response_mask=mask, response_logprobs=lps, cut=cut,
                         score=score, traj=traj, n_turns=n_turns + 1, dropped="tool_call_forbidden" if tried else None, seconds=round(time.time() - t0, 2),
                         target_qid=r.qid, source={"uid": r.uid, "session_id": r.session_id})
    if echo_mask and not sample.dropped:
        apply_echo_mask(sample, kit.decode, hint)
    return sample


# =========================================================================== the stage: all pilots of a step
def plan_jobs(rollouts: Sequence[Rollout], instrs: Sequence[Mapping[str, Any]]) -> Tuple[List[Tuple[Mapping[str, Any], int, Rollout]], List[Dict[str, Any]]]:
    """-> (jobs (instruction, index, source rollout), drops).  explore / route: the first usable normal answer of the question (by session id; all answers of a question have the same prompt); judge: the
    cited answer, which must be usable and have a real tool output whose stored tokens the replay reproduced.  An instruction without a usable source is dropped as a whole (logged)."""
    by_key = {(r.uid, r.session_id): r for r in rollouts}
    by_q: Dict[str, List[Rollout]] = collections.defaultdict(list)
    for r in sorted(rollouts, key=lambda r: (r.qid, r.session_id)):
        if r.ok and r.replayed and r.key:
            by_q[r.qid].append(r)
    jobs: List[Tuple[Mapping[str, Any], int, Rollout]] = []
    drops: List[Dict[str, Any]] = []
    for ins in instrs:
        src: Optional[Rollout] = None
        why = ""
        if ins["op"] == "judge":
            s = ins.get("source") or {}
            src = by_key.get((str(s.get("uid")), int(s.get("session_id", -1))))
            if src is None or not (src.ok and src.replayed and src.key):
                why, src = "the cited answer is not usable (no tokens / replay disagreed)", None
            elif not replayable_tool_output(src):
                why, src = "the cited answer has no replayable tool output", None
        else:
            rs = by_q.get(str(ins["qid"]))
            if rs:
                src = rs[0]
            else:
                why = "no usable normal answer of the question"
        if src is None:
            drops.append({"id": ins["id"], "op": ins["op"], "qid": ins["qid"], "k": ins["k"], "reason": why})
            continue
        jobs.extend((ins, i, src) for i in range(int(ins["k"])))
    return jobs, drops


def replayable_tool_output(r: Rollout) -> bool:
    """does the answer have a real last tool output whose stored tokens the replay reproduced?  (the judge source check, shared by the base jobs and the expansion)"""
    k = policy_io.last_tool_obs_index(r)
    obss = r.obs_segs()
    return not (k is None or k >= len(obss) or obss[k].tokens_match is False or not obss[k].obs)


def called_tools(r: Rollout) -> set:
    """the names of the tools the answer EXECUTED, per call (``Rollout.exec_names``: a rejected or invalid call of a parallel turn is not in it even when another call of that turn ran).  Without the
    per-call view (token-less tests) the observation-level view is used: the names of the observations that hold real tool output (``obs_real``; without it every observation counts)."""
    out = set()
    if r.exec_names is not None:
        for names in r.exec_names:
            out.update(str(n) for n in names)
        return out
    for k, names in enumerate(r.obs_names):
        if r.obs_real is None or (k < len(r.obs_real) and r.obs_real[k]):
            out.update(str(n) for n in names)
    return out


def type_of(r: Rollout) -> str:
    """the question type as the ledger and the instructions write it ("T4 CFP")."""
    return f"{r.family} {r.modality}"


def question_order(rollouts: Sequence[Rollout], qid_order: Optional[Sequence[str]] = None) -> Tuple[List[str], str]:
    """-> (the step's question ids in the LEDGER order, where that order came from).  The ledger numbers the questions Q1..Qn in the order of the step's rows: that is
    ``qid_order`` when the caller gives it; questions the order does not name follow, sorted by id.  Without ``qid_order`` (the rollouts come back in the transfer queue's uid order, which says nothing about
    the ledger) the order is the sorted question ids and the source says so."""
    present = {r.qid for r in rollouts}
    seen: List[str] = []
    for q in qid_order or ():
        q = str(q)
        if q in present and q not in seen:
            seen.append(q)
    rest = sorted(present - set(seen))
    return seen + rest, ("ledger" if qid_order else "sorted_qid")


def plan_expansion(rollouts: Sequence[Rollout], instrs: Sequence[Mapping[str, Any]], base_jobs: Sequence[Tuple[Mapping[str, Any], int, Rollout]], qid_order: Optional[Sequence[str]] = None,
                   per_question: int = DEFAULT_PER_QUESTION, per_step: int = DEFAULT_PER_STEP) -> Tuple[List[Tuple[Mapping[str, Any], int, Rollout]], Dict[str, Any]]:
    """the EXPANSION jobs -> (jobs (instruction, index, source rollout) in the order they were allocated, info).  Deterministic.

    Targets of an instruction I that has at least one base job (an instruction dropped as a whole is not expanded), on its type X, in the ledger order of the questions:
      explore / route  every OTHER question of type X that has a usable normal answer; the source is that question's first usable normal answer (by session id) -- the base rule.
      judge            every question of type X (the instruction's own too, but never the cited answer itself) that has a WRONG answer (strict score 0) which called at least one of I's tools and has a
                       replayable last tool output (the base judge-source check); the source is the first such answer by session id: at most one expansion answer per (instruction, question).
    Allocation: round-robin over the instructions in the given (final-operations) order, one target each per round, until ``per_step`` is reached (the base jobs count) or no target is left; a question
    that already holds ``per_question`` pilot answers (base + expansion) is skipped.  The expansion job's index continues the instruction's own (k, k + 1, ...)."""
    order, order_src = question_order(rollouts, qid_order)
    by_q: Dict[str, List[Rollout]] = collections.defaultdict(list)
    for r in sorted(rollouts, key=lambda r: (r.qid, r.session_id)):
        if r.ok and r.replayed and r.key:
            by_q[r.qid].append(r)
    qtype = {q: type_of(rs[0]) for q, rs in by_q.items()}
    used: Dict[str, int] = collections.Counter(src.qid for _ins, _i, src in base_jobs)
    base_n: Dict[int, int] = collections.Counter(id(ins) for ins, _i, _src in base_jobs)
    left = int(per_step) - len(base_jobs)
    queues: List[Tuple[Mapping[str, Any], "collections.deque[Rollout]"]] = []
    per_ins: Dict[str, Dict[str, int]] = {}
    for ins in instrs:
        if not base_n.get(id(ins)):
            continue
        cited = ((ins.get("source") or {}).get("uid"), (ins.get("source") or {}).get("session_id")) if ins["op"] == "judge" else None
        targets: List[Rollout] = []
        tools = set(str(t) for t in ins.get("tools") or [])
        for q in order:
            if qtype.get(q) != ins["type"]:
                continue
            if ins["op"] == "judge":
                for r in by_q[q]:                                      # session order
                    if (r.uid, r.session_id) == cited or r.strict_score > 0.0 or not (called_tools(r) & tools) or not replayable_tool_output(r):
                        continue
                    targets.append(r)
                    break
            elif q != str(ins["qid"]):
                targets.append(by_q[q][0])
        queues.append((ins, collections.deque(targets)))
        per_ins[str(ins["id"])] = {"targets": len(targets), "planned": 0}
    out: List[Tuple[Mapping[str, Any], int, Rollout]] = []
    skipped_cap = 0
    progress = True
    while left > 0 and progress:
        progress = False
        for ins, dq in queues:
            while dq and left > 0:
                src = dq.popleft()
                if used[src.qid] >= int(per_question):
                    skipped_cap += 1
                    continue
                out.append((ins, int(ins["k"]) + per_ins[str(ins["id"])]["planned"], src))
                per_ins[str(ins["id"])]["planned"] += 1
                used[src.qid] += 1
                left -= 1
                progress = True
                break
            if left <= 0:
                break
    info = {"order_source": order_src, "per_question": int(per_question), "per_step": int(per_step), "base_jobs": len(base_jobs), "planned": len(out), "per_instruction": per_ins,
            "skipped_question_at_cap": skipped_cap, "step_cap_reached": left <= 0}
    return out, info


_STUCK: List[threading.Thread] = []          # worker threads that were still running when their stage ended (blocked in image loading, the environment, a request): counted in every later stage's stats


def _run_daemon_pool(jobs: Sequence[Any], fn: Callable[[Any], Any], n_workers: int, wait_s: Optional[float], cancel: threading.Event):
    """run ``fn(job)`` for every job on up to ``n_workers`` DAEMON threads (a worker blocked past the stage deadline can neither hold the interpreter at exit nor an executor of a
    later step).  -> (results with None where a job did not finish, [the threads still alive after the wait]).  At the deadline (``wait_s``) ``cancel`` is set: no worker takes a new job."""
    import queue

    q: "queue.Queue[int]" = queue.Queue()
    for i in range(len(jobs)):
        q.put(i)
    results: List[Any] = [None] * len(jobs)
    finished = [False] * len(jobs)
    left = [len(jobs)]
    lock = threading.Lock()
    all_done = threading.Event()
    if not jobs:
        all_done.set()

    def worker() -> None:
        while not cancel.is_set():
            try:
                i = q.get_nowait()
            except queue.Empty:
                return
            r = fn(jobs[i])
            with lock:
                results[i], finished[i] = r, True
                left[0] -= 1
                if left[0] == 0:
                    all_done.set()

    threads = [threading.Thread(target=worker, name=f"pilot-{k}", daemon=True) for k in range(max(1, min(int(n_workers), max(1, len(jobs)))))]
    for t in threads:
        t.start()
    all_done.wait(wait_s)
    cancel.set()
    with lock:
        out = [r if f else None for r, f in zip(results, finished)]
        fin = list(finished)
    for t in threads:
        t.join(0.05)
    return out, fin, [t for t in threads if t.is_alive()]


def generate_pilots(kit: Any, rollouts: Sequence[Rollout], instrs: Sequence[Mapping[str, Any]], generate: Callable[..., Tuple[Sequence[int], Sequence[float]]], limits: policy_io.Limits,
                    request_timeout_s: float = 300.0, stage_deadline_s: float = 900.0, workers: Optional[int] = None, *, expand: bool = False, qid_order: Optional[Sequence[str]] = None,
                    per_question: int = DEFAULT_PER_QUESTION, per_step: int = DEFAULT_PER_STEP, no_mention: bool = False, echo_mask: bool = False
                    ) -> Tuple[List[PilotSample], List[Dict[str, Any]], Dict[str, Any]]:
    """run every instruction's k pilot answers on a pool of daemon threads (each answer is a sequence of turns; the replicas batch the concurrent requests).  A failed pilot (error, timeout, a judge pilot
    that tried a tool) is NOT retried and not injected; it is counted in the returned drops.  -> (samples in (instruction, index) order, drops, stats {jobs, seconds, abandoned, ...}).  Deadlines: each request
    ``request_timeout_s``, the stage ``stage_deadline_s``: what is unfinished then is abandoned, no further request of it is made (``gen`` raises once the stage is cancelled), the workers still alive are
    counted in ``stats["workers_still_alive"]`` and in the NEXT stages' ``stuck_workers_before``.
    The base jobs come first (``plan_jobs``); then, if ``expand`` (config pilot_expand; default False = base jobs only), the expansion jobs (``plan_expansion``: ``qid_order`` = the step's questions in ledger order,
    ``per_question`` / ``per_step`` the caps of the run config).  Samples are in job order: base jobs in (instruction, index) order, then the expansion in allocation order."""
    t0 = time.monotonic()
    _STUCK[:] = [t for t in _STUCK if t.is_alive()]
    stuck_before = len(_STUCK)
    base_jobs, drops = plan_jobs(rollouts, instrs)
    exp_jobs, exp_info = ([], {"enabled": False})
    if expand:
        exp_jobs, exp_info = plan_expansion(rollouts, instrs, base_jobs, qid_order, per_question, per_step)
        exp_info["enabled"] = True
    jobs = [(ins, i, src, False) for ins, i, src in base_jobs] + [(ins, i, src, True) for ins, i, src in exp_jobs]
    deadline = t0 + stage_deadline_s if stage_deadline_s and stage_deadline_s > 0 else None
    req = float(request_timeout_s) if request_timeout_s and request_timeout_s > 0 else None
    cancel = threading.Event()

    def gen(ids: List[int], image: Any, sampling: Dict[str, Any]):
        if cancel.is_set():
            raise TimeoutError("the pilot stage was cancelled (deadline)")
        t = req
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("the pilot stage deadline has passed")
            t = rem if t is None else min(t, rem)
        sp = dict(sampling)
        if t is not None:
            sp["_timeout_s"] = t
        return generate(ids, image, sp)

    def run(job):
        ins, i, src, is_exp = job
        try:
            smp = run_pilot(kit, src, ins, gen, limits, no_mention=no_mention, echo_mask=echo_mask)
            smp.index, smp.expanded = i, is_exp
            return smp, None
        except Exception as exc:    # noqa: BLE001  (counted, never hidden; one failed pilot must not stop the step)
            return None, f"{type(exc).__name__}: {exc}"[:240]

    wait_s = None if deadline is None else max(0.0, deadline - time.monotonic()) + min(5.0, max(0.05, 0.1 * stage_deadline_s))
    results, finished, alive = _run_daemon_pool(jobs, run, int(workers or getattr(kit, "workers", 32)), wait_s, cancel)
    _STUCK.extend(alive)
    samples: List[PilotSample] = []
    n_tried = n_abandoned = 0
    for (ins, i, src, is_exp), res, fin in zip(jobs, results, finished):
        tag = {"id": ins["id"], "op": ins["op"], "qid": ins["qid"], "index": i, "expanded": is_exp, "target_qid": src.qid}
        if not fin:
            n_abandoned += 1
            drops.append(dict(tag, reason="abandoned at the stage deadline"))
            continue
        smp, err = res
        if smp is None:
            drops.append(dict(tag, reason=err))
        elif smp.dropped:
            n_tried += 1
            drops.append(dict(tag, reason=smp.dropped))
        else:
            samples.append(smp)
    stats = {"instructions": len(instrs), "jobs": len(jobs), "jobs_base": len(base_jobs), "jobs_expanded": len(exp_jobs), "generated": len(samples), "dropped": len(drops), "tool_attempts_dropped": n_tried,
             "abandoned": n_abandoned, "workers_still_alive": len(alive), "stuck_workers_before": stuck_before, "expansion": exp_info, "no_mention": bool(no_mention), "echo_mask": bool(echo_mask), "seconds": round(time.monotonic() - t0, 1)}
    return samples, drops, stats


# =========================================================================== position ids
def extend_position_ids(pos: Any, cut: int, total: int) -> Any:
    """the position ids (verl's layout: [4, L] = text row + the 3 M-RoPE rows, or [L]) of a sequence of ``total`` tokens that shares its first ``cut`` tokens (the prompt with the image included) with the
    sequence ``pos`` belongs to, and continues with TEXT ONLY: every row goes on by +1 per token from its value at ``cut - 1`` (the position ids of text after the last image are the running
    maximum + 1, equal in the three vision rows; the text row is the index).  The test compares this with the real processor's ``get_rope_index``."""
    import torch

    flat = pos.dim() == 1
    p = pos.reshape(1, -1) if flat else pos
    if not 0 < cut <= p.shape[-1]:
        raise ValueError(f"extend_position_ids: cut {cut} outside 1..{p.shape[-1]}")
    out = torch.empty((p.shape[0], total), dtype=p.dtype)
    m = min(cut, total)
    out[:, :m] = p[:, :m]
    if total > cut:
        out[:, cut:] = p[:, cut - 1:cut] + torch.arange(1, total - cut + 1, dtype=p.dtype).unsqueeze(0)
    return out.reshape(-1) if flat else out


def rope_reference(processor: Any, input_ids: Any, multi_modal_inputs: Mapping[str, Any]) -> Any:
    """the position ids exactly as verl's agent loop computes them (agent_loop.py ``_compute_position_ids``): ``processor.get_rope_index`` on the sequence, text row prepended -> [4, L]."""
    import torch
    from verl.utils.tokenizer import get_processor_token_id

    ids = input_ids.reshape(1, -1)
    attn = torch.ones_like(ids)
    kw: Dict[str, Any] = {"image_grid_thw": multi_modal_inputs.get("image_grid_thw"), "video_grid_thw": multi_modal_inputs.get("video_grid_thw")}
    mm = torch.zeros_like(ids)
    img, vid = get_processor_token_id(processor, "image"), get_processor_token_id(processor, "video")
    if img is not None:
        mm[0][ids[0] == img] = 1
    if vid is not None:
        mm[0][ids[0] == vid] = 2
    kw["mm_token_type_ids"] = mm
    extra = getattr(processor, "get_rope_index_kwargs", None)
    if extra is not None:
        kw.update(extra(dict(multi_modal_inputs)))
    vision, _ = processor.get_rope_index(input_ids=ids, attention_mask=attn, **kw)
    vision = vision.transpose(0, 1)                                    # (3, 1, L) -> (1, 3, L)
    text = torch.arange(ids.shape[1], dtype=torch.long).reshape(1, 1, -1)
    return torch.cat((text, vision), dim=1)[0]


# =========================================================================== TransferQueue rows
REQUIRED = ("prompts", "responses", "response_mask", "rollout_log_probs", "rm_scores", "input_ids", "position_ids", "loss_mask", "uid", "session_id")


def build_row(template: Mapping[str, Any], sample: PilotSample, session_id: int, processor: Any = None) -> Dict[str, Any]:
    """the fields of one pilot row = a copy of the template row (a normal answer of the same question: uid, extra_info, raw_prompt, multi_modal_inputs, ...) with the sequence fields replaced.  Only keys
    the template has are touched (the batch's field set stays the one of the normal rows).  ``processor`` (optional): the extended position ids are compared with the real ``get_rope_index`` and a
    mismatch raises."""
    import torch

    row: Dict[str, Any] = {}
    for key in template.keys():
        v = template[key]
        row[key] = v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
    miss = [k for k in REQUIRED if k not in row]
    if miss:
        raise KeyError(f"pilot row: the template row has no field(s) {miss}")
    prompts = torch.tensor(sample.prompt_ids, dtype=torch.int64)
    responses = torch.tensor(sample.response_ids, dtype=torch.int64)
    n = len(sample.response_ids)
    if not (n == len(sample.response_mask) == len(sample.response_logprobs)):
        raise ValueError("pilot row: response ids / mask / log-probs differ in length")
    if n == 0 or not any(sample.response_mask):
        raise ValueError("pilot row: no generated token")
    mask = torch.tensor(sample.response_mask, dtype=row["response_mask"].dtype)
    input_ids = torch.cat([prompts, responses], dim=0)
    rm = torch.zeros(n, dtype=row["rm_scores"].dtype)
    rm[-1] = float(sample.score)
    old_pos = row["position_ids"]
    pos = extend_position_ids(old_pos, sample.cut, int(input_ids.shape[0])).to(old_pos.dtype)
    if processor is not None and hasattr(processor, "get_rope_index"):
        ref = rope_reference(processor, input_ids, row.get("multi_modal_inputs") or {})
        if tuple(ref.shape) != tuple(pos.shape) or not torch.equal(ref.to(pos.dtype), pos):
            raise ValueError(f"pilot row: the extended position ids differ from the processor's get_rope_index (shape {tuple(pos.shape)} vs {tuple(ref.shape)})")
    row.update(prompts=prompts, responses=responses, response_mask=mask, loss_mask=mask.clone(), rollout_log_probs=torch.tensor(sample.response_logprobs, dtype=row["rollout_log_probs"].dtype),
               rm_scores=rm, input_ids=input_ids, position_ids=pos)
    sid = row["session_id"]
    row["session_id"] = torch.tensor(int(session_id), dtype=sid.dtype) if isinstance(sid, torch.Tensor) else int(session_id)
    if "num_turns" in row:
        row["num_turns"] = int(sample.n_turns)
    if isinstance(row.get("extra_fields"), dict):
        ef = dict(row["extra_fields"])
        ef["reward_extra_info"] = episode_extra_info(sample.traj, sample.score)
        row["extra_fields"] = ef
    return row


def session_starts(keys_of_step: Sequence[str]) -> Dict[str, int]:
    """{uid: first free session id} from the TransferQueue keys of the step's normal answers ("{uid}_{session}_{index}")."""
    from cotap.train.rollout_access import split_key

    top: Dict[str, int] = {}
    for k in keys_of_step:
        uid, sid, _ = split_key(k)
        top[uid] = max(top.get(uid, -1), sid)
    return {u: v + 1 for u, v in top.items()}


def inject(samples: Sequence[PilotSample], *, step: int, partition_id: str, tq: Any, to_tensordict: Callable[[List[Dict[str, Any]]], Any], keys_of_step: Sequence[str], tags_of: Mapping[str, Mapping[str, Any]],
           processor: Any = None) -> Tuple[List[str], List[Dict[str, Any]], List[PilotSample], List[Dict[str, Any]]]:
    """put the pilot rows into the TransferQueue partition (verl's ``upsample_batch_to_divisible_size`` pattern: ``kv_batch_get`` a sibling, edit its fields, ``kv_batch_put`` with tags).  Rows are
    numbered per question in the order given (session_id = the question's next free session id, 8, 9, ... for 8 normal answers).  -> (keys, tags) in the same order; they are NOT part of the
    trainer's batch meta until the wrapper appends them.  Call it only AFTER the step's normal rollouts were read (rollout_access is strict about keys without a trajectory record).
    A pilot whose row cannot be built (a missing field, the position-id check) is skipped and reported, the others go on.  -> (keys, tags, the samples that were put, [{"id", "op", "qid", "reason"}] of the skipped)."""
    start = session_starts(keys_of_step)
    nxt: Dict[str, int] = dict(start)
    templates: Dict[str, Any] = {}
    keys: List[str] = []
    tags: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    existing = set(keys_of_step)
    ok: List[PilotSample] = []
    failed: List[Dict[str, Any]] = []
    for smp in samples:
        sid = nxt[smp.uid]
        key = f"{smp.uid}_{sid}_0"
        try:
            if key in existing:
                raise RuntimeError(f"key {key} already exists in the partition")
            if smp.template_key not in templates:
                templates[smp.template_key] = tq.kv_batch_get(keys=[smp.template_key], partition_id=partition_id)[0]
            row = build_row(templates[smp.template_key], smp, sid, processor)
            tag = copy.deepcopy(dict(tags_of[smp.template_key]))
        except Exception as exc:    # noqa: BLE001  (skipped and reported; the session id is not used up)
            failed.append({"id": smp.instr["id"], "op": smp.op, "qid": smp.qid, "expanded": smp.expanded, "target_qid": smp.target_qid or smp.qid, "reason": f"row: {type(exc).__name__}: {exc}"[:240]})
            continue
        nxt[smp.uid] = sid + 1
        P, R = len(smp.prompt_ids), len(smp.response_ids)
        tag.update(prompt_len=P, response_len=R, seq_len=P + R, global_steps=int(step), pilot=1, pilot_op=smp.op, status="success",
                   pilot_instruction=smp.instruction, pilot_expanded=int(smp.expanded), pilot_target_qid=smp.target_qid or smp.qid)
        smp.session_id = sid
        keys.append(key)
        tags.append(tag)
        rows.append(row)
        ok.append(smp)
    if keys:
        try:
            tq.kv_batch_put(keys=keys, partition_id=partition_id, fields=to_tensordict(rows), tags=tags)
        except BaseException:
            try:                                   # a put that stored rows and then raised must not leave them in the partition (the caller has no keys to clear)
                tq.kv_clear(keys=keys, partition_id=partition_id)
            except Exception:    # noqa: BLE001
                pass
            raise
    return keys, tags, ok, failed


# =========================================================================== pending slot (stage -> trainer wrapper), recorded stats (trainer wrapper -> step log)
_LOCK = threading.Lock()
_PENDING: Optional[Dict[str, Any]] = None
_LAST: Dict[int, Dict[str, Any]] = {}


def set_pending(step: int, keys: Sequence[str], tags: Sequence[Mapping[str, Any]], info: Optional[Mapping[str, Any]] = None) -> None:
    """hand the injected rows of ``step`` to the trainer wrapper (cotap/train/pilot_hook.py); replaces an unconsumed slot.  Empty keys clear it."""
    global _PENDING
    with _LOCK:
        _PENDING = {"step": int(step), "keys": list(keys), "tags": [dict(t) for t in tags], "info": dict(info or {})} if keys else None


def take() -> Optional[Dict[str, Any]]:
    global _PENDING
    with _LOCK:
        p, _PENDING = _PENDING, None
    return p


def clear() -> None:
    global _PENDING
    with _LOCK:
        _PENDING = None


def record(step: int, st: Mapping[str, Any]) -> None:
    with _LOCK:
        _LAST[int(step)] = dict(st)


def last_stats(step: Optional[int] = None) -> Optional[Dict[str, Any]]:
    with _LOCK:
        if step is None:
            return dict(_LAST[max(_LAST)]) if _LAST else None
        return dict(_LAST[int(step)]) if int(step) in _LAST else None


# =========================================================================== records and statistics
def write_trajectories(run_dir: Any, step: int, samples: Sequence[PilotSample]) -> Path:
    """one jsonl line per injected pilot answer to ``<run>/train/pilot_trajectories/pilots.jsonl``: the environment's trajectory record plus the pilot fields.  ``training`` stays true (a pilot is a
    training answer; the directory is what keeps it away from the readers of the normal records); ``pilot`` is true."""
    d = trajectory_dir(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = d / "pilots.jsonl"
    with open(f, "a", encoding="utf-8") as fh:
        for s in samples:
            ins = s.instr
            rec = dict(s.traj)
            rec.update({"pilot": True, "training": True, "global_steps": int(step), "uid": s.uid, "session_id": s.session_id, "qid": s.qid, "reward": s.score, "strict_score": s.score,
                        "pilot_instruction": ins["id"], "pilot_op": ins["op"], "pilot_k": ins["k"], "pilot_index": s.index, "hint": ins["hint"],
                        "instruction": ins["id"], "expanded": bool(s.expanded), "target_qid": s.target_qid or s.qid, "instruction_qid": ins.get("qid"),
                        "from_rollout": None if s.expanded else ins.get("from_rollout"),
                        "from_source": (s.source if (s.expanded and ins["op"] == "judge") else ins.get("source")), "start_source": s.source, "insertion": INSERTION[ins["op"]], "prompt_tokens_trained": len(s.prompt_ids), "response_tokens": len(s.response_ids),
                        "response_tokens_generated": s.n_generated, "response_tokens_echo_masked": s.echo_masked,
                        "mean_rollout_logprob": (sum(x for x, m in zip(s.response_logprobs, s.response_mask) if m) / max(1, s.n_trained)),
                        "wall_s": s.seconds})
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return f


def _kind_block(ss: Sequence[PilotSample], base: Mapping[str, float]) -> Dict[str, Any]:
    diffs = [s.score - base[s.qid] for s in ss if s.qid in base]
    return {"count": len(ss), "mean_score": (sum(s.score for s in ss) / len(ss)) if ss else None, "mean_right": (sum(1 for s in ss if s.score >= 1.0) / len(ss)) if ss else None,
            "mean_minus_normal_mean": (sum(diffs) / len(diffs)) if diffs else None, "questions": len({s.qid for s in ss}), "generated_tokens": sum(s.n_generated for s in ss),
            "echo_masked_tokens": sum(s.echo_masked for s in ss), "echo_masked_share": (sum(s.echo_masked for s in ss) / max(1, sum(s.n_generated for s in ss))) if ss else None}


def rescued_groups(samples: Sequence[PilotSample], normal: Mapping[str, Sequence[float]]) -> List[str]:
    """the questions whose normal answers all have the same score (no GRPO signal) and with a pilot answer of another score: the group has signal with the pilots."""
    out = []
    for q, v in normal.items():
        if len(v) >= 2 and max(v) - min(v) < 1e-9 and any(abs(s.score - v[0]) > 1e-9 for s in samples if s.qid == q):
            out.append(q)
    return sorted(out)


def step_stats(samples: Sequence[PilotSample], rollouts: Sequence[Rollout], drops: Sequence[Mapping[str, Any]], gen_stats: Mapping[str, Any]) -> Dict[str, Any]:
    """the generation-side statistics of a step for the log: pilot counts by operator and by kind (base = the instruction's own question / cited answer, expanded = applied by the program to another
    question of the type), their mean scores, the mean score of the pilots less the mean score of the SAME (target) question's normal answers, the drops, the rescued groups (all normal answers
    equal, a pilot answer of another score).  (The update-side numbers -- w distribution, batch size, optimizer steps -- come from the trainer wrapper: ``last_stats``.)"""
    normal: Dict[str, List[float]] = collections.defaultdict(list)
    for r in rollouts:
        normal[r.qid].append(float(r.strict_score))
    base = {q: sum(v) / len(v) for q, v in normal.items() if v}
    by_op = {op: _kind_block([s for s in samples if s.op == op], base) for op in OPS}
    diffs_all = [s.score - base[s.qid] for s in samples if s.qid in base]
    drop_reasons = collections.Counter(str(d.get("reason"))[:80] for d in drops)
    by_kind = {"base": _kind_block([s for s in samples if not s.expanded], base), "expanded": _kind_block([s for s in samples if s.expanded], base)}
    rescued = rescued_groups(samples, normal)
    no_signal = [q for q, v in normal.items() if len(v) >= 2 and max(v) - min(v) < 1e-9]
    groups = {"no_signal_groups": len(no_signal), "no_signal_groups_with_pilots": len({s.qid for s in samples} & set(no_signal)), "rescued_groups": len(rescued),
              "rescued_groups_base_only": len(rescued_groups([s for s in samples if not s.expanded], normal)), "rescued_questions": rescued}
    gen_all = sum(s.n_generated for s in samples)
    echo = {"masked_tokens": sum(s.echo_masked for s in samples), "generated_tokens": gen_all, "share": (sum(s.echo_masked for s in samples) / gen_all) if gen_all else None,
            "by_operator": {op: by_op[op]["echo_masked_share"] for op in OPS}, "pilots_fully_masked": sum(1 for s in samples if s.n_trained == 0)}
    return {"pilots": len(samples), "by_operator": by_op, "by_kind": by_kind, "groups": groups, "echo_mask": echo, "rescued_groups": len(rescued), "mean_score": (sum(s.score for s in samples) / len(samples)) if samples else None,
            "mean_minus_normal_mean": (sum(diffs_all) / len(diffs_all)) if diffs_all else None, "dropped": len(drops), "drop_reasons": dict(drop_reasons), "tool_attempts_dropped": int(gen_stats.get("tool_attempts_dropped") or 0),
            "generation": dict(gen_stats), "questions": len({s.qid for s in samples}),
            "sample_tags": [{"instruction": s.instruction, "expanded": bool(s.expanded), "target_qid": s.target_qid or s.qid, "session_id": s.session_id, "score": s.score} for s in samples]}


def w_stats(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """the distribution of what weights the pilot tokens in the update, from the actor's summed metrics (cotap/train/loss.py; the sums are divided by the pilot token count, the common
    averaging factor of verl's metric reduction cancels): the distribution of pi_theta over the pilot tokens (mean_pi, shares, bins) and the mean gradient weight
    gamma * pi / (pi + gamma)^2 (mean_shaping_weight)."""
    n = float(metrics.get("actor/pilot_n") or 0.0)
    if n <= 0:
        return {"pilot_tokens_in_loss": 0.0}
    bins = [float(metrics.get(f"actor/pilot_pibin_{i}") or 0.0) / n for i in range(len(_PI_BINS))]
    return {"mean_pi": float(metrics.get("actor/pilot_pi_sum") or 0.0) / n, "mean_shaping_weight": float(metrics.get("actor/pilot_shape_w_sum") or 0.0) / n,
            "share_pi_lt_0.1": bins[0] + bins[1], "share_pi_lt_0.5": sum(bins[:4]), "share_pi_ge_0.9": bins[6], "bins": dict(zip(_PI_BINS, bins))}


_PI_BINS = ("[0,.05)", "[.05,.1)", "[.1,.25)", "[.25,.5)", "[.5,.75)", "[.75,.9)", "[.9,1]")

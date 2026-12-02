"""Toy world shared by the optimizer tests: character tokens, a toy environment (a tool call gives an observation, finalize ends the episode) and a rollout builder."""
from __future__ import annotations

import re
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

import pytest

torch = pytest.importorskip("torch")

from cotap.optim import pilot as P  # noqa: E402
from cotap.optim import policy_io as MO  # noqa: E402
from cotap.train import rollout_access as RA  # noqa: E402


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


class FakeStream:
    newline_id = ord("\n")

    def append_obs(self, stream, obs, role, tools=None):
        return [ord("\n")] + [ord(c) for c in "".join(f"<tool_response>{o}</tool_response>" for o in obs)]


class FakeEnv:
    """tool call -> an observation, finalize -> the end; the answer is right iff its letter is in gt_letters."""

    def __init__(self):
        self.done, self.turns, self.obs_role, self.tools = True, [], "tool", ["schema"]

    def reset(self, q, episode_id=None):
        self.q, self.done, self.turns, self.n, self.answer = q, False, [], 0, None
        return []

    def step_text(self, text):
        self.n += 1
        m = re.search(r"<function=([A-Za-z_0-9]+)>", text)
        name = m.group(1) if m else None
        if name is None:
            self.done = True
            return [], True
        if name == "finalize":
            a = re.search(r"answer=([A-H])", text)
            self.answer = a.group(1) if a else None
            self.turns.append({"turn": self.n, "name": "finalize", "kind": "finalize"})
            self.done = True
            return [], True
        self.turns.append({"turn": self.n, "name": name, "kind": "atomic"})
        if self.n >= 6:
            self.done = True
            return [], True
        return [f"- {name}: out"], False

    def abort(self, reason):
        self.done = True

    def scores(self):
        return {"strict_score": 1.0 if self.answer and self.answer in self.q["gt_letters"] else 0.0}


class TKit(RA.ReplayKit):
    def image(self, path):
        return "IMG"

    def decode_token(self, tid):
        return chr(tid)


def question(qid, gt="B"):
    return {"qid": qid, "image_id": f"img_{qid}", "path": f"/x/{qid}.png", "modality": "CFP", "family": "T4", "options": ["a", "b", "c", "d"], "gt_letters": [gt], "multi": False}


def finalize(letter):
    return f"<tool_call><function=finalize>answer={letter}</function></tool_call>"


def call(tool):
    return f"<tool_call><function={tool}></function></tool_call>"


def make_kit(qids, gt="B", workers=4):
    return TKit("x", FakeTok(), FakeStream(), {q: question(q, gt) for q in qids}, env_factory=FakeEnv, workers=workers)


def make_rollout(kit, qid, j, first_tool="tA", letter="C", uid=None, family="T4", modality="CFP", tail_text=None, texts=None):
    """a two-turn episode played through the toy env: [call first_tool] -> observation -> [finalize letter]; tokens, mask, record-like fields."""
    env = FakeEnv()
    env.reset(kit.questions[qid])
    prompt = [ord(c) for c in f"PROMPT QID:{qid} "]
    texts = texts or [call(first_tool), tail_text if tail_text is not None else finalize(letter)]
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
    score = env.scores()["strict_score"]
    lp = [-1.0 - 0.01 * i for i in range(len(resp))]
    r = RA.Rollout(uid=uid or f"u_{qid}", session_id=j, qid=qid, strict_score=score, family=family, modality=modality, image_path=f"/x/{qid}.png", prompt_ids=prompt,
                   response_ids=resp, response_mask=mask, rollout_log_probs=lp, obs_names=obs_names, gen_tokens=gen_tokens)
    return RA.attach_segments(r)




PAD = 0xA7                                  # the image placeholder token of the toy stream


HINT = "HINTTXT use the grade tool then compare"


class Env2(FakeEnv):
    """FakeEnv + the pieces the pilot code needs: the initial messages and the trajectory record.  ``executed``: every text handed to ``step_text`` (a forbidden tool call must never appear here)."""
    executed: List[str] = []

    def step_text(self, text):
        Env2.executed.append(text)
        return super().step_text(text)

    def reset(self, q, episode_id=None):
        super().reset(q, episode_id)
        self.messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"QUESTION {q['qid']}"}]}]
        return self.messages

    def trajectory(self):
        return {"qid": self.q["qid"], "family": "T4", "modality": "CFP", "strict_score": self.scores()["strict_score"], "turns": list(self.turns), "n_calls": len([t for t in self.turns if t["kind"] == "atomic"]),
                "answer_source": "finalize", "format_ok": True, "truncated": False, "n_turns": len(self.turns), "cost_s": 0.1}


class Stream2(FakeStream):
    image_pad_id = PAD

    def initial(self, messages, tools):
        txt = "SYS|" + "|".join("§" if c.get("type") == "image" else c["text"] for m in messages if m["role"] == "user" for c in m["content"])
        return [ord(c) for c in txt]


def make_world(n_q=2, n_normal=3, letters=None):
    """n_q questions x n_normal normal answers (all call tA then finalize C = wrong, gt B); -> kit, rollouts (replayed), questions."""
    qids = [f"q{i}" for i in range(n_q)]
    kit = TKit("x", FakeTok(), Stream2(), {q: question(q) for q in qids}, env_factory=Env2, workers=4)
    rolls = []
    for q in qids:
        for j in range(n_normal):
            rolls.append(make_rollout2(kit, q, j, letter=(letters or {}).get((q, j), "C")))
    kit.replay_all(rolls)
    assert all(r.ok for r in rolls), [r.replay_info for r in rolls]
    return kit, rolls


def make_rollout2(kit, qid, j, letter="C", tool="tA"):
    env = Env2()
    env.reset(kit.questions[qid])
    prompt = [ord(c) for c in "SYS|"] + [PAD] * 3 + [ord(c) for c in f"|QUESTION {qid}"]            # the image placeholder expanded to 3 pads, as in the stored prompt
    texts = [call(tool), finalize(letter)]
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
    r = RA.Rollout(uid=f"u{qid}", session_id=j, qid=qid, strict_score=env.scores()["strict_score"], family="T4", modality="CFP", image_path=f"/x/{qid}.png", key=f"u{qid}_{j}_0", prompt_ids=prompt,
                   response_ids=resp, response_mask=mask, rollout_log_probs=[-1.0] * len(resp), obs_names=obs_names, gen_tokens=gen_tokens)
    return RA.attach_segments(r)


def text_of(ids):
    return "".join(chr(i) for i in ids)


class Gen:
    """the injected generation: decides by the number of tool responses in the context (0: call tB, else finalize ``letter``); records every call.  ``fail_on``: raise in the n-th call."""

    def __init__(self, letter="B", first_tool="tB", lp=-0.5, always_tool=False):
        self.calls: List[Dict[str, Any]] = []
        self.letter, self.first_tool, self.lp, self.always_tool = letter, first_tool, lp, always_tool
        self.lock = threading.Lock()

    def __call__(self, ids, image, sampling):
        ctx = text_of(ids)
        with self.lock:
            self.calls.append({"ctx": ctx, "sampling": dict(sampling), "image": image})
        n_resp = ctx.count("<tool_response>")
        out = call(self.first_tool) if (n_resp == 0 or self.always_tool) else finalize(self.letter)
        toks = [ord(c) for c in out]
        return toks, [self.lp] * len(toks)


def instr(op, qid="q0", k=2, hint=HINT, j=None, source=None, iid="M1"):
    return {"id": iid, "op": op, "type": "T4 CFP", "q": 1, "qid": qid, "k": k, "hint": hint, "tools": ["tB"], "from_rollout": j, "source": source, "problem": "p", "evidence": "e"}


LIM = MO.Limits(response_length=6144, max_model_len=16384, max_tokens_per_turn=2048)


def template_row(r, L_extra=0):
    """the fields of a normal answer's row as agent_loop_tq.py makes them (uid, session_id, global_steps, extra_info, raw_prompt, ..., position_ids [4, L], multi_modal_inputs)."""
    prompts, responses = torch.tensor(r.prompt_ids), torch.tensor(r.response_ids)
    L = len(prompts) + len(responses)
    ids = torch.cat([prompts, responses])
    pos = torch.empty((4, L), dtype=torch.long)
    pos[0] = torch.arange(L)
    img_end = max(i for i, t in enumerate(ids.tolist()) if t == PAD) + 1
    for row in (1, 2, 3):
        pos[row, :img_end] = torch.arange(img_end) // 3                                            # the image region is compressed
        pos[row, img_end:] = pos[row, img_end - 1] + 1 + torch.arange(L - img_end)
    rm = torch.zeros(len(responses))
    rm[-1] = r.strict_score
    return {"prompts": prompts, "responses": responses, "response_mask": torch.tensor(r.response_mask), "rollout_log_probs": torch.tensor(r.rollout_log_probs, dtype=torch.float32), "rm_scores": rm,
            "input_ids": ids, "loss_mask": torch.tensor(r.response_mask), "position_ids": pos, "num_turns": 5, "metrics": {"generate_sequences": 1.0},
            "extra_fields": {"min_global_steps": 7, "max_global_steps": 7, "reward_extra_info": {"strict": 0.0}}, "uid": r.uid, "session_id": torch.tensor(r.session_id),
            "global_steps": 7, "extra_info": {"qid": r.qid}, "raw_prompt": [{"role": "user", "content": "q"}], "index": 3, "multi_modal_inputs": {"image_grid_thw": torch.tensor([[1, 2, 2]]), "pixel_values": torch.ones(4, 6)}}


class Row(dict):
    """what ``tq.kv_batch_get(...)[0]`` gives: a mapping with .keys()."""


class FakeStoreTQ:
    def __init__(self, rolls, step=7):
        self.rows = {r.key: template_row(r) for r in rolls}
        self.tags = {r.key: {"status": "success", "prompt_len": r.prompt_len, "response_len": len(r.response_ids), "seq_len": r.prompt_len + len(r.response_ids), "global_steps": step,
                             "min_global_steps": step, "max_global_steps": step} for r in rolls}
        self.puts: List[Dict[str, Any]] = []
        self.step = step

    def kv_list(self, partition_id=None):
        return {"train": dict(self.tags)}

    def kv_batch_get(self, keys, partition_id, select_fields=None):
        return [Row(self.rows[k]) for k in keys]

    def kv_batch_put(self, keys, partition_id, fields=None, tags=None):
        self.puts.append({"keys": list(keys), "fields": fields, "tags": tags})
        for k, f, t in zip(keys, fields, tags):
            self.rows[k] = f
            self.tags[k] = t
        return SimpleNamespace(keys=keys)

    def kv_clear(self, keys, partition_id):
        for k in keys:
            self.rows.pop(k, None)
            self.tags.pop(k, None)


def stage(kit, rolls, ins, gen=None):
    samples, drops, st = P.generate_pilots(kit, rolls, ins, gen or Gen(), LIM)
    tq = FakeStoreTQ(rolls)
    pid, nkeys, ntags = RA.step_keys(None, 7, "train", tq)
    keys, tags, ok, failed = P.inject(samples, step=7, partition_id=pid, tq=tq, to_tensordict=lambda rows: rows, keys_of_step=nkeys, tags_of=dict(zip(nkeys, ntags)))
    return tq, samples, keys, tags, ok, failed, nkeys


def rollout_from_record(rec: Mapping[str, Any], image_path: Optional[str] = None) -> RA.Rollout:
    """A token-less rollout from a trajectory record (only the environment-side fields: tool names per observation, execution flags, library version)."""
    return RA.Rollout(uid=str(rec["uid"]), session_id=int(rec["session_id"]), qid=str(rec["qid"]), strict_score=float(rec.get("strict_score") or 0.0),
                   family=rec.get("family"), modality=rec.get("modality"), image_path=image_path, gen_tokens=list(rec["gen_tokens"]) if rec.get("gen_tokens") is not None else None,
                   obs_names=RA.obs_names_from_record(rec), obs_real=RA.obs_real_from_record(rec), exec_names=RA.executed_names_from_record(rec), lib_version=rec.get("library_version"))

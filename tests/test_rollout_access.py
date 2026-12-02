"""CPU tests of cotap/train/rollout_access.py: the join of the transfer queue's token rows with the trajectory records, the segment views, and the key helpers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from cotap.train import rollout_access as RA  # noqa: E402
from tests.optim_toys import rollout_from_record  # noqa: E402


def rec(uid, sid, qid, gen_tokens, tools=("tA",), **kw):
    turns = [{"turn": i + 1, "name": t, "kind": "atomic"} for i, t in enumerate(tools)] + [{"turn": len(tools) + 1, "name": "finalize", "kind": "finalize"}]
    return {"uid": uid, "session_id": sid, "qid": qid, "strict_score": 1.0, "family": "T4", "modality": "CFP", "gen_tokens": list(gen_tokens), "turns": turns, "library_version": "v0", **kw}


def token_row(gen=(3, 2)):
    """prompt of 4 tokens, generated 3, observation 2, generated 2: response mask 1 1 1 0 0 1 1"""
    mask = [1] * gen[0] + [0] * 2 + [1] * gen[1]
    return {"prompts": [1, 2, 3, 4], "responses": list(range(10, 10 + len(mask))), "response_mask": mask, "rollout_log_probs": [-0.5] * len(mask)}


class FakeTQ:
    def __init__(self, rows, step=10):
        self.rows, self.step = rows, step

    def kv_list(self, partition_id=None):
        tags = {k: {"status": "success", "global_steps": self.step, "prompt_len": 4, "response_len": len(r["responses"])} for k, r in self.rows.items()}
        tags["someprompt"] = {"is_prompt": True, "status": "finished", "global_steps": self.step}
        tags["old_0_0"] = {"status": "success", "global_steps": self.step - 1, "prompt_len": 1, "response_len": 1}
        tags["failed_0_0"] = {"status": "failure", "global_steps": self.step}
        return {"train": tags}

    def kv_batch_get(self, keys, partition_id, select_fields):
        dt = {"prompts": torch.int64, "responses": torch.int64, "response_mask": torch.int64, "rollout_log_probs": torch.float32}
        return {f: torch.nested.nested_tensor([torch.tensor(self.rows[k][f], dtype=dt[f]) for k in keys], layout=torch.jagged) for f in select_fields}


def world(n=3):
    rows = {f"u{i}_0_0": token_row() for i in range(n)}
    recs = [rec(f"u{i}", 0, f"q{i}", [3, 2]) for i in range(n)]
    return rows, recs


def test_the_mask_gives_generated_and_observation_runs():
    segs = RA.segments_from_mask([1, 1, 1, 0, 0, 1, 1])
    assert [(s.kind, s.start, s.end, s.turn) for s in segs] == [("gen", 0, 3, 1), ("obs", 3, 5, 1), ("gen", 5, 7, 2)]


def test_record_views_name_the_tools_per_observation_and_tell_executed_from_rejected_calls():
    r = {"gen_tokens": [3, 2, 4], "turns": [{"turn": 1, "name": "tA", "kind": "atomic"}, {"turn": 1, "name": "tB", "kind": "skipped"}, {"turn": 2, "name": "bogus", "kind": "invalid"},
                                           {"turn": 3, "name": "finalize", "kind": "finalize"}]}
    assert RA.obs_names_from_record(r) == [["tA"], ["bogus"]]                     # a skipped call is not named; an invalid name is (it got an environment message)
    assert RA.obs_real_from_record(r) == [True, False]
    assert RA.executed_names_from_record(r) == [["tA"], []]
    ro = rollout_from_record(dict(r, uid="u", session_id=1, qid="q", strict_score=0.0))
    assert ro.obs_real == [True, False] and ro.exec_names == [["tA"], []]


def test_keys_and_records_are_indexed():
    assert RA.split_key("abc_def_3_0") == ("abc_def", 3, 0)
    idx = RA.index_records([{"uid": "u", "session_id": 1, "qid": "q"}, {"qid": "x"}])
    assert list(idx) == [("u", 1)]


def test_get_step_rollouts_joins_tokens_with_records():
    rows, recs = world()
    tq = FakeTQ(rows)
    qs = {f"q{i}": {"path": f"/x/q{i}.png"} for i in range(3)}
    got = RA.get_step_rollouts(SimpleNamespace(global_steps=10), records=RA.index_records(recs), questions=qs, tq=tq)
    assert sorted(g.qid for g in got) == ["q0", "q1", "q2"]                       # only this step's successful trajectories
    for g in got:
        assert g.prompt_ids == [1, 2, 3, 4] and g.response_mask == [1, 1, 1, 0, 0, 1, 1] and g.image_path == f"/x/{g.qid}.png" and g.obs_names == [["tA"]]
        assert g.ok and not g.seg_problems and [(s.kind, s.start, s.end) for s in g.segs] == [("gen", 0, 3), ("obs", 3, 5), ("gen", 5, 7)]
    with pytest.raises(RuntimeError, match="no trajectory record"):
        RA.get_step_rollouts(SimpleNamespace(global_steps=10), records=RA.index_records(recs[1:]), questions=qs, tq=tq)
    assert len(RA.get_step_rollouts(SimpleNamespace(global_steps=10), records=RA.index_records(recs[1:]), questions=qs, tq=tq, strict=False)) == 2
    bad = [dict(recs[0], gen_tokens=[3, 3])] + recs[1:]                           # a record that disagrees with the tokens marks the rollout
    flagged = [g for g in RA.get_step_rollouts(SimpleNamespace(global_steps=10), records=RA.index_records(bad), questions=qs, tq=tq) if g.seg_problems]
    assert len(flagged) == 1 and not flagged[0].ok and "generated run lengths differ" in flagged[0].seg_problems[0]
    meta = SimpleNamespace(keys=list(rows)[:2] + ["pad_0_0"], tags=[{"status": "success"}, {"status": "success"}, {"is_padding": True}], partition_id="train")
    assert len(RA.get_step_rollouts(SimpleNamespace(global_steps=10), batch_meta=meta, records=RA.index_records(recs), questions=qs, tq=tq)) == 2   # an explicit batch wins; padding is dropped
    with pytest.raises(ValueError):
        RA.get_step_rollouts(SimpleNamespace(global_steps=10), tq=tq)


def test_the_replay_in_another_library_version_is_refused(tmp_path):
    import json

    (tmp_path / "library_meta.json").write_text(json.dumps({"version": "v2"}))

    class Env:
        tools, done, obs_role, turns = [], False, "tool", []

        def reset(self, q, episode_id=None):
            return []

        def step_text(self, text):
            self.done = True
            return [], True

        def abort(self, why):
            self.done = True

        def scores(self):
            return {"strict_score": 0.0}

    kit = RA.ReplayKit(str(tmp_path), SimpleNamespace(decode=lambda ids, skip_special_tokens=False: ""), SimpleNamespace(), {"q": {"qid": "q"}}, env_factory=Env)
    kit.question = lambda qid: {"qid": qid}
    assert kit.lib_version == "v2"
    r = RA.Rollout(uid="u", session_id=0, qid="q", strict_score=0.0, lib_version="v1", prompt_ids=[1], response_ids=[2], response_mask=[1], rollout_log_probs=[-1.0])
    RA.attach_segments(r)
    assert kit.replay(r)["lib_mismatch"] and not r.ok

"""Agent-loop helpers that need no verl runtime: the per-episode reward statistics."""
from __future__ import annotations

import pytest

pytest.importorskip("verl")

from cotap.train import agent_loop as AL  # noqa: E402


def traj(n_calls, strict=1.0):
    turns = [{"turn": 1, "name": f"t{i}", "kind": "atomic"} for i in range(n_calls)] + [{"turn": 2, "name": "finalize", "kind": "finalize"}]
    return {"turns": turns, "strict_score": strict, "lenient_score": strict, "answer_source": "finalize", "format_ok": True, "truncated": False, "n_calls": n_calls,
            "n_skill_calls": 0, "n_invalid": 0, "reminder_used": False, "final_prompt_used": False, "n_turns": 2, "cost_s": 0.5}


def test_reward_extra_info_has_the_keys_the_pilot_rows_must_carry():
    from cotap.optim import pilot as P

    got = AL.reward_extra_info(traj(2), 1.0)
    assert set(got) == set(P.episode_extra_info(traj(2), 1.0))
    assert got["strict"] == 1.0 and got["exact"] == 1.0 and got["hinted"] == 0.0 and all(isinstance(v, float) for v in got.values())

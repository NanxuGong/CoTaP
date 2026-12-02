"""Prompt helpers and limits of the policy optimizer (cotap/optim/policy_io.py).  CPU only: character tokens and a toy environment."""
from __future__ import annotations


import pytest

from cotap.optim import policy_io as MO
from tests.optim_toys import PAD, make_world, text_of


# ------------------------------------------------------------------------------------------------ the hint in the context
def test_with_hint_adds_a_tool_message_or_extends_the_reminder():
    assert MO.with_hint(["out one", "out two"], "tool", "be careful") == ["out one", "out two", "Guidance: be careful"]
    assert MO.with_hint(["REMINDER"], "user", "be careful") == ["REMINDER\n\nGuidance: be careful"]
    obs = ["x"]
    MO.with_hint(obs, "tool", "h")
    assert obs == ["x"]


def test_the_limits_are_those_of_the_training_agent_loop():
    lim = MO.Limits()
    assert (lim.response_length, lim.max_model_len, lim.max_tokens_per_turn) == (6144, 16384, 2048)
    with pytest.raises(Exception):
        lim.response_length = 1                                          # frozen


def test_the_last_tool_observation_skips_answers_to_invalid_calls():
    kit, rolls = make_world(n_q=1, n_normal=1)
    r = rolls[0]
    assert len(r.obs_segs()) == 1 and MO.last_tool_obs_index(r) == 0
    r.obs_real = [False]                                                  # the only observation answers an invalid call
    assert MO.last_tool_obs_index(r) is None
    r.obs_real = None
    r.obs_names = [[]]                                                    # no executed tool without the per-call view
    assert MO.last_tool_obs_index(r) is None
    r.obs_names = [["tA"]]
    assert MO.last_tool_obs_index(r) == 0


def test_the_question_prompt_gets_the_guidance_after_the_question_and_without_it_is_the_stored_prompt():
    kit, rolls = make_world(n_q=1, n_normal=1)
    r = rolls[0]
    plain = MO.question_prompt_ids(kit, r, None)
    assert plain == list(r.prompt_ids)
    hinted = MO.question_prompt_ids(kit, r, "use the grade tool")
    assert text_of([t for t in hinted if t != PAD]).endswith("QUESTION q0\n\nGuidance: use the grade tool") and hinted.count(PAD) == r.prompt_ids.count(PAD)
    assert hinted[:len(r.prompt_ids)] == list(r.prompt_ids)               # the prompt up to the question is unchanged


def test_a_prompt_that_cannot_be_reproduced_is_refused():
    kit, rolls = make_world(n_q=1, n_normal=1)
    r = rolls[0]
    r.prompt_ids = list(r.prompt_ids) + [ord("!")]
    with pytest.raises(ValueError, match="prompt_mismatch"):
        MO.question_prompt_ids(kit, r, "h")

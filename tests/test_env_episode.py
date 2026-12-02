"""Unit tests of the episode environment on a synthetic tool cache (no private data): session text, tool calls, the turn rules, scores and the trajectory record."""
from __future__ import annotations

import hashlib
import json

import pytest

from cotap.env import agent_env as AE
from cotap.env import reward as RW
from cotap.env import renderers as RV


def xml(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


@pytest.fixture()
def cache(tmp_path):
    """one CFP image whose cache record holds an ok output for every tool of its modality"""
    sha = hashlib.sha256(b"img").hexdigest()
    (tmp_path / "_index").mkdir()
    (tmp_path / "_index" / "work.jsonl").write_text(json.dumps({"sha256": sha, "path": "/x/img.jpg", "modality": "CFP", "image_ids": ["pool/img1"], "sets": ["pool"]}) + "\n")
    (tmp_path / sha[:2]).mkdir()
    tools = {t: {"status": "ok", "predictions": {"quality": "Good"}, "confidence": 0.9, "undetermined": False, "summary": "quality=Good", "error": None, "elapsed_s": 0.5}
             for t in RV.TOOLS_BY_MODALITY["CFP"]}
    tools["cfp_flair"] = {"status": "error", "predictions": {}, "error": "boom", "elapsed_s": 0.1}
    (tmp_path / sha[:2] / f"{sha}.json").write_text(json.dumps({"image_sha256": sha, "modality": "CFP", "tools": tools}))
    return AE.ToolCache([str(tmp_path)])


def question(**kw):
    q = {"qid": "E_T2_50001", "image_id": "pool/img1", "path": "/x/img.jpg", "modality": "CFP", "family": "T2", "style": None, "source": "JSIEC", "prompt": "Question text?",
         "options": ["a", "b", "c", "d"], "gt_letters": ["B"], "multi": False, "reward_type": "single", "gt_text": "b"}
    q.update(kw)
    return AE.normalize_question(q)


def make(cache, lib="none", **kw):
    return AE.AgentEnv(lib, cache=cache, **kw)


def test_session_text_and_tools(cache):
    env = make(cache)
    msgs = env.reset(question())
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[1]["content"] == [{"type": "image"}, {"type": "text", "text": "Question text?"}]
    assert "colour fundus photograph (CFP)" in msgs[0]["content"] and "at most 6 turns" in msgs[0]["content"] and "call 1 to 4 tools" in msgs[0]["content"]
    assert [s["function"]["name"] for s in env.tools] == list(RV.TOOLS_BY_MODALITY["CFP"]) + ["finalize"]
    assert env.tools[0]["function"]["description"] == RV.DESCRIPTIONS[env.atomic_tools[0]]


def test_atomic_observation_comes_from_the_cache_and_finalize_scores(cache):
    env = make(cache)
    env.reset(question())
    obs, done = env.step_text(xml("cfp_eyeq") + xml("cfp_flair"))
    assert not done and obs[0] == RV.render_atomic("cfp_eyeq", env.entry["tools"]["cfp_eyeq"]) and obs[1] == "- cfp_flair: no result for this image (boom)"
    obs, done = env.step_text(xml("finalize", answer="B"))
    tr = env.trajectory()
    assert done and tr["strict_score"] == 1.0 and tr["lenient_score"] == 1.0 and tr["answer_source"] == "finalize" and tr["n_calls"] == 2 and tr["cost_s"] == pytest.approx(0.6)
    assert tr["pred_text_strict"] == ["b"] and tr["gt_text"] == "b" and tr["library"] == "none" and tr["cache_hit"] and tr["format_ok"]


def test_calls_beyond_the_parallel_limit_are_skipped_and_named(cache):
    env = make(cache)
    env.reset(question())
    names = ["cfp_eyeq", "cfp_efiqa", "cfp_od_detection", "cfp_dr_workup", "cfp_glaucoma", "cfp_paired5"]
    obs, done = env.step_text("".join(xml(n) for n in names))
    assert len(obs) == 4 and obs[-1].endswith("[env] only the first 4 tool calls of a turn are executed; 2 calls were skipped (not run): cfp_glaucoma, cfp_paired5")
    assert env.trajectory()["n_skipped"] == 2


def test_unknown_names_and_prefix_aliases(cache):
    env = make(cache)
    env.reset(question())
    obs, _ = env.step_text(xml("skill_unknown_thing") + xml("oct_eyeq"))
    assert obs[0].startswith("Error: unknown tool 'skill_unknown_thing' (not executed). The closest tools available in this session are: ")
    assert obs[1].startswith(AE.ALIAS_NOTE.format(x="oct_eyeq", y="cfp_eyeq") + "\n- cfp_eyeq:")
    tr = env.trajectory()
    assert tr["n_invalid"] == 1 and tr["n_alias_resolved"] == 1 and [t["called_as"] for t in tr["turns"] if t.get("alias_resolved")] == ["oct_eyeq"]


def test_reminder_after_a_reply_without_a_call(cache):
    env = make(cache)
    env.reset(question())
    obs, done = env.step_text("I think it is C.")
    assert not done and obs == [AE.TEXT_REMINDER] and env.obs_role == "user" and env.reminder_used
    obs, done = env.step_text(xml("finalize", answer="B"))
    tr = env.trajectory()
    assert done and tr["answer_source"] == "finalize_after_reminder" and tr["strict_score"] == 1.0 and tr["n_turns"] == 2
    env.reset(question())
    env.step_text("It is B.")
    obs, done = env.step_text("Still B.")
    tr = env.trajectory()
    assert done and tr["answer_source"] == "text" and tr["strict_score"] == 0.0 and tr["lenient_score"] == 1.0 and tr["format_ok"] is False


def test_final_prompt_after_the_last_turn(cache):
    env = make(cache, max_turns=3)
    env.reset(question())
    for i in range(3):
        obs, done = env.step_text(xml("cfp_eyeq"))
        assert not done
        if i == 1:
            assert obs[-1].endswith(AE.LAST_TOOL_TURN_NOTICE)
    assert obs[-1].endswith(AE.FINAL_PROMPT.format(t=3)) and env.final_prompt_used
    obs, done = env.step_text(xml("finalize", answer="B"))
    assert done and env.trajectory()["answer_source"] == "finalize_after_prompt" and env.trajectory()["strict_score"] == 1.0
    env.reset(question())
    for _ in range(3):
        env.step_text(xml("cfp_eyeq"))
    obs, done = env.step_text("B")
    tr = env.trajectory()
    assert done and tr["answer_source"] == "final_prompt_text" and tr["strict_score"] == 0.0 and tr["lenient_score"] == 1.0


def test_finalize_rules(cache):
    env = make(cache)
    env.reset(question())
    obs, done = env.step_text(xml("cfp_eyeq") + xml("finalize", answer="B"))
    assert done and env.trajectory()["format_ok"] is False and env.trajectory()["end_reason"] == "format: finalize must be the only call of its turn"
    env.reset(question())
    obs, done = env.step_text(xml("finalize", answer="B", confidence="high"))
    tr = env.trajectory()
    assert done and tr["strict_score"] == 1.0 and tr["finalize_extra_keys"] == ["confidence"]
    for empty in ("", "none", "Undetermined"):
        env.reset(question())
        obs, done = env.step_text(xml("finalize", answer=empty))
        assert not done and obs == [AE.EMPTY_ANSWER_REMINDER] and env.obs_role == "user"
        obs, done = env.step_text(xml("finalize", answer="B"))
        assert done and env.trajectory()["answer_source"] == "finalize_after_reminder" and env.trajectory()["empty_reminder_used"]
    env.reset(question())
    env.step_text(xml("finalize", answer="none"))
    obs, done = env.step_text(xml("finalize", answer=""))
    assert done and env.trajectory()["strict_score"] == 0.0 and env.trajectory()["format_ok"] is False


def test_multi_answer_and_ordinal_scores(cache):
    env = make(cache)
    env.reset(question(multi=True, reward_type="multi", gt_letters=["A", "C"], options=list("wxyz"), gt_text=["w", "y"]))
    env.step_text(xml("finalize", answer="A, C"))
    assert env.trajectory()["strict_score"] == 1.0
    env.reset(question(multi=True, reward_type="multi", gt_letters=["A", "C"], options=list("wxyz"), gt_text=["w", "y"]))
    env.step_text(xml("finalize", answer="A"))
    assert 0 < env.trajectory()["strict_score"] < 1
    q = question(reward_type="ordinal", ordinal=[0, 1, 2, 3], gt_ordinal=1)
    assert RW.reward(q, "B") == 1.0 and RW.reward(q, "A") == 0.25 and RW.reward(q, "D") == 0.0


def test_abort_keeps_the_text_for_lenient_scoring(cache):
    env = make(cache)
    env.reset(question())
    env.step_text("The answer is B.")
    env.abort("response_length")
    tr = env.trajectory()
    assert tr["answer_source"] == "text" and tr["lenient_score"] == 1.0 and tr["strict_score"] == 0.0 and tr["truncated"]


def test_library_files_change_what_is_shown(cache, tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / AE.REMOVED_FILE).write_text(json.dumps({"removed": ["cfp_eyeq"]}))
    (lib / AE.SCOPE_FILE).write_text(json.dumps({"cfp_efiqa": ["T2 CFP"]}))
    (lib / AE.DESCRIPTIONS_FILE).write_text(json.dumps({"cfp_glaucoma": "a new description"}))
    env = make(cache, str(lib))
    env.reset(question())
    names = [s["function"]["name"] for s in env.tools]
    assert "cfp_eyeq" not in names and "cfp_efiqa" not in names and "cfp_glaucoma" in names
    assert next(s for s in env.tools if s["function"]["name"] == "cfp_glaucoma")["function"]["description"] == "a new description"
    obs, _ = env.step_text(xml("cfp_eyeq"))
    assert obs[0].startswith("Error: unknown tool 'cfp_eyeq'")
    env.reset(question(family="T1"))                       # the scope names the type T2 CFP only
    assert "cfp_efiqa" in [s["function"]["name"] for s in env.tools]


def test_a_question_without_a_cache_entry_gets_no_result_lines(cache):
    env = make(cache)
    env.reset(question(image_id="pool/unknown", path="/nowhere.jpg"))
    obs, _ = env.step_text(xml("cfp_eyeq"))
    assert obs == ["- cfp_eyeq: no cached output for this image"] and not env.trajectory()["cache_hit"]


def test_stepping_before_reset_is_an_error(cache):
    with pytest.raises(RuntimeError):
        env = make(cache)
        env.step_text("x")


def test_benchmark_rows_are_normalised():
    row = {"qid": "funbench_dx_L4c_00001", "bench": "FunBench", "task": "L4c", "dataset": "DDR", "local_path": f"{AE.BENCH_ROOT}/funbench/DDR/x.jpg", "prompt": "p",
           "options": ["No diabetic retinopathy", "Mild diabetic retinopathy", "Moderate diabetic retinopathy", "Severe diabetic retinopathy", "Proliferative diabetic retinopathy"],
           "gt_letters": ["B"], "multi": False}
    q = AE.normalize_question(row)
    assert q["image_id"] == "bench:funbench/DDR/x.jpg" and q["family"] == "T4" and q["reward_type"] == "ordinal" and q["ordinal"] == [0, 1, 2, 3, 4] and q["gt_ordinal"] == 1
    assert q["modality"] == "CFP" and q["style"] == "funbench"
    with pytest.raises(ValueError):
        AE.normalize_question({**row, "bench": "Other"})

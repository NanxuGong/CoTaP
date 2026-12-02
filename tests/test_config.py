"""Run configuration: loading, variable expansion, validation, the layout of the run directory."""
from __future__ import annotations

from pathlib import Path

import pytest

from cotap.config import Config

REPO = Path(__file__).resolve().parents[1]
BASE = "run_dir: r\npool: p\nh0: h\ndev_questions: e\nquestion_set: qs\nvalset: vs\nevidence: ev\n"


def load(tmp_path, extra="", head=BASE):
    p = tmp_path / "c.yaml"
    p.write_text(head + extra)
    return Config.load(p)


def test_the_shipped_config_loads_with_the_paper_schedule(monkeypatch):
    monkeypatch.setattr("cotap.config.DATA_ROOT", "/d")
    monkeypatch.setattr("cotap.config.MODELS_ROOT", "/m")
    c = Config.load(REPO / "configs" / "cotap_qwen35_4b.yaml")
    assert (c.seed, c.steps, c.batch, c.rollouts, c.save_freq, c.val_every, c.max_batched_tokens) == (1, 50, 48, 8, 1, 1, 2048)
    assert (c.gate_samples, c.gate_workers, c.boundary_wait_s, c.tool_opt_deadline_s) == (4, 64, 1200, 1000)
    assert (c.pilot_max_per_question, c.pilot_max_per_step, c.pilot_shaping_gamma, c.pilot_expand, c.pilot_echo_mask, c.pilot_no_mention) == (4, 48, 0.1, True, True, True)
    assert (c.llm_model, c.llm_effort, c.llm_max_tokens, c.llm_refusal_fallback) == ("claude-sonnet-5-5", "high", 64000, True)
    assert str(c.pool).startswith("/d/") and str(c.h0) == str(REPO / "library" / "H0") and c.steps * c.batch == 2400


def test_the_run_directory_layout(tmp_path):
    c = load(tmp_path)
    assert c.data_dir == Path("r") / "data" and c.lib_root == Path("r") / "lib" and c.loop_dir == Path("r") / "coevolution"


def test_unknown_keys_are_rejected(tmp_path):
    for key in ("typo", "learning_rate", "llm"):
        with pytest.raises(ValueError, match="unknown keys"):
            load(tmp_path, f"{key}: x\n")


def test_missing_paths_and_unset_variables_are_errors(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        load(tmp_path, head="run_dir: r\n")
    with pytest.raises(ValueError, match="unset variable"):
        load(tmp_path, head=BASE.replace("pool: p", "pool: ${NOT_A_VARIABLE}/p"))


def test_numeric_validation(tmp_path):
    for bad, pat in (("steps: 0\n", "steps"), ("batch: 1.5\n", "batch"), ("gate_samples: true\n", "gate_samples"), ("pilot_max_per_question: 5\n", "pilot_max_per_question"),
                     ("pilot_max_per_step: 49\n", "pilot_max_per_step"), ("pilot_max_per_question: 4\npilot_max_per_step: 3\n", "must not exceed"), ("pilot_shaping_gamma: 0\n", "pilot_shaping_gamma"),
                     ("pilot_shaping_gamma: .nan\n", "pilot_shaping_gamma"), ("pilot_request_timeout_s: -1\n", "pilot_request_timeout_s"), ("pilot_expand: 1\n", "pilot_expand"),
                     ("pilot_echo_mask: yes please\n", "pilot_echo_mask"), ("llm_effort: extreme\n", "llm_effort"), ("llm_max_tokens: 0\n", "llm_max_tokens"),
                     ("llm_max_tokens: 1.5\n", "llm_max_tokens"), ("llm_refusal_fallback: 1\n", "llm_refusal_fallback"),
                     ("tool_opt_deadline_s: 1300\nboundary_wait_s: 1200\n", "boundary_wait_s")):
        with pytest.raises(ValueError, match=pat):
            load(tmp_path, bad)
    assert load(tmp_path, "batch: 2\n").batch == 2

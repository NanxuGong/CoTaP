"""Run configuration: one yaml file, read once with ``Config.load``.  ``${COTAP_DATA}``, ``${COTAP_MODELS}`` and ``${COTAP_REPO}`` (the repository
root) are expanded in path values; unknown keys and unset variables are errors."""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict

import yaml

from cotap.utils import DATA_ROOT, MODELS_ROOT, REPO_ROOT

PATH_FIELDS = ("run_dir", "pool", "h0", "dev_questions")
EXPANDED = PATH_FIELDS + ("valset", "evidence", "question_set")


def expand(v: str) -> str:
    """Substitute ``${COTAP_DATA}``, ``${COTAP_MODELS}`` and ``${COTAP_REPO}``."""
    return v.replace("${COTAP_DATA}", DATA_ROOT).replace("${COTAP_MODELS}", MODELS_ROOT).replace("${COTAP_REPO}", REPO_ROOT)


def _number(path: Any, key: str, v: Any, positive: bool = True) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or (v <= 0 if positive else v < 0):
        raise ValueError(f"{path}: {key} must be a finite {'positive' if positive else 'non-negative'} number, got {v!r}")


@dataclass(frozen=True)
class Config:
    # ---- data
    run_dir: Path                           # everything a run writes lives here
    pool: Path                              # image pool (parquet) the questions were built from
    h0: Path                                # the initial tool library (copied once into the run, never modified)
    dev_questions: Path                     # development questions: their images (and sibling images) never enter training
    question_set: str = ""                  # directory with train.jsonl and val.jsonl; steps * batch must be a whole number of passes over train.jsonl
    valset: str = ""                        # gate set of the tool optimizer (jsonl); staged into <run>/data/valset.jsonl
    evidence: str = ""                      # evidence map the shared ledger reads (jsonl)
    # ---- training schedule
    seed: int = 1
    steps: int = 50
    batch: int = 48                         # questions per step
    rollouts: int = 8                       # answers per question
    save_freq: int = 1                      # steps between verl checkpoints
    max_batched_tokens: int = 2048          # vLLM max_num_batched_tokens of the rollout replicas
    val_every: int = 1                      # validation curve every this many steps (weights before the update), and once after the last update
    # ---- optimizer LLM (Anthropic API; the key is read from ANTHROPIC_API_KEY by the SDK)
    llm_model: str = "claude-sonnet-5-5"
    llm_effort: str = "high"                # low | medium | high | xhigh | max
    llm_max_tokens: int = 64000             # max_tokens of one request (thinking counts toward it)
    llm_refusal_fallback: bool = True       # server-side fallback ("default") when the model declines a request
    # ---- communication and tool optimizer
    tool_opt_deadline_s: int = 1000          # one deadline per step for the communication and the tool design; must be below boundary_wait_s
    boundary_wait_s: int = 1200             # the step boundary waits at most this long for the tool optimizer; on timeout its candidates are skipped
    gate_samples: int = 4                   # sampled answers per gate question and library (1: one greedy answer)
    gate_workers: int = 64                  # concurrent gate episodes on the rollout replicas
    # ---- pilot rollouts of the policy optimizer
    pilot_max_per_question: int = 4
    pilot_max_per_step: int = 48
    pilot_request_timeout_s: float = 300.0  # deadline of one generation request of the pilot stage
    pilot_stage_deadline_s: float = 900.0   # deadline of the whole pilot generation of a step; unfinished pilots are dropped
    # switches of the pilot rollouts (all on in the paper run)
    pilot_expand: bool = True               # apply every instruction to the other questions of its type
    pilot_shaping_gamma: float = 0.1        # gamma of the policy-shaping weight pi / (pi + gamma) on pilot tokens
    pilot_echo_mask: bool = True            # sentences that refer to the hint or repeat >= 6 consecutive words of it get loss mask 0
    pilot_no_mention: bool = True           # at sampling time the hint ends with the "do not mention it" sentence

    @classmethod
    def load(cls, path: Any) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = sorted(set(raw) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"{path}: unknown keys {unknown}")
        kw: Dict[str, Any] = {}
        for k, v in raw.items():
            if k in EXPANDED:
                v = expand(str(v))
                if "$" in v.replace("$$", ""):
                    raise ValueError(f"{path}: {k} has an unset variable: {v}")
            kw[k] = Path(v) if k in PATH_FIELDS else v
        missing = [k for k in PATH_FIELDS + ("question_set", "valset", "evidence") if not kw.get(k)]
        if missing:
            raise ValueError(f"{path}: missing {missing}")
        for key in ("steps", "batch", "rollouts", "save_freq", "val_every", "gate_samples", "gate_workers", "max_batched_tokens"):
            v = kw.get(key, 1)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{path}: {key} must be an integer >= 1, got {v!r}")
        if not 0 < kw.get("tool_opt_deadline_s", 1000) < kw.get("boundary_wait_s", 1200):
            raise ValueError(f"{path}: tool_opt_deadline_s must be positive and below boundary_wait_s ({kw.get('boundary_wait_s', 1200)})")
        for key, top in (("pilot_max_per_question", 4), ("pilot_max_per_step", 48)):          # hard caps
            v = kw.get(key, 1)
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= top:
                raise ValueError(f"{path}: {key} must be an integer in 1..{top}, got {v!r}")
        if kw.get("pilot_max_per_question", 4) > kw.get("pilot_max_per_step", 48):
            raise ValueError(f"{path}: pilot_max_per_question must not exceed pilot_max_per_step")
        for key in ("pilot_request_timeout_s", "pilot_stage_deadline_s", "pilot_shaping_gamma"):
            _number(path, key, kw.get(key, 1.0))
        if kw.get("llm_effort", "high") not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"{path}: llm_effort must be one of low, medium, high, xhigh, max, got {kw['llm_effort']!r}")
        v = kw.get("llm_max_tokens", 1)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{path}: llm_max_tokens must be an integer >= 1, got {v!r}")
        for key in ("llm_refusal_fallback", "pilot_expand", "pilot_echo_mask", "pilot_no_mention"):
            if not isinstance(kw.get(key, False), bool):
                raise ValueError(f"{path}: {key} must be true or false, got {kw[key]!r}")
        return cls(**kw)

    # ---- layout of the run directory
    @property
    def data_dir(self) -> Path:
        """Frozen question files and the staged gate set."""
        return self.run_dir / "data"

    @property
    def lib_root(self) -> Path:
        """Library store: versions/vNNNN plus the ``current`` and ``candidate`` links."""
        return self.run_dir / "lib"

    @property
    def loop_dir(self) -> Path:
        """Step logs, communication transcripts, the tool optimizer's work directory, the validation curve."""
        return self.run_dir / "coevolution"

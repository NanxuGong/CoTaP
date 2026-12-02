"""The in-training validation curve: before every ``val_every``-th step's update, and once after the last update, the trainer answers the in-distribution validation
questions (``<run>/data/val.jsonl``) with the current tool library, greedy (``val_kwargs.do_sample=false``).

One verl validation (``trainer._validate()`` over ``<run>/train/data_val``) answers all questions; the per-question results are read from the validation trajectories
(``training`` false).  One line per point is appended to ``<run>/coevolution/val_curve.jsonl``:

    {"step", "updates_before": step - 1, "n", "strict_exact" (share of answers with strict score 1), "n_right", "mean_reward" (mean strict score),
     "mean_tool_calls" (turns of kind atomic / skill / guideline / generated per answer), "when": "before_update" | "after_last_update", "seconds", "timestamp"}

``CoEvolutionLoop.on_step`` runs it at ``on_sample_end`` (rollouts sampled, replicas asleep, update not run) at the steps 1, 1 + val_every, ...: the replicas get the weights of that
moment through ``update_weights``.  ``CoEvolutionLoop.on_step_end`` of the last step runs it with the replicas awake and the weights after the last update (recorded as step =
steps + 1).  Validation never feeds anything back: its trajectories have ``training`` false, its qids are not training qids, and the rollout readers of the loop select the
training records of the step's own qids.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from cotap.config import Config
from cotap.library.store import CURRENT_LABEL
from cotap.train.trajectories import trajectory_dir

FILE_NAME = "val_curve.jsonl"
CALL_KINDS = ("atomic", "skill", "guideline", "generated")


class ValidationRecords:
    """The validation trajectories the agent loops write (``<run>/train/trajectories/*.jsonl``, ``training`` false, ``library_label`` = the library label),
    read incrementally: ``take`` returns the records written since the previous call."""

    def __init__(self, d: Any):
        self.d, self.offsets = Path(d), {}

    def take(self) -> List[Dict[str, Any]]:
        out = []
        for f in sorted(self.d.glob("*.jsonl")):
            with open(f, "rb") as fh:
                fh.seek(self.offsets.get(f, 0))
                data = fh.read()
            end = data.rfind(b"\n") + 1                       # a line being written stays for the next call
            self.offsets[f] = self.offsets.get(f, 0) + end
            out += [r for r in map(json.loads, filter(bytes.strip, data[:end].splitlines())) if not r.get("training")]
        return out


def right(rec: Mapping[str, Any]) -> bool:
    """Exactly right (strict score 1)."""
    return float(rec.get("strict_score") or 0.0) >= 1.0


def tool_calls(rec: Mapping[str, Any]) -> int:
    """The answer's tool calls: its turns of kind atomic / skill / guideline / generated (repeats count; invalid calls and finalize do not)."""
    return sum(1 for t in rec.get("turns") or [] if t.get("kind") in CALL_KINDS)


def answer_labels(trainer: Any, records: ValidationRecords, labels: Sequence[str], qids: Sequence[str], timeout_s: float = 120.0, poll_s: float = 2.0) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """verl's validation over the whole validation parquet once, then -> {label: {qid: {"right": bool, "calls": int, "reward": float}}} from the validation trajectories written
    during this call.  Every label must have every qid (the writers are other processes: the files are polled up to ``timeout_s``), otherwise RuntimeError: a partial curve point
    is never written.  The trainer's own aggregate metrics are not used."""
    want = set(map(str, qids))
    records.take()                                                    # everything written before (training rollouts, an older validation) is not ours
    metrics = trainer._validate()
    if not metrics:
        raise RuntimeError("validation returned no metrics")
    got: Dict[str, Dict[str, Dict[str, Any]]] = {lab: {} for lab in labels}
    deadline = time.time() + timeout_s
    while True:
        for r in records.take():
            lab = r.get("library_label")
            if lab in got and str(r.get("qid")) in want:
                got[lab][str(r["qid"])] = {"right": right(r), "calls": tool_calls(r), "reward": float(r.get("strict_score") or 0.0)}
        if all(set(g) >= want for g in got.values()) or time.time() >= deadline:
            break
        time.sleep(poll_s)
    missing = {lab: len(want - set(g)) for lab, g in got.items() if want - set(g)}
    if missing:
        raise RuntimeError(f"validation trajectories missing for {missing} questions (labels {sorted(got)})")
    return got


class ValCurve:
    def __init__(self, cfg: Config, records: Optional[ValidationRecords] = None, timeout_s: float = 120.0, poll_s: float = 2.0):
        self.cfg = cfg
        self.path = cfg.loop_dir / FILE_NAME
        self.records = records or ValidationRecords(trajectory_dir(cfg))
        self.timeout_s, self.poll_s = timeout_s, poll_s
        self._qids: Optional[List[str]] = None

    def due(self, step: int) -> bool:
        """Before step ``step``'s update: steps 1, 1 + val_every, ... (weights after 0, val_every, ... updates)."""
        return (int(step) - 1) % self.cfg.val_every == 0

    def due_final(self, step: int) -> bool:
        """After the last step's update (the boundary of the last step)."""
        return int(step) == int(self.cfg.steps)

    def qids(self) -> List[str]:
        if self._qids is None:
            from cotap.utils import read_jsonl

            self._qids = [str(q["qid"]) for q in read_jsonl(self.cfg.data_dir / "val.jsonl")]
            if not self._qids or len(set(self._qids)) != len(self._qids):
                raise RuntimeError(f"val_curve: the validation set must be non-empty with distinct qids ({len(self._qids)} qids)")
        return self._qids

    def run(self, trainer: Any, step: int, replicas: Any = None, final: bool = False, train_mean_reward: Optional[float] = None) -> List[Dict[str, Any]]:
        """Answer the validation questions and append the curve line; -> the lines.  ``step`` = the step whose pre-update weights are validated (final: the last step, recorded as
        step + 1).  The replicas are woken (verl's contract: asleep -> ``wake`` = update_weights(global_steps)) only if they are asleep, and put to sleep again afterwards; awake
        replicas stay awake.  Raises RuntimeError on missing answers.  ``train_mean_reward`` (the step's training mean reward, only printed) goes into the console line."""
        qs = self.qids()
        was_awake = bool(getattr(replicas, "awake", True)) if replicas is not None else True
        t0 = time.time()
        if not was_awake:
            replicas.wake()
        try:
            res = answer_labels(trainer, self.records, [CURRENT_LABEL], qs, self.timeout_s, self.poll_s)
        finally:
            if not was_awake:
                replicas.sleep()
        rec_step = int(step) + 1 if final else int(step)
        got = [res[CURRENT_LABEL][q] for q in qs]
        n_right = sum(1 for g in got if g["right"])
        line = {"step": rec_step, "updates_before": rec_step - 1, "n": len(got), "strict_exact": round(n_right / len(got), 6), "n_right": n_right,
                "mean_reward": round(sum(g["reward"] for g in got) / len(got), 6), "mean_tool_calls": round(sum(g["calls"] for g in got) / len(got), 4),
                "when": "after_last_update" if final else "before_update", "seconds": round(time.time() - t0, 1), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:               # written only after every answer is present
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        print("[val_curve] step %d updates_before %d: %.4f reward %.4f calls %.2f%s" % (rec_step, rec_step - 1, line["strict_exact"], line["mean_reward"], line["mean_tool_calls"],
                                                                                         "" if train_mean_reward is None else f"; train mean reward {train_mean_reward:.4f}"), flush=True)
        return [line]

    def truncate(self, step: int) -> None:
        """A (re)start at ``step``: lines of steps >= step belong to an interrupted attempt and are set aside."""
        if not self.path.is_file():
            return
        lines = [l for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
        keep = [l for l in lines if int(json.loads(l)["step"]) < int(step)]
        if len(keep) != len(lines):
            os.replace(self.path, self.path.with_name(f"{self.path.name}.from_step{step}.{time.strftime('%Y%m%d-%H%M%S')}"))
            if keep:
                self.path.write_text("\n".join(keep) + "\n", encoding="utf-8")

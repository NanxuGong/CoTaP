"""verl patches for pilot rollouts.  The pilot rows themselves are made and put into the TransferQueue by the co-evolution loop (``cotap/optim/pilot.py``, inside
``on_sample_end``); here the trainer process is taught about them.  ``install_trainer`` patches ``PPOTrainer`` of verl's v1 trainer; nothing in site-packages is edited.

PPOTrainer._balance_batch            the pilot rows of the step (``pilot.take``: the keys and tags the loop injected) are appended to the batch meta before verl balances it; the
                                     field list of the meta is the one of the normal rows.  A slot made for another step is never used.
PPOTrainer._get_required_batch_multiple  the number of data-parallel ranks only.  verl's value is lcm(dp, ppo_mini_batch_size * n) = 384: a batch of 384 + E rows would be padded to
                                     768 and the update would take two optimizer steps, which breaks the exactly-on-policy premise of ``cotap/train/loss.py``.
PPOTrainer._compute_advantage        after verl's GRPO (grouped by uid: any group size, 8 + k) the field ``rollout_is_weights`` is written as the pilot flag per response token (1.0 in the
                                     rows tagged ``pilot``, 0.0 elsewhere) and added to the batch meta's field list (the actor fetches exactly ``batch.fields``).  The loss
                                     reads it as a flag, not as a weight.  A step without pilot rows writes nothing.
PPOTrainer._update_actor             verl's, with the global and the mini-batch size set to the number of rows, so the update is one optimizer step whatever the number of pilot rows;
                                     afterwards the optimizer steps are counted from the update's metrics and anything but exactly one raises.  The step's numbers (rows, pilot rows,
                                     padding rows, optimizer steps, grad norm, the loss monitoring sums) are recorded with ``pilot.record`` for the step log.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Sequence


# --------------------------------------------------------------------------- pure helpers (unit-tested without verl)
def append_pending(batch: Any, pend: Optional[Dict[str, Any]], step: int) -> Any:
    """-> the batch meta with the pending pilot rows appended (same partition, fields and extra info); ``batch`` itself when there is nothing to append.  A slot of another step, or one whose keys
    clash with the batch, raises (a pilot row must never be silently lost or doubled)."""
    if not pend:
        return batch
    if int(pend["step"]) != int(step):
        raise RuntimeError(f"pilot: the pending pilot rows are of step {pend['step']}, the trainer is at step {step}")
    clash = set(pend["keys"]) & set(batch.keys)
    if clash:
        raise RuntimeError(f"pilot: {len(clash)} pilot keys are already in the batch (e.g. {sorted(clash)[:2]})")
    if len(pend["keys"]) != len(pend["tags"]):
        raise RuntimeError("pilot: keys and tags of the pending pilot rows differ in length")
    return dataclasses.replace(batch, keys=list(batch.keys) + list(pend["keys"]), tags=list(batch.tags) + [dict(t) for t in pend["tags"]])


def with_fields(batch: Any, names: Sequence[str]) -> Any:
    """The batch meta that ``update_actor`` will fetch with, including the fields written AFTER the meta was made.  verl's ``_compute_advantage`` returns the meta of ITS put, whose
    ``fields`` lists the fields that existed then; the actor fetches exactly ``meta.fields``, so fields put later by a hook never reach the actor micro-batches unless they are added
    here.  ``fields`` None (= everything) is kept."""
    fields = getattr(batch, "fields", None)
    if fields is None:
        return batch
    have = list(fields)
    add = [n for n in names if n not in have]
    return dataclasses.replace(batch, fields=have + add) if add else batch


def row_flags(tags: Sequence[Optional[Dict[str, Any]]]) -> List[float]:
    return [1.0 if (t or {}).get("pilot") else 0.0 for t in tags]


def required_multiple(dp_size: int) -> int:
    """the batch size must be a multiple of the data-parallel size only (see the module docstring)."""
    return int(dp_size)


def optimizer_steps(raw_metrics: Dict[str, Any]) -> int:
    """the number of optimizer steps one ``update_actor`` call took, from its metrics BEFORE reduction: verl's ``train_mini_batch`` appends the metrics of every mini-batch iteration to one list per key
    (``append_to_dict``), the grad norm once per optimizer step.  Raises when the metric is missing or not a list (the guarantee cannot be checked)."""
    for key in ("actor/grad_norm", "grad_norm"):
        if key in raw_metrics:
            v = raw_metrics[key]
            if isinstance(v, (list, tuple)) or (hasattr(v, "__len__") and not isinstance(v, (str, bytes)) and getattr(v, "ndim", 1) >= 1):
                bad = [x for x in v if not math.isfinite(float(x))]
                if bad:                                  # verl's FSDP engine skips optimizer.step() for a non-finite grad norm but still reports it: that is not an update
                    raise RuntimeError(f"pilot: the grad norm of the update is not finite ({bad[:3]} of {len(v)} entries): the optimizer step was skipped, so this step did not update the model")
                return len(v)
            raise RuntimeError(f"pilot: cannot count the optimizer steps: actor/grad_norm is a {type(v).__name__}, not a list with one entry per optimizer step")
    raise RuntimeError(f"pilot: cannot count the optimizer steps: the update reported no actor/grad_norm (keys: {sorted(raw_metrics)[:12]})")


def check_no_rollout_is(config: Any) -> None:
    """``rollout_correction.rollout_is`` would fill the same ``rollout_is_weights`` field as the pilot flag (verl would write real importance weights that the loss would read as
    flags): refused.  ``config``: the trainer's config (``algorithm.rollout_correction``)."""
    alg = config.algorithm if hasattr(config, "algorithm") else config.get("algorithm")
    rc = alg.get("rollout_correction", None) if alg is not None else None
    ris = rc.get("rollout_is", None) if rc is not None else None
    if ris not in (None, "", False, "null", "none", "None"):
        raise RuntimeError(f"pilot: algorithm.rollout_correction.rollout_is={ris!r} is not allowed together with pilot rollouts (the field rollout_is_weights carries the pilot flag)")


def check_one_step(steps: int, rows: int) -> None:
    if steps != 1:
        raise RuntimeError(f"pilot: the actor update of this step took {steps} optimizer steps for {rows} rows; exactly one is required (the exactly-on-policy loss is wrong otherwise)")


# --------------------------------------------------------------------------- trainer process
def install_trainer(tb: Any = None) -> None:
    """patch ``PPOTrainer`` of verl's v1 trainer module (``tb``: a stand-in module for the tests; default the real one)."""
    import torch
    from tensordict import TensorDict

    if tb is None:
        from verl.trainer.ppo.v1 import trainer_base as tb
    TB = tb

    from cotap.optim import pilot as PILOT

    cls = TB.PPOTrainer
    if getattr(cls, "_cotap_pilot", False):
        return
    tq = TB.tq
    orig_balance, orig_adv = cls._balance_batch, cls._compute_advantage

    def _get_required_batch_multiple(self, dp_size):
        return required_multiple(dp_size)

    def _balance_batch(self, batch, metrics, *args, **kwargs):
        pend = PILOT.take()
        if pend is not None:
            n0 = len(batch)
            batch = append_pending(batch, pend, int(self.global_steps))
            print(f"[pilot] step {self.global_steps}: {len(pend['keys'])} pilot rows appended to the batch of {n0} rows", flush=True)
        return orig_balance(self, batch, metrics, *args, **kwargs)

    def _compute_advantage(self, batch, metrics):
        check_no_rollout_is(self.config)
        batch = orig_adv(self, batch, metrics)
        flags = row_flags(batch.tags)
        if not any(flags):
            return batch
        lens = [int(t["response_len"]) for t in batch.tags]
        nested = torch.nested.as_nested_tensor([torch.full((n,), f, dtype=torch.float32) for n, f in zip(lens, flags)], layout=torch.jagged)
        put_meta = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=TensorDict({"rollout_is_weights": nested}, batch_size=len(batch.keys)))
        batch = with_fields(batch, ["rollout_is_weights"])                        # the actor fetches exactly batch.fields
        stored = list(getattr(put_meta, "fields", None) or [])
        if (batch.fields is not None and "rollout_is_weights" not in batch.fields) or (stored and "rollout_is_weights" not in stored):
            raise RuntimeError(f"pilot: the pilot flag is not in the batch meta ({batch.fields}) / not stored ({stored})")
        return batch

    def _update_actor(self, batch, metrics):
        """verl's ``_update_actor`` with ONE mini-batch = the whole batch, plus the optimizer-step check."""
        if TB.is_distillation_enabled(self.config.get("distillation")):
            raise RuntimeError("pilot: distillation is not supported together with pilot rollouts")
        n_rows = len(batch.keys)
        actor = self.config.actor_rollout_ref.actor
        calculate_entropy = actor.calculate_entropy or (actor.entropy_coeff != 0.0)
        batch.extra_info.update({
            "calculate_entropy": calculate_entropy,
            "distillation_use_topk": False,
            "distillation_only": False,
            "global_batch_size": n_rows,
            "mini_batch_size": n_rows,                          # = the whole batch: one optimizer step per update
            "epochs": actor.ppo_epochs,
            "seed": actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        })
        if int(actor.ppo_epochs) != 1:
            raise RuntimeError("pilot: one optimizer step per update needs ppo_epochs == 1")
        pad = sum(1 for t in batch.tags if (t or {}).get("is_padding"))
        n_pilot = sum(1 for t in batch.tags if (t or {}).get("pilot"))
        step = next((int(t["global_steps"]) for t in batch.tags if (t or {}).get("global_steps") is not None), int(getattr(self, "global_steps", 0)))
        out = self.actor_rollout_wg.update_actor(batch)
        raw = TB.rename_dict(out["metrics"], "actor/")
        steps = optimizer_steps(raw)
        raw["perf/mfu/actor"] = raw.pop("actor/mfu")
        reduced = TB.reduce_metrics(raw)
        metrics.update(reduced)
        st = {"step": step, "batch_rows": n_rows, "normal_rows": n_rows - n_pilot - pad, "pilot_rows": n_pilot, "padding_rows": pad, "mini_batch_size": n_rows, "optimizer_steps": steps,
              "grad_norm": float(reduced["actor/grad_norm"]) if reduced.get("actor/grad_norm") is not None else None, "w": PILOT.w_stats(reduced)}
        PILOT.record(step, st)
        print(f"[pilot] step {step}: update {st}", flush=True)
        check_one_step(steps, n_rows)
        return batch

    cls._get_required_batch_multiple = _get_required_batch_multiple
    cls._balance_batch = _balance_batch
    cls._compute_advantage = _compute_advantage
    cls._update_actor = _update_actor
    cls._cotap_pilot = True
    print("[pilot] trainer wrappers installed: pilot rows appended before _balance_batch, no padding to the mini-batch multiple, one optimizer step per update, pilot flag for cotap_pilot", flush=True)

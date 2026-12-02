"""Exactly-on-policy update with policy shaping on pilot tokens: the ``cotap_pilot`` loss and the patch that skips verl's old-log-prob pass.

Skipping ``old_log_prob``.  verl's PPO loss is ``-A * clip(exp(logp - logp_old))`` with ``logp_old`` recomputed by one extra no-grad forward of the current policy.
With ``ppo_epochs = 1`` and ``ppo_mini_batch_size == train_batch_size`` the update is ONE optimizer step on the whole batch, so every micro-batch is evaluated at
exactly the parameters that produced ``logp_old``: the ratio is 1, the clip never fires and the gradient is ``-A * grad(logp)``.  The loss therefore evaluates
verl's vanilla loss with ``old_log_prob := log_prob.detach()``: identical value and gradient without the extra forward.  The rollout log-probs stand in for
``old_log_probs`` so that downstream field lookups keep working; the diagnostics computed from the old-log-prob pass (entropy, rollout-vs-trainer probability
metrics) are not produced.  ``install`` asserts the one-step condition from the trainer config.

Pilot rows.  A pilot answer was sampled with a hint in its prompt but is trained without it.  ``cotap/train/pilot_hook.py`` writes the pilot flag (1.0 on every
response position of a pilot row, 0.0 elsewhere) into verl's ``rollout_is_weights`` field, the only per-token side channel that reaches the loss.  On flagged
tokens the objective is the policy-shaped term ``A * f(pi)`` with ``f(pi) = pi / (pi + gamma)`` and no clipping, whose gradient weight is
``gamma * pi / (pi + gamma)^2``.  All other tokens keep the plain GRPO term bit for bit.  A step without pilot rows (no flag) is plain GRPO.

The module is imported (a) in every verl worker through ``actor_rollout_ref.model.external_lib`` (registers the loss) and (b) in the trainer process by
``cotap/train/dataset.py`` (``install`` patches ``PPOTrainer._compute_old_log_prob``).  ``PILOT_SHAPING_GAMMA`` (default 0.1) is read by the workers at every call.
"""
from __future__ import annotations

import os

PI_EDGES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9)        # bins of pi over the pilot tokens, for monitoring: [0, .05), [.05, .1), ..., [.9, 1]
LOSS_NAME = "cotap_pilot"


def shaping_gamma(env=None) -> float:
    """gamma of the shaping function from ``PILOT_SHAPING_GAMMA`` (exported by ``scripts/train.sh`` from the config); anything but a positive finite number raises."""
    e = os.environ if env is None else env
    gamma = float(e.get("PILOT_SHAPING_GAMMA", 0.1) or 0.1)
    if not gamma > 0.0 or gamma != gamma or gamma == float("inf"):
        raise ValueError(f"PILOT_SHAPING_GAMMA must be a positive finite number, got {gamma!r}")
    return gamma


def _register() -> None:
    import torch
    from verl.trainer.ppo import core_algos as CA

    vanilla = CA.get_policy_loss_fn("vanilla")

    def compute_policy_loss_cotap_pilot(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode="token-mean", config=None, rollout_is_weights=None):
        """``rollout_is_weights`` is the pilot flag here (None = a step without pilot rows = plain GRPO).  The loss value on pilot tokens is ``-A * f(pi)``; the gradient
        weight ``g = gamma * pi / (pi + gamma)^2`` goes through the per-token factor of the vanilla loss (applied after the clip, before the aggregation), so the
        normalisation is the one of the normal tokens.  A detached correction ``-A * (f - g)`` makes the reported value the shaping objective without touching the gradient.
        Monitoring sums over the pilot tokens: actor/pilot_n, pilot_pi_sum, pilot_shape_w_sum, pilot_obj_sum (sum of A * f(pi)) and pilot_pibin_0..6 (bins of ``PI_EDGES``)."""
        if rollout_is_weights is None:
            return vanilla(old_log_prob=log_prob.detach(), log_prob=log_prob, advantages=advantages, response_mask=response_mask,
                           loss_agg_mode=loss_agg_mode, config=config, rollout_is_weights=None)
        flag = rollout_is_weights > 0.5
        gamma = shaping_gamma()
        pi = torch.exp(log_prob.detach())
        g = gamma * pi / (pi + gamma) ** 2
        w = torch.where(flag, g, torch.ones_like(g))
        loss, metrics = vanilla(old_log_prob=log_prob.detach(), log_prob=log_prob, advantages=advantages, response_mask=response_mask,
                                loss_agg_mode=loss_agg_mode, config=config, rollout_is_weights=w)
        f = pi / (pi + gamma)
        corr = torch.where(flag, -advantages.detach() * (f - g), torch.zeros_like(g))
        loss = loss + CA.agg_loss(loss_mat=corr, loss_mask=response_mask, loss_agg_mode=loss_agg_mode, **config.global_batch_info)
        m = (response_mask.to(torch.bool) & flag).to(g.dtype)
        metrics = dict(metrics or {})
        metrics["actor/pilot_obj_sum"] = float((advantages.detach() * f * m).sum())
        metrics["actor/pilot_n"] = float(m.sum())
        metrics["actor/pilot_pi_sum"] = float((pi * m).sum())
        metrics["actor/pilot_shape_w_sum"] = float((g * m).sum())
        lo = 0.0
        for i, edge in enumerate(PI_EDGES):
            metrics[f"actor/pilot_pibin_{i}"] = float((((pi >= lo) & (pi < edge)).to(g.dtype) * m).sum())
            lo = edge
        metrics[f"actor/pilot_pibin_{len(PI_EDGES)}"] = float(((pi >= lo).to(g.dtype) * m).sum())
        return loss, metrics

    if LOSS_NAME not in CA.POLICY_LOSS_REGISTRY:      # idempotent: registered once per process
        CA.register_policy_loss(LOSS_NAME)(compute_policy_loss_cotap_pilot)


def install() -> None:
    """Trainer process: make verl's old-log-prob step a no-op that only stages the rollout log-probs as placeholder ``old_log_probs``."""
    from verl.trainer.ppo.v1 import trainer_base as TB

    cls = TB.PPOTrainer
    if getattr(cls, "_cotap_skip_old_logprob", False):
        return
    tq = TB.tq

    def _compute_old_log_prob(self, batch, metrics):
        cfg = self.config.actor_rollout_ref.actor
        assert int(cfg.get("ppo_epochs", 1)) == 1, "skipping old_log_prob needs ppo_epochs == 1"
        assert int(cfg.ppo_mini_batch_size) == int(self.config.data.train_batch_size), \
            "skipping old_log_prob needs ppo_mini_batch_size == train_batch_size (one optimizer step per batch)"
        assert cfg.policy_loss.get("loss_mode") == LOSS_NAME, f"skipping old_log_prob needs policy_loss.loss_mode={LOSS_NAME}"
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"])
        data["old_log_probs"] = data["rollout_log_probs"]          # placeholder, ignored by the loss
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("old_log_probs"))
        return batch

    cls._compute_old_log_prob = _compute_old_log_prob
    cls._cotap_skip_old_logprob = True
    print("[loss] old_log_prob forward pass skipped (exactly on-policy: ppo_epochs=1, one mini-batch)", flush=True)


_register()

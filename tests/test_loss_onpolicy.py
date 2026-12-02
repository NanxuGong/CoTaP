"""CPU test of cotap/train/loss.py: the registered pilot loss without pilot rows equals verl's vanilla PPO loss with old_log_prob = the no-grad log-probs of the same policy (identical value and gradient); a perturbed old_log_prob is ignored; install() patches the trainer once."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")


class _Cfg(dict):
    """minimal ActorConfig stand-in for compute_policy_loss_vanilla"""
    clip_ratio = 0.2
    clip_ratio_low = None
    clip_ratio_high = None
    clip_ratio_c = 3.0

    def __init__(self):
        super().__init__(clip_ratio_c=3.0)
        self.global_batch_info = {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None}
        self.loss_scale_factor = None


def test_the_pilot_loss_without_pilot_rows_equals_the_vanilla_loss() -> None:
    from cotap.train import loss as O
    from verl.trainer.ppo import core_algos as CA

    assert "cotap_pilot" in CA.POLICY_LOSS_REGISTRY
    vanilla, ours = CA.get_policy_loss_fn("vanilla"), CA.get_policy_loss_fn("cotap_pilot")
    cfg = _Cfg()
    g = torch.Generator().manual_seed(0)
    for trial in range(5):
        b, t = 6, 40
        logits = torch.randn(b, t, generator=g) * 2.0
        adv = torch.randn(b, 1, generator=g).expand(b, t).contiguous() * (1 + trial)
        mask = (torch.rand(b, t, generator=g) > 0.3).float()
        for mode in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean"):
            lp1 = logits.clone().requires_grad_(True)
            old = lp1.detach().clone()                       # what the separate no-grad pass would return (bit-identical forward)
            l1, m1 = vanilla(old_log_prob=old, log_prob=lp1, advantages=adv, response_mask=mask, loss_agg_mode=mode, config=cfg)
            l1.backward()
            lp2 = logits.clone().requires_grad_(True)
            l2, m2 = ours(old_log_prob=torch.zeros_like(lp2) + 123.0, log_prob=lp2, advantages=adv, response_mask=mask, loss_agg_mode=mode, config=cfg)
            l2.backward()
            assert torch.equal(l1, l2), (mode, l1.item(), l2.item())
            assert torch.equal(lp1.grad, lp2.grad), mode
            assert m2["actor/pg_clipfrac"] == 0.0 and m2["actor/ppo_kl"] == 0.0
    # the separate pass of the baseline differs from the live forward by at most bf16 noise: the gradient then differs by that factor only
    lp = torch.randn(4, 30, generator=g).requires_grad_(True)
    adv = torch.randn(4, 30, generator=g)
    mask = torch.ones(4, 30)
    old_noisy = lp.detach() + 1e-3 * torch.randn(4, 30, generator=g)
    vanilla(old_log_prob=old_noisy, log_prob=lp, advantages=adv, response_mask=mask, config=cfg)[0].backward()
    g_noisy = lp.grad.clone()
    lp.grad = None
    ours(old_log_prob=old_noisy, log_prob=lp, advantages=adv, response_mask=mask, config=cfg)[0].backward()
    rel = (g_noisy - lp.grad).abs().max() / lp.grad.abs().max()
    assert rel < 5e-3, rel
    from verl.trainer.ppo.v1 import trainer_base as TB

    before = TB.PPOTrainer._compute_old_log_prob
    O.install()
    O.install()
    assert TB.PPOTrainer._compute_old_log_prob is not before and TB.PPOTrainer._cotap_skip_old_logprob

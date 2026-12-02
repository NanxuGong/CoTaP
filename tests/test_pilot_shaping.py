"""Tests of the pilot loss with policy shaping (cotap/train/loss.py ``cotap_pilot``).

On the pilot tokens the per-token objective is A * f(pi_theta), f(pi) = pi / (pi + gamma), unclipped; its gradient is
A * gamma * pi / (pi + gamma)^2 * grad log pi.  The normal rows keep the plain GRPO term.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

from verl.trainer.ppo import core_algos as CA  # noqa: E402

from cotap.optim import pilot as P  # noqa: E402
from cotap.train import loss as OS  # noqa: E402
from tests.test_pilot_hook import batch, run


@pytest.fixture
def shaping(monkeypatch):
    monkeypatch.delenv("PILOT_SHAPING_GAMMA", raising=False)
    return monkeypatch


def reference_grad(logits, adv, mask, flag, gamma):
    """the gradient of the objective  -1/N * sum_t [ A * f(pi_t) on the pilot tokens, A * log pi_t on the others ]  (N = the tokens of the batch: token-mean) by autograd."""
    lp = logits.clone().requires_grad_(True)
    pi = torch.exp(lp)
    f = pi / (pi + gamma)
    obj = torch.where(flag > 0.5, adv * f, adv * lp)
    loss = -(obj * mask).sum() / mask.sum()
    loss.backward()
    return lp.grad.clone()


def test_normal_rows_are_identical_to_the_plain_loss_and_pilot_rows_match_the_hand_computed_gradient(shaping):
    plain, pilot = CA.get_policy_loss_fn("cotap_pilot"), CA.get_policy_loss_fn("cotap_pilot")
    for seed in range(5):
        logits, old, adv, mask, flag = batch(seed=seed, n_pilot=3)
        _l0, g0, _ = run(plain, logits, old, adv, mask, None)
        _l1, g1, m = run(pilot, logits, old, adv, mask, flag)
        normal = (flag == 0)
        assert torch.equal(g1[normal], g0[normal])                                                         # normal rows: bit for bit
        ref = reference_grad(logits, adv, mask, flag, 0.1)
        assert torch.allclose(g1, ref, rtol=1e-5, atol=1e-8), seed                                         # pilot rows: gradient of A * pi / (pi + gamma)
        assert not torch.allclose(g1[flag == 1], g0[flag == 1])
        sel = (mask > 0) & (flag > 0.5)
        pi = torch.exp(logits)
        assert m["actor/pilot_n"] == pytest.approx(float(sel.sum())) and m["actor/pilot_pi_sum"] == pytest.approx(float(pi[sel].sum()), rel=1e-5)
        assert m["actor/pilot_shape_w_sum"] == pytest.approx(float((0.1 * pi / (pi + 0.1) ** 2)[sel].sum()), rel=1e-5)
        assert sum(m[f"actor/pilot_pibin_{i}"] for i in range(7)) == pytest.approx(m["actor/pilot_n"])
        assert m["actor/pilot_pibin_6"] == pytest.approx(float((pi[sel] >= 0.9).sum()))


def test_gradient_weight_formula_peaks_at_pi_equal_gamma_and_has_no_clipping_or_old_logprob_dependence(shaping):
    pilot = CA.get_policy_loss_fn("cotap_pilot")
    gamma = 0.1
    pis = torch.tensor([[0.001, 0.05, 0.1, 0.3, 0.7, 0.999]])
    logits = torch.log(pis)
    adv, mask, flag = torch.ones(1, 6), torch.ones(1, 6), torch.ones(1, 6)
    for old in (logits - 0.5, logits + 3.0, torch.full_like(logits, 1e4)):                              # the sampling-context log-probs play no role: no importance ratio, no clip
        _l, g, _m = run(pilot, logits, old, adv, mask, flag)
        w = -g * 6                                                                                           # d loss / d logp = -A * weight / N
        assert torch.allclose(w[0], gamma * pis[0] / (pis[0] + gamma) ** 2, rtol=1e-5)
    assert float(w[0, 2]) == pytest.approx(0.25, rel=1e-5) and float(w[0, 2]) == max(w[0].tolist())       # the maximum 1/4 at pi = gamma
    _l, g, _m = run(pilot, logits, logits, -adv, mask, flag)
    assert torch.allclose(-g * 6, -(gamma * pis / (pis + gamma) ** 2), rtol=1e-5)                          # a negative advantage pushes the token down with the same weight


def test_gamma_is_wired_through_the_environment(shaping):
    pilot = CA.get_policy_loss_fn("cotap_pilot")
    logits, old, adv, mask, flag = batch(seed=2, n_pilot=4)
    grads = {}
    for gamma in ("0.1", "0.4"):
        shaping.setenv("PILOT_SHAPING_GAMMA", gamma)
        _l, g, _m = run(pilot, logits, old, adv, mask, flag)
        assert torch.allclose(g, reference_grad(logits, adv, mask, flag, float(gamma)), rtol=1e-5, atol=1e-8)
        grads[gamma] = g
    assert not torch.allclose(grads["0.1"], grads["0.4"])
    assert OS.shaping_gamma({"PILOT_SHAPING_GAMMA": "0.25"}) == 0.25 and OS.shaping_gamma({}) == 0.1
    for bad in ("-1", "nan", "inf"):
        with pytest.raises(ValueError):
            OS.shaping_gamma({"PILOT_SHAPING_GAMMA": bad})


def test_a_step_without_pilot_rows_is_vanilla_grpo_exactly(shaping):
    vanilla, pilot = CA.get_policy_loss_fn("vanilla"), CA.get_policy_loss_fn("cotap_pilot")
    logits, old, adv, mask, flag = batch(seed=1)
    l0, g0, _ = run(vanilla, logits, logits.clone(), adv, mask, None)                                        # on-policy: old = the same log-probs
    l1, g1, m1 = run(pilot, logits, old, adv, mask, None)
    assert torch.equal(l0, l1) and torch.equal(g0, g1) and "actor/pilot_n" not in m1
    l2, g2, m2 = run(pilot, logits, old, adv, mask, torch.zeros_like(flag))                                  # a flag field without a pilot row: the normal gradient
    assert torch.equal(g0, g2) and m2["actor/pilot_n"] == 0.0


def test_w_stats_reads_the_shaping_metrics():
    m = {"actor/pilot_n": 100.0, "actor/pilot_pi_sum": 40.0, "actor/pilot_shape_w_sum": 12.0, **{f"actor/pilot_pibin_{i}": v for i, v in enumerate([10, 10, 10, 20, 20, 10, 20])}}
    w = P.w_stats(m)
    assert w["mean_pi"] == pytest.approx(0.4) and w["mean_shaping_weight"] == pytest.approx(0.12)
    assert w["share_pi_lt_0.1"] == pytest.approx(0.2) and w["share_pi_lt_0.5"] == pytest.approx(0.5) and w["share_pi_ge_0.9"] == pytest.approx(0.2) and sum(w["bins"].values()) == pytest.approx(1.0)
    assert P.w_stats({"actor/pilot_n": 0.0}) == {"pilot_tokens_in_loss": 0.0}


def test_the_logged_loss_value_is_the_shaping_objective_and_the_gradient_is_unchanged(shaping):
    pilot = CA.get_policy_loss_fn("cotap_pilot")
    for seed in range(4):
        logits, old, adv, mask, flag = batch(seed=seed, n_pilot=3)
        loss, g, m = run(pilot, logits, old, adv, mask, flag)
        pi = torch.exp(logits)
        f = pi / (pi + 0.1)
        obj = torch.where(flag > 0.5, adv * f, adv * 1.0)                         # pilot tokens A * f(pi); the normal rows' value is vanilla's -A * (ratio = 1)
        assert float(loss) == pytest.approx(float(-(obj * mask).sum() / mask.sum()), rel=1e-5)
        assert torch.allclose(g, reference_grad(logits, adv, mask, flag, 0.1), rtol=1e-5, atol=1e-8)
        sel = (mask > 0) & (flag > 0.5)
        assert m["actor/pilot_obj_sum"] == pytest.approx(float((adv * f)[sel].sum()), rel=1e-5)
    # another aggregation mode and another gamma: the value still follows the same agg_loss as the rest
    shaping.setenv("PILOT_SHAPING_GAMMA", "0.3")
    logits, old, adv, mask, flag = batch(seed=7, n_pilot=2)
    loss, g, _m = run(pilot, logits, old, adv, mask, flag, mode="seq-mean-token-mean")
    pi = torch.exp(logits)
    obj = torch.where(flag > 0.5, adv * pi / (pi + 0.3), adv * 1.0)
    per_seq = (obj * mask).sum(1) / mask.sum(1).clamp(min=1)
    assert float(loss) == pytest.approx(float(-per_seq.mean()), rel=1e-4)

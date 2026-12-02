"""Tests of the pilot-rollout update (cotap/train/loss.py ``cotap_pilot``, cotap/train/pilot_hook.py): the loss on pilot rows only, and the trainer wrappers on a fake trainer class (one optimizer step per training step, no padding of the batch)."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

from verl.trainer.ppo import core_algos as CA  # noqa: E402

from cotap.optim import pilot as P  # noqa: E402
from cotap.train import loss as onpolicy_skip  # noqa: E402,F401  (registers the losses)
from cotap.train import pilot_hook as H  # noqa: E402


class _Cfg(dict):
    """minimal ActorConfig stand-in for the vanilla policy loss (as test_loss_onpolicy.py)"""
    clip_ratio = 0.2
    clip_ratio_low = None
    clip_ratio_high = None
    clip_ratio_c = 3.0

    def __init__(self):
        super().__init__(clip_ratio_c=3.0)
        self.global_batch_info = {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None}
        self.loss_scale_factor = None


# the loss on the pilot rows only
def batch(b=8, t=24, n_pilot=3, seed=0, shift=-0.7):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(b, t, generator=g) * 1.5
    old = logits + shift + torch.randn(b, t, generator=g) * 0.6                    # the rollout (hint-context) log-probs: sometimes above, sometimes below the trainer's
    adv = torch.randn(b, 1, generator=g).expand(b, t).contiguous()
    mask = (torch.rand(b, t, generator=g) > 0.25).float()
    flag = torch.zeros(b, t)
    flag[b - n_pilot:] = 1.0                                                       # the last rows are the pilot rows
    return logits, old, adv, mask, flag


def run(fn, logits, old, adv, mask, flag, mode="token-mean"):
    lp = logits.clone().requires_grad_(True)
    loss, m = fn(old_log_prob=old, log_prob=lp, advantages=adv, response_mask=mask, loss_agg_mode=mode, config=_Cfg(), rollout_is_weights=flag)
    loss.backward()
    return loss.detach(), lp.grad.clone(), m


def test_the_pilot_loss_is_registered_and_without_pilot_rows_it_is_vanilla_grpo_bit_for_bit():
    assert "cotap_pilot" in CA.POLICY_LOSS_REGISTRY
    vanilla, pilot = CA.get_policy_loss_fn("vanilla"), CA.get_policy_loss_fn("cotap_pilot")
    for seed in range(4):
        logits, old, adv, mask, flag = batch(seed=seed)
        for mode in ("token-mean", "seq-mean-token-sum", "seq-mean-token-mean"):
            lp = logits.clone().requires_grad_(True)
            l0, _ = vanilla(old_log_prob=lp.detach(), log_prob=lp, advantages=adv, response_mask=mask, loss_agg_mode=mode, config=_Cfg())       # on-policy: old = the same log-probs
            l0.backward()
            g0 = lp.grad.clone()
            for fl in (None, torch.zeros_like(flag)):                              # no flag field at all / a flag field that is all zero
                l1, g1, _ = run(pilot, logits, old, adv, mask, fl, mode)
                assert torch.equal(l0.detach(), l1) and torch.equal(g0, g1), (seed, mode)


def test_the_pilot_loss_is_the_one_the_skip_installer_accepts():
    import inspect

    assert "LOSS_NAME" in inspect.getsource(onpolicy_skip.install) and onpolicy_skip.LOSS_NAME == "cotap_pilot"


# the group advantage of 8 + k answers
def test_grpo_advantage_over_a_group_of_8_plus_k_with_a_judge_row_that_has_a_masked_prefix():
    from verl.protocol import DataProto
    from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories

    scores = {"A": [1, 0, 0, 1, 0, 0, 0, 0, 1, 1], "B": [0, 0, 0, 0, 0, 0, 0, 0], "C": [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1]}          # 8 + 2, plain 8 (zero variance), 8 + 3
    keys, uids, rew, mask = [], [], [], []
    T = 14
    for u, ss in scores.items():
        for s, sc in enumerate(ss):
            keys.append(f"{u}_{s}_0")
            uids.append(u)
            m = torch.zeros(T)
            start = 5 if (s >= 8 and u == "A") else 0                                 # a judge pilot: the copied prefix has response_mask 0
            m[start:start + 6] = 1
            r = torch.zeros(T)
            r[start + 5] = float(sc)                                                  # rm_scores[-1] = reward at the last generated token (verl: the last response position)
            mask.append(m)
            rew.append(r)
    data = DataProto.from_dict(tensors={"token_level_rewards": torch.stack(rew), "response_mask": torch.stack(mask)}, non_tensors={"uid": np.array(uids, dtype=object)})
    out = compute_advantage_for_multi_trajectories(data, batch_keys=keys, adv_estimator=CA.AdvantageEstimator.GRPO, num_repeat=8, norm_adv_by_std_in_grpo=True)
    adv = out.batch["advantages"]
    for u, ss in scores.items():
        v = torch.tensor(ss, dtype=torch.float32)
        expect = (v - v.mean()) / (v.std() + 1e-6)                                    # mean / std over ALL answers of the group, pilots included (C3)
        rows = [i for i, x in enumerate(uids) if x == u]
        for i, e in zip(rows, expect):
            got = adv[i][mask[i] > 0]
            assert got.shape == (6,) and torch.allclose(got, e.expand(6), atol=1e-5), (u, i)
            assert float(adv[i][mask[i] == 0].abs().sum()) == 0.0                     # nothing on the masked prefix
    assert float(adv[[i for i, x in enumerate(uids) if x == "B"]].abs().sum()) == 0.0
    a = torch.tensor(scores["A"], dtype=torch.float32)
    assert (a.mean().item(), a.std().item()) == pytest.approx((0.4, a.std().item())) and len(scores["A"]) == 10 and len(scores["C"]) == 11     # groups of 8 + k really have other statistics than the first 8


# 384 + E rows, no padding, one optimizer step
class Meta:
    """a KVBatchMeta stand-in with the dataclass behaviour the wrapper relies on (dataclasses.replace)."""
    pass


def make_meta(n_normal, n_pilot=0, step=3):
    from transfer_queue import KVBatchMeta

    keys = [f"u{i // 8}_{i % 8}_0" for i in range(n_normal)]
    tags = [{"status": "success", "global_steps": step, "response_len": 7 + i % 5, "prompt_len": 11, "seq_len": 18 + i % 5, "min_global_steps": step, "max_global_steps": step} for i in range(n_normal)]
    return KVBatchMeta(keys=keys, tags=tags, partition_id="train", fields=None, extra_info={"temperature": 1.0}), keys, tags


def pilot_rows(n, step=3):
    keys = [f"u{j % 6}_{8 + j // 6}_0" for j in range(n)]
    tags = [{"status": "success", "global_steps": step, "response_len": 9, "prompt_len": 11, "seq_len": 20, "pilot": 1, "pilot_op": "route"} for _ in range(n)]
    return keys, tags


class FakeWG:
    """the actor worker group: counts the mini-batch iterations exactly as train_mini_batch does (dp ranks, mini_batch_size per dp = mini // dp, iterations = rows per dp // mini per dp)."""

    def __init__(self, dp=3, double=False):
        self.dp, self.double, self.calls = dp, double, []

    def update_actor(self, batch):
        info = dict(batch.extra_info)
        n, mini = len(batch.keys), info["mini_batch_size"]
        assert mini % self.dp == 0 and n % self.dp == 0, (n, mini, self.dp)
        iters = (n // self.dp) // (mini // self.dp) * info["epochs"]
        self.calls.append({"rows": n, "mini": mini, "iters": iters, "global": info["global_batch_size"]})
        k = iters * (2 if self.double else 1)
        m = {"grad_norm": [0.5] * k, "mfu": [0.1] * k, "pg_loss": [0.0] * k, "actor/pilot_n": [200.0] * k, "actor/pilot_pi_sum": [60.0] * k, "actor/pilot_shape_w_sum": [50.0] * k,
             **{f"actor/pilot_pibin_{i}": [v] * k for i, v in enumerate([10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 100.0])}}
        return {"metrics": m}


def fake_tb(real_multiple, tq=None):
    """a stand-in for verl.trainer.ppo.v1.trainer_base with VERL'S OWN batch-multiple rule and update-size rule."""
    class PPOTrainer:
        def __init__(self, n_normal, n_pilot=0, dp=3, mini=48, n=8, double=False, step=3):
            self.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(ppo_mini_batch_size=mini, ppo_epochs=1, calculate_entropy=False, entropy_coeff=0.0, data_loader_seed=42, shuffle=False),
                                                                          rollout=SimpleNamespace(n=n, temperature=1.0)), get=lambda k, d=None: None)
            self.dp, self.global_steps, self.actor_rollout_wg = dp, step, FakeWG(dp, double)
            self.use_critic = False
            self.padded: List[int] = []

        def _get_required_batch_multiple(self, dp_size):
            return real_multiple(self, dp_size)

        def _balance_batch(self, batch, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
            m = self._get_required_batch_multiple(self.dp)
            pad = (-len(batch.keys)) % m
            self.padded.append(pad)
            if pad:
                batch = dataclasses.replace(batch, keys=list(batch.keys) + [f"pad_{i}_0" for i in range(pad)], tags=list(batch.tags) + [{"is_padding": True, "response_len": 1, "global_steps": self.global_steps} for _ in range(pad)])
            self.balanced = batch
            return batch

        def _compute_advantage(self, batch, metrics):
            return batch

        def _update_actor(self, batch, metrics):                                    # verl's rule: the mini-batch is ppo_mini_batch_size * n = 384, whatever the batch size
            a = self.config.actor_rollout_ref.actor
            mini = a.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
            batch.extra_info.update({"global_batch_size": mini, "mini_batch_size": mini, "epochs": a.ppo_epochs})
            out = self.actor_rollout_wg.update_actor(batch)
            metrics.update({k: float(np.mean(v)) for k, v in out["metrics"].items()})
            return batch

    def rename_dict(d, prefix=""):
        return {k if k.startswith(prefix) else prefix + k: v for k, v in d.items()}

    def reduce_metrics(d):
        return {k: float(np.mean(v)) for k, v in d.items()}

    class FakeTQMod:
        def __init__(self):
            self.puts = []

        def kv_batch_put(self, keys, partition_id, fields=None, tags=None):
            self.puts.append({"keys": list(keys), "fields": fields})
            return SimpleNamespace(fields=["rollout_is_weights"] if fields is not None else [])

    return SimpleNamespace(PPOTrainer=PPOTrainer, tq=tq or FakeTQMod(), rename_dict=rename_dict, reduce_metrics=reduce_metrics, is_distillation_enabled=lambda cfg: False)


def verl_multiple(self, dp_size):
    """verl 0.9.1 PPOTrainer._get_required_batch_multiple (trainer_base.py:1589-1606), read from the installed class"""
    from verl.trainer.ppo.v1 import trainer_base as TB

    stub = SimpleNamespace(use_critic=False, global_steps=1, config=SimpleNamespace(trainer=SimpleNamespace(critic_warmup=0), actor_rollout_ref=SimpleNamespace(
        actor=SimpleNamespace(ppo_mini_batch_size=48), rollout=SimpleNamespace(n=8))))
    return TB.PPOTrainer._get_required_batch_multiple(stub, dp_size)


@pytest.fixture(autouse=True)
def _fresh_slots():
    P.clear()
    P._LAST.clear()
    yield
    P.clear()


def installed(**kw):
    tb = fake_tb(verl_multiple)
    H.install_trainer(tb)
    return tb


def step_of(tb, n_normal, n_pilot, **kw):
    """_balance_batch -> _compute_advantage -> _update_actor of the (patched) fake trainer, with the pilot rows pending as the step loop leaves them"""
    t = tb.PPOTrainer(n_normal, n_pilot, **kw)
    meta, _k, _t = make_meta(n_normal)
    if n_pilot:
        pk, pt = pilot_rows(n_pilot)
        P.set_pending(3, pk, pt)
    metrics: Dict[str, Any] = {}
    b = t._balance_batch(meta, metrics)
    b = t._compute_advantage(b, metrics)
    t._update_actor(b, metrics)
    return t, b, metrics


def test_the_unpatched_rules_pad_384_plus_E_to_768_and_update_twice():
    """the problem (trainer_base.py:1589-1606, 1829-1855): lcm(dp, ppo_mini_batch_size * n) = 384, so 384 + E rows become 768 and the update takes TWO optimizer steps"""
    tb = fake_tb(verl_multiple)
    assert verl_multiple(None, 3) == 384
    t = tb.PPOTrainer(384, 30)
    meta, _k, _t = make_meta(384)
    pk, pt = pilot_rows(30)
    meta = H.append_pending(meta, {"step": 3, "keys": pk, "tags": pt}, 3)
    b = t._balance_batch(meta, {})
    assert len(b.keys) == 768 and t.padded == [354]
    t._update_actor(b, {})
    assert t.actor_rollout_wg.calls[-1]["iters"] == 2


@pytest.mark.parametrize("E", [0, 1, 30, 47, 48])
def test_with_the_wrappers_384_plus_E_rows_are_not_padded_to_a_multiple_of_384_and_the_update_is_one_optimizer_step(E):
    tb = installed()
    t, b, metrics = step_of(tb, 384, E)
    assert H.required_multiple(3) == 3 and t._get_required_batch_multiple(3) == 3
    pad = (-(384 + E)) % 3
    assert t.padded == [pad] and len(b.keys) == 384 + E + pad                                      # only the padding that dp needs (at most dp - 1 rows)
    call = t.actor_rollout_wg.calls[-1]
    assert call["rows"] == 384 + E + pad and call["mini"] == call["rows"] == call["global"] and call["iters"] == 1                    # ONE mini-batch = the whole batch
    st = P.last_stats(3)
    assert st["optimizer_steps"] == 1 and st["batch_rows"] == 384 + E + pad and st["pilot_rows"] == E and st["padding_rows"] == pad and st["normal_rows"] == 384
    assert metrics["actor/grad_norm"] == 0.5


def test_a_step_that_takes_more_than_one_optimizer_step_stops_the_run():
    tb = installed()
    with pytest.raises(RuntimeError, match="took 2 optimizer steps"):
        step_of(tb, 384, 30, double=True)                                                          # a worker that iterates twice (as verl would on 768 rows) is caught
    with pytest.raises(RuntimeError, match="cannot count the optimizer steps"):
        H.optimizer_steps({"actor/pg_loss": [1.0]})
    with pytest.raises(RuntimeError, match="not a list"):
        H.optimizer_steps({"actor/grad_norm": 0.3})
    assert H.optimizer_steps({"actor/grad_norm": [0.1]}) == 1 and H.optimizer_steps({"actor/grad_norm": [0.1, 0.2]}) == 2
    H.check_one_step(1, 10)
    with pytest.raises(RuntimeError, match="exactly one"):
        H.check_one_step(0, 10)


def test_the_pilot_rows_join_the_batch_before_balancing_and_the_flag_marks_them():
    tb = installed()
    t, b, metrics = step_of(tb, 384, 30)
    assert len(t.balanced.keys) == 414 and len([k for k in t.balanced.keys if k.startswith("u") and int(k.split("_")[1]) >= 8]) == 30
    puts = tb.tq.puts
    assert len(puts) == 1 and puts[0]["keys"] == list(b.keys)
    flag = puts[0]["fields"]["rollout_is_weights"]
    assert flag.is_nested and flag.shape[0] == 414
    lens = flag.offsets().diff().tolist()
    assert lens == [int(tg["response_len"]) for tg in b.tags]                                         # one flag per response token of every row
    vals = flag.values()
    off = flag.offsets()
    marked = [i for i in range(len(b.keys)) if float(vals[off[i]:off[i + 1]].min()) == 1.0]
    assert marked == [i for i, tg in enumerate(b.tags) if tg.get("pilot")] and len(marked) == 30 and float(vals[off[marked[0]]:off[marked[0] + 1]].max()) == 1.0
    assert P.take() is None                                                                          # the pending slot is consumed


def test_a_step_without_pilot_rows_writes_no_flag_field_so_the_loss_is_plain_grpo():
    tb = installed()
    t, b, metrics = step_of(tb, 384, 0)
    assert tb.tq.puts == [] and len(b.keys) == 384 and P.last_stats(3)["pilot_rows"] == 0


def test_a_stale_or_clashing_pending_slot_is_never_used():
    meta, _k, _t = make_meta(16)
    pk, pt = pilot_rows(2)
    with pytest.raises(RuntimeError, match="step 4"):
        H.append_pending(meta, {"step": 4, "keys": pk, "tags": pt}, 3)
    with pytest.raises(RuntimeError, match="already in the batch"):
        H.append_pending(meta, {"step": 3, "keys": [meta.keys[0]], "tags": [{}]}, 3)
    assert H.append_pending(meta, None, 3) is meta
    ok = H.append_pending(meta, {"step": 3, "keys": pk, "tags": pt}, 3)
    assert len(ok.keys) == 18 and ok.partition_id == "train" and len(meta.keys) == 16 and ok.extra_info == meta.extra_info


def test_the_w_distribution_reaches_the_recorded_stats():
    tb = installed()
    step_of(tb, 384, 30)
    w = P.last_stats(3)["w"]
    assert w["mean_pi"] == pytest.approx(0.3) and w["mean_shaping_weight"] == pytest.approx(0.25) and w["share_pi_ge_0.9"] == pytest.approx(0.5)


def test_install_is_idempotent_and_the_real_classes_keep_their_rules_until_installed():
    tb = installed()
    H.install_trainer(tb)
    assert tb.PPOTrainer._cotap_pilot is True
    from verl.trainer.ppo.v1 import trainer_base as TB

    assert not getattr(TB.PPOTrainer, "_cotap_pilot", False), "importing the module must not patch the real trainer"
    assert verl_multiple(None, 3) == 384


def test_verls_own_padding_helper_pads_to_768_with_the_old_rule_and_not_at_all_with_ours(monkeypatch):
    """the real ``upsample_batch_to_divisible_size`` with a fake TransferQueue: 414 rows -> +354 padding rows for 384, nothing for dp = 3"""
    from transfer_queue import KVBatchMeta
    from verl.trainer.ppo import padding_utils as PU

    class TQ:
        puts: List[Any] = []

        @staticmethod
        def kv_batch_get(keys, partition_id):
            row = {"prompts": torch.arange(5), "responses": torch.arange(4), "response_mask": torch.ones(4, dtype=torch.long), "rollout_log_probs": torch.zeros(4), "rm_scores": torch.zeros(4),
                   "input_ids": torch.arange(9), "loss_mask": torch.ones(4, dtype=torch.long), "position_ids": torch.arange(4 * 9).reshape(4, 9), "uid": "u", "session_id": 0, "num_turns": 3}
            return [row]

        @staticmethod
        def kv_batch_put(keys, partition_id, fields=None, tags=None):
            TQ.puts.append(len(keys))

    monkeypatch.setattr(PU, "tq", TQ)
    monkeypatch.setattr(PU, "list_of_dict_to_tensordict", lambda rows: rows)
    meta = KVBatchMeta(keys=[f"u{i}_0_0" for i in range(414)], tags=[{"seq_len": 10, "response_len": 4, "prompt_len": 6} for _ in range(414)], partition_id="train")
    assert len(PU.upsample_batch_to_divisible_size(meta, verl_multiple(None, 3), 0).keys) == 768
    assert len(PU.upsample_batch_to_divisible_size(meta, H.required_multiple(3), 0).keys) == 414
    meta2 = KVBatchMeta(keys=[f"u{i}_0_0" for i in range(415)], tags=[{"seq_len": 10, "response_len": 4, "prompt_len": 6} for _ in range(415)], partition_id="train")
    assert len(PU.upsample_batch_to_divisible_size(meta2, H.required_multiple(3), 0).keys) == 417
# ================================================================ guards
def test_a_non_finite_grad_norm_is_an_error_not_an_update():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="not finite"):
            H.optimizer_steps({"actor/grad_norm": [bad]})
    assert H.optimizer_steps({"actor/grad_norm": [0.0]}) == 1
    tb = installed()
    t = tb.PPOTrainer(384, 3)
    t.actor_rollout_wg.update_actor = lambda batch: {"metrics": {"grad_norm": [float("nan")], "mfu": [0.1]}}
    meta, _k, _t = make_meta(384)
    with pytest.raises(RuntimeError, match="optimizer step was skipped"):
        t._update_actor(meta, {})
    assert P.last_stats(3) is None                                                               # nothing recorded as an update


def test_rollout_is_weights_from_verls_rollout_correction_are_refused():
    ok = SimpleNamespace(algorithm={"rollout_correction": None})
    H.check_no_rollout_is(ok)
    H.check_no_rollout_is(SimpleNamespace(algorithm={"rollout_correction": {"rollout_is": None}}))
    H.check_no_rollout_is(SimpleNamespace(algorithm={}))
    for v in ("token", "sequence"):
        with pytest.raises(RuntimeError, match="rollout_is"):
            H.check_no_rollout_is(SimpleNamespace(algorithm={"rollout_correction": {"rollout_is": v}}))
    tb = installed()
    t = tb.PPOTrainer(384, 0)
    t.config.algorithm = {"rollout_correction": {"rollout_is": "token"}}
    meta, _k, _t = make_meta(384)
    with pytest.raises(RuntimeError, match="not allowed together with pilot"):
        t._compute_advantage(meta, {})

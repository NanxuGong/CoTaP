"""verl integration of the co-evolution loop.  With ``COTAP_CONFIG=<run yaml>`` in the trainer's environment (``scripts/train.sh`` exports it) three callbacks of
verl's synchronous trainer (``PPOTrainerSync``) are wrapped once; nothing else in verl changes:

    on_train_begin   before the first rollout: the loop restores the library of the step training starts from (``CoEvolutionLoop.sync``)
    on_sample_end    after the step's rollouts are sampled, before reward / advantage / update.  verl's own callback puts the rollout replicas to sleep; then the loop
                     runs (communication, pilot rollouts, validation); it wakes the replicas itself when it needs them (``update_weights``: the actor is not updated yet, so
                     they get the weights of this step again)
    on_step_end      the step boundary, after verl's own callback has synced the updated weights to the replicas (they are awake): the tool optimizer's candidates are gated
                     on the updated model and the adopted library goes live together with the new weights, before the next step's sampling
"""
from __future__ import annotations

import os
from typing import Any

ENV = "COTAP_CONFIG"


def install_from_env() -> bool:
    path = os.environ.get(ENV)
    if not path:
        return False
    install(path)
    return True


def install(config_path: str, cls: Any = None) -> None:
    if cls is None:
        from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync as cls
    if getattr(cls.on_sample_end, "_cotap_hooked", False):
        return
    begin0, sample0, end0 = cls.on_train_begin, cls.on_sample_end, cls.on_step_end

    def loop_of(self):
        if getattr(self, "_cotap_loop", None) is None:
            from cotap.config import Config
            from cotap.train.coevolution import CoEvolutionLoop

            self._cotap_loop = CoEvolutionLoop(Config.load(config_path))
        return self._cotap_loop

    def on_train_begin(self):
        loop_of(self).sync(int(self.global_steps))      # before verl's callback, which may already submit rollouts
        begin0(self)

    def on_sample_end(self):
        sample0(self)                                   # the replicas sleep
        replicas = loop_of(self).make_replicas(self)
        replicas.mark_asleep()
        loop_of(self).on_step(self, int(self.global_steps), replicas)

    def on_step_end(self):
        end0(self)                                      # verl: update_weights -> the replicas are awake with the updated weights
        replicas = loop_of(self).make_replicas(self)
        replicas.mark_awake()
        loop_of(self).on_step_end(self, int(self.global_steps), replicas)

    on_train_begin._cotap_hooked = on_sample_end._cotap_hooked = on_step_end._cotap_hooked = True
    cls.on_train_begin, cls.on_sample_end, cls.on_step_end = on_train_begin, on_sample_end, on_step_end

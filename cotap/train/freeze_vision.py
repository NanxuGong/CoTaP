"""Freeze the policy's vision tower during RL.  Imported in every verl worker through ``actor_rollout_ref.model.external_lib`` (``cotap/train/worker_libs.py``).

verl 0.9.1 declares ``actor.freeze_vision_tower`` but never reads it, so the vision weights would move like the language weights.  This module wraps
``FSDPEngine._build_module`` so that, for training engines (not the forward-only reference engine), every parameter under a ``visual`` submodule gets
``requires_grad=False`` before FSDP wrapping and optimizer construction.  The image still runs through the frozen tower in every forward pass.  Needs FSDP2
(per-parameter requires_grad).
"""
from __future__ import annotations

import os


def _patch() -> None:
    from verl.workers.engine.fsdp import transformer_impl as T

    cls = T.FSDPEngine
    if getattr(cls, "_cotap_freeze_vision", False):
        return
    orig = cls._build_module

    def _build_module(self):
        module = orig(self)
        if not getattr(self.engine_config, "forward_only", False):
            n = n_el = 0
            for name, p in module.named_parameters():
                if ".visual." in f".{name}." or name.startswith("visual."):
                    p.requires_grad_(False)
                    n += 1
                    n_el += p.numel()
            print(f"[freeze_vision] pid {os.getpid()}: froze {n} vision-tower tensors ({n_el / 1e6:.1f} M params)", flush=True)
            if n == 0:
                raise RuntimeError("freeze_vision: no parameter under a 'visual' submodule -- unexpected model layout")
        return module

    cls._build_module = _build_module
    cls._cotap_freeze_vision = True


_patch()

"""The ``actor_rollout_ref.model.external_lib`` entry of ``scripts/train.sh`` (verl does not accept a list there): every verl worker imports it to freeze the
vision tower (``cotap/train/freeze_vision.py``) and to register the pilot loss (``cotap/train/loss.py``)."""
from cotap.train import freeze_vision, loss  # noqa: F401

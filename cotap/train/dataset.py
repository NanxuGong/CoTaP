"""verl dataset class of ``scripts/train.sh`` (``data.custom_cls``): the plain ``RLHFDataset``.  Importing this module in the trainer process (verl builds the dataset
there) installs the trainer patches, in this order: the old-log-prob skip, the co-evolution hooks, the pilot-row wrappers."""
from verl.utils.dataset.rl_dataset import RLHFDataset


class RLDataset(RLHFDataset):
    pass


from cotap.train import loss, pilot_hook, trainer_hooks  # noqa: E402

loss.install()
trainer_hooks.install_from_env()
pilot_hook.install_trainer()

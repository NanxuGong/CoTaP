"""Reader of the rollout trajectory records the agent loop writes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from cotap.config import Config


def trajectory_dir(cfg: Config) -> Path:
    """Where the agent loops write their trajectory records (``scripts/train.sh`` sets OUT = <run>/train)."""
    return cfg.run_dir / "train" / "trajectories"


class TrajectoryReader:
    """The training trajectories of a step, read incrementally (byte offset per file: the files only grow)."""

    def __init__(self, d: Path):
        self.d, self.offsets, self.by_step = Path(d), {}, {}

    def take(self, step: int) -> List[Dict[str, Any]]:
        for f in sorted(self.d.glob("*.jsonl")):
            with open(f, "rb") as fh:
                fh.seek(self.offsets.get(f, 0))
                data = fh.read()
            end = data.rfind(b"\n") + 1                      # a line being written stays for the next call
            self.offsets[f] = self.offsets.get(f, 0) + end
            for line in data[:end].splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("training"):
                        self.by_step.setdefault(int(r.get("global_steps") or -1), []).append(r)
        return self.by_step.pop(step, [])

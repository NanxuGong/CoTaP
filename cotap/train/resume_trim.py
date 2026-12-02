"""Resume support for ``scripts/train.sh``: verl continues after the step of its latest complete checkpoint (``<out>/ckpt/latest_checkpointed_iteration.txt``;
none = from step 1).  The trajectory records of later steps belong to the interrupted attempt and the steps are redone, so those lines are moved to ``--dest``
(nothing is deleted) and the co-evolution loop never counts a redone step twice.  A half-written last line is moved as well.

    python -m cotap.train.resume_trim --out <run>/train --dest <run>/train/_resume_<timestamp>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable, Optional, Tuple


def latest_step(out: Path) -> int:
    """The step verl resumes after (written only after a complete save); 0 = no checkpoint."""
    f = Path(out) / "ckpt" / "latest_checkpointed_iteration.txt"
    if not f.is_file():
        return 0
    return int(f.read_text().strip() or 0)


def _split(src: Path, dst: Path, step_of: Callable[[dict], Optional[int]], keep_upto: int) -> Tuple[int, int]:
    """Lines with step <= keep_upto stay in src (rewritten atomically); the others are appended to dst.  -> (kept, moved)."""
    keep, move = [], []
    with open(src, "rb") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            try:
                s = step_of(json.loads(raw))
            except ValueError:
                s = None
            (keep if s is not None and s <= keep_upto and raw.endswith(b"\n") else move).append(raw if raw.endswith(b"\n") else raw + b"\n")
    if move:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "ab") as fh:
            fh.writelines(move)
        tmp = src.with_name(src.name + ".trim.tmp")
        with open(tmp, "wb") as fh:
            fh.writelines(keep)
        os.replace(tmp, src)
    return len(keep), len(move)


def trim(out: Path, dest: Path, step: Optional[int] = None) -> dict:
    out, dest = Path(out), Path(dest)
    k = latest_step(out) if step is None else int(step)
    rep = {"resume_after_step": k, "trajectories": [0, 0]}
    for f in sorted((out / "trajectories").glob("*.jsonl")):
        a, b = _split(f, dest / "trajectories" / f.name, lambda r: int(r.get("global_steps") or 0), k)
        rep["trajectories"][0] += a
        rep["trajectories"][1] += b
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    rep = trim(Path(a.out), Path(a.dest))
    print(f"resume after step {rep['resume_after_step']}: trajectories kept {rep['trajectories'][0]} / set aside {rep['trajectories'][1]} (-> {a.dest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

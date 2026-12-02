import json

from cotap.train import resume_trim as RT


def _w(p, rows, tail=b""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows) + tail)


def _r(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def test_lines_after_the_checkpoint_are_moved_aside(tmp_path):
    out, dest = tmp_path / "train", tmp_path / "train" / "_resume_x"
    (out / "ckpt").mkdir(parents=True)
    (out / "ckpt" / "latest_checkpointed_iteration.txt").write_text("2")
    _w(out / "trajectories" / "traj_1.jsonl", [{"global_steps": s, "i": i} for s in (1, 2, 3) for i in range(2)], tail=b'{"global_steps": 3, "i": ')
    _w(out / "trajectories" / "traj_2.jsonl", [{"global_steps": 1}, {"global_steps": 2}])
    rep = RT.trim(out, dest)
    assert rep["resume_after_step"] == 2
    assert [r["global_steps"] for r in _r(out / "trajectories" / "traj_1.jsonl")] == [1, 1, 2, 2]
    moved = (dest / "trajectories" / "traj_1.jsonl").read_text().splitlines()
    assert len(moved) == 3 and moved[-1] == '{"global_steps": 3, "i": '         # the half-written line is moved too, never kept
    assert [r["global_steps"] for r in _r(out / "trajectories" / "traj_2.jsonl")] == [1, 2]
    assert not (dest / "trajectories" / "traj_2.jsonl").exists()                # nothing to move: the file is left alone


def test_no_checkpoint_sets_every_step_aside(tmp_path):
    out, dest = tmp_path / "train", tmp_path / "d"
    _w(out / "trajectories" / "traj_1.jsonl", [{"global_steps": 1}])
    rep = RT.trim(out, dest)
    assert rep["resume_after_step"] == 0
    assert _r(out / "trajectories" / "traj_1.jsonl") == []
    assert len(_r(dest / "trajectories" / "traj_1.jsonl")) == 1


def test_a_second_trim_moves_nothing(tmp_path):
    out = tmp_path / "train"
    (out / "ckpt").mkdir(parents=True)
    (out / "ckpt" / "latest_checkpointed_iteration.txt").write_text("1\n")
    _w(out / "trajectories" / "traj_1.jsonl", [{"global_steps": 1}, {"global_steps": 2}])
    RT.trim(out, tmp_path / "d1")
    rep = RT.trim(out, tmp_path / "d2")
    assert rep["trajectories"] == [1, 0] and not (tmp_path / "d2").exists()

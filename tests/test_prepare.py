"""cotap.prepare: the gate-set disjointness check, the recipe guard of the frozen question files, and the shell variables."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from cotap import prepare
from cotap.config import Config


def cfg_of(tmp, **kw):
    base = dict(run_dir=tmp / "run", pool=tmp / "pool.parquet", h0=tmp / "h0", dev_questions=tmp / "dev_questions.jsonl", question_set=str(tmp / "qs"), valset=str(tmp / "gate.jsonl"), evidence=str(tmp / "ev.jsonl"),
                steps=2, batch=2)
    base.update(kw)
    return Config(**base)


def write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def question(qid, img):
    return {"qid": qid, "image_id": img, "path": f"/i/{img}.png", "family": "T1", "modality": "OCT"}


def test_the_gate_set_must_share_no_image_with_the_training_questions(tmp_path):
    write(tmp_path / "train.jsonl", [question("a", "i1"), question("b", "i2")])
    write(tmp_path / "gate_ok.jsonl", [question("g", "i9")])
    assert prepare.check_valset_disjoint(tmp_path / "gate_ok.jsonl", tmp_path / "train.jsonl") == {"val_images": 1, "train_images": 2}
    write(tmp_path / "gate_bad.jsonl", [question("g", "i2")])
    with pytest.raises(SystemExit, match="shares 1 image ids"):
        prepare.check_valset_disjoint(tmp_path / "gate_bad.jsonl", tmp_path / "train.jsonl")
    write(tmp_path / "gate_path.jsonl", [dict(question("g", "i9"), path="/i/i1.png")])
    with pytest.raises(SystemExit, match="image files"):
        prepare.check_valset_disjoint(tmp_path / "gate_path.jsonl", tmp_path / "train.jsonl")


def test_the_questions_are_frozen_once_and_a_changed_recipe_is_refused(tmp_path, monkeypatch):
    from cotap.data import splits

    monkeypatch.setattr(splits, "assert_records_E", lambda *a, **k: None)
    monkeypatch.setattr(splits, "assert_disjoint", lambda *a, **k: None)
    qs = tmp_path / "qs"
    qs.mkdir()
    train = [question(f"E_T1_{i:05d}", f"i{i}") for i in range(4)]
    write(qs / "train.jsonl", train)
    write(qs / "val.jsonl", [question("E_T1_09000", "v1")])
    cfg = cfg_of(tmp_path, steps=2, batch=4)                                     # two passes over four questions
    info = prepare.build_questions(cfg)
    assert info["n_train"] == 8 and info["passes"] == 2 and info["n_val"] == 1
    rows = [json.loads(l) for l in (cfg.data_dir / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and len({r["qid"] for r in rows}) == 8                  # the second pass gets fresh qids
    assert sorted(r["qid"] for r in rows[4:]) == [f"E_T1_{10000 + i:05d}" for i in range(4)]
    assert [json.loads(l)["library_label"] for l in (cfg.data_dir / "train_rows.jsonl").read_text().splitlines()] == ["H_t"] * 8
    assert prepare.build_questions(cfg) == info                                  # idempotent
    with pytest.raises(ValueError, match="another recipe"):
        prepare.build_questions(replace(cfg, seed=2))
    with pytest.raises(ValueError, match="whole number of passes"):
        prepare.build_questions(replace(cfg, run_dir=tmp_path / "run2", steps=1, batch=3))

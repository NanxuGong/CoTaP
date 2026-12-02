"""Unit tests of the development-set exclusion, the image clusters and the question-set helpers (synthetic rows only)."""
from __future__ import annotations

import collections
import json
import random

import pytest

from cotap.data import build_questions as BQ
from cotap.data import splits as SP


def rows():
    return [
        {"image_id": "a1", "split": "E", "split_group": "g1", "patient_id": "p1"},
        {"image_id": "a2", "split": "E", "split_group": "g1", "patient_id": None},       # sibling of a1 through the split group
        {"image_id": "a3", "split": "E", "split_group": "g9", "patient_id": "p1"},       # sibling of a1 through the patient
        {"image_id": "b1", "split": "E", "split_group": "g2", "patient_id": "p2"},
        {"image_id": "b2", "split": "E", "split_group": "g3", "patient_id": "p3"},
        {"image_id": "s1", "split": "S", "split_group": "g1", "patient_id": "p1"},       # not an E row: never a sibling
    ]


def test_siblings_share_a_group_or_a_patient():
    assert SP.sibling_ids(["a1"], rows()) == {"a2", "a3"}
    assert SP.sibling_ids(["b1"], rows()) == set()


def test_clusters_link_transitively():
    cl = SP.cluster_ids([r for r in rows() if r["split"] == "E"])
    assert cl["a1"] == cl["a2"] == cl["a3"] == "c:a1"
    assert len({cl["b1"], cl["b2"], cl["a1"]}) == 3


def test_exclusion_with_dev_questions(tmp_path, monkeypatch):
    dev = tmp_path / "dev.jsonl"
    dev.write_text(json.dumps({"qid": "D_1", "image_id": "a1"}) + "\n")
    monkeypatch.setattr(SP, "_pool_e_rows", lambda pool: rows())
    assert SP.image_ids(str(dev)) == {"a1"}
    assert SP.excluded_image_ids(str(dev)) == {"a1", "a2", "a3"}
    kept = SP.exclude_rows(rows(), path=str(dev))
    assert {r["image_id"] for r in kept} == {"b1", "b2", "s1"}
    SP.assert_disjoint([{"image_id": "b1"}], "t", path=str(dev), siblings=True)
    with pytest.raises(SP.DataPermissionError):
        SP.assert_disjoint([{"image_id": "a2"}], "t", path=str(dev), siblings=True)
    SP.assert_disjoint([{"image_id": "a2"}], "t", path=str(dev), siblings=False)      # without siblings only the dev images themselves are refused
    assert SP.image_ids(str(tmp_path / "missing.jsonl")) == set() and SP.excluded_image_ids(str(tmp_path / "missing.jsonl")) == set()


def test_assert_records_E():
    assert SP.assert_records_E([{"qid": "E_T1_50001"}, {"qid": "E_T4_funbench_50002", "split": "E"}], "t") == 2
    for bad in ({"qid": "S_T1_00001"}, {"qid": "V_T2_00001"}, {"qid": "E_T1_1", "split": "S"}):
        with pytest.raises(SP.DataPermissionError):
            SP.assert_records_E([bad], "t")


def test_class_order_round_robin_for_balanced_families():
    from cotap.data import question_gen as MQ

    rs = [{"image_id": f"i{k}", "buckets": ["B3"], "labels": json.dumps({"B3": {"vocab": "OCTDL", "answer": "Age-related macular degeneration",
                                                                               "amd_stage": st, "neg": []}}), "modality": "OCT", "source": "OCTDL"}
          for k, st in enumerate(["Early age-related macular degeneration"] * 6 + ["Late age-related macular degeneration"] * 2)]
    order = BQ.class_order(rs, "T5", random.Random(1))
    classes = [MQ.answer_class(r, "T5") for r in order]
    assert classes[:4] == [classes[0], classes[1]] * 2 and set(classes[:2]) == {"Early age-related macular degeneration", "Late age-related macular degeneration"}
    assert collections.Counter(classes) == collections.Counter(MQ.answer_class(r, "T5") for r in rs)
    plain = BQ.class_order(rs, "T2", random.Random(1))
    assert sorted(r["image_id"] for r in plain) == sorted(r["image_id"] for r in rs)


def test_option_counts_of_the_question_types():
    assert BQ.n_options({}, "T1", None) == 2 and BQ.n_options({}, "T5", None) == 4 and BQ.n_options({}, "T3", None) == 5
    assert BQ.n_options({}, "T4", "funbench") == 5 and BQ.n_options({}, "T4", "omni") == 4
    assert len(BQ.TYPES) == 10 and BQ.N_VAL == 60 and BQ.N_TRAIN == 240 and BQ.SEED == 1

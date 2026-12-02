"""Unit tests of the question generator and the reward (synthetic pool rows only)."""
from __future__ import annotations

import collections
import json
import random

import pytest
from cotap.data import question_gen as MQ  # noqa: E402
from cotap.env import reward as RW  # noqa: E402

RFMID = MQ.FB4B["RFMiD"]["vocab"]


def row(image_id, buckets, labels, modality="CFP", source="X"):
    return {"image_id": image_id, "path": f"/x/{image_id}.jpg", "source": source, "modality": modality, "buckets": buckets,
            "labels": json.dumps(labels)}


ROWS = {
    "A1_dr": row("r1", ["A1"], {"A1": {"vocab": "RFMiD", "pos": ["Diabetic retinopathy"], "neg": [c for c in RFMID if c != "Diabetic retinopathy"]}}),
    "A1_norm": row("r2", ["A1", "F"], {"A1": {"vocab": "RFMiD", "pos": ["No abnormality"], "neg": [c for c in RFMID if c != "No abnormality"]},
                                        "F": {"vocab": "AMD-ADAM", "amd": 0, "neg": ["Age-related macular degeneration", "Diabetic retinopathy"]}}),
    "A2_multi": row("o1", ["A2"], {"A2": {"vocab": "ODIR", "pos": ["Cataract", "Diabetic retinopathy"],
                                          "neg": [c for c in MQ.FB4B["OIA-ODIR"]["vocab"] if c not in ("Cataract", "Diabetic retinopathy")]}}),
    "A3_native": row("j1", ["A3"], {"A3": {"vocab": "JSIEC", "answer": "Diabetic retinopathy", "folder": "1.0.DR2", "label_origin": "native",
                                           "neg_mode": "single_label_dataset"}}),
    "A3_mapped": row("m1", ["A1", "A3"], {"A1": {"vocab": "RFMiD", "pos": ["Central serous retinopathy"], "neg": [c for c in RFMID if c != "Central serous retinopathy"]},
                                          "A3": {"vocab": "JSIEC", "answer": "Central serous chorioretinopathy", "label_origin": "mapped:RFMiD:CSR/CSC",
                                                 "neg_mode": "counterpart_negatives", "neg": ["No abnormality", "Diabetic retinopathy", "Macular hole",
                                                                                               "Retinitis pigmentosa", "Laser Spots"]}}),
    "B2": row("n1", ["B2"], {"B2": {"vocab": "NEH", "answer": "Drusen", "neg": ["Choroidal neovascularization", "No abnormality"]}}, "OCT"),
    "B3": row("d1", ["B3"], {"B3": {"vocab": "OCTDL", "answer": "Age-related macular degeneration",
                                    "neg": [c for c in MQ.FB4B["OCTDL"]["vocab"] if c != "Age-related macular degeneration"],
                                    "amd_stage": "Intermediate age-related macular degeneration"}}, "OCT"),
    "C": row("t1", ["C"], {"C": {"vocab": "TOP", "pos": ["Glaucoma"], "neg": [c for c in MQ.FB4B["TOP"]["vocab"] if c != "Glaucoma"]}}, "UWF"),
    "D": row("g1", ["D"], {"D": {"vocab": "DR5", "grade": 2}}),
    "F": row("f1", ["F"], {"F": {"vocab": "AMD-ADAM", "amd": 1, "neg": ["Glaucoma", "Cataract"]}}),
}


def gen(key, fam, seed=0, **kw):
    return MQ.generate(ROWS[key], fam, random.Random(seed), **kw)


@pytest.mark.parametrize("key,fam", [("A1_dr", "T1"), ("A1_dr", "T3"), ("A1_norm", "T1"), ("A2_multi", "T3"), ("A3_native", "T2"), ("A3_native", "T6"),
                                     ("A3_mapped", "T2"), ("A3_mapped", "T6"), ("B2", "T2"), ("B3", "T2"), ("B3", "T5"), ("C", "T3"), ("D", "T4"),
                                     ("F", "T6"), ("A1_norm", "T6")])
def test_structure(key, fam):
    for s in range(30):
        q = gen(key, fam, s)
        assert len(set(q["options"])) == len(q["options"]), q["options"]
        assert all(g in MQ.L[:len(q["options"])] for g in q["gt_letters"])
        gt_txt = q["gt_text"] if isinstance(q["gt_text"], list) else [q["gt_text"]]
        assert sorted(q["options"][MQ.L.index(g)] for g in q["gt_letters"]) == sorted(gt_txt)
        assert q["prompt"].count("\nThe options are: ") == 1 and q["prompt"].endswith(".")
        assert RW.reward(q, ",".join(q["gt_letters"])) == 1.0


def test_option_counts_match_funbench():
    assert len(gen("B2", "T2")["options"]) == 3            # NEH: 3
    assert len(gen("B3", "T2")["options"]) == 4            # OCTDL: 4
    assert len(gen("A3_native", "T2")["options"]) == 4     # JSIEC: 4
    for k in ("A1_dr", "A2_multi", "C"): assert len(gen(k, "T3")["options"]) == 5
    assert len(gen("D", "T4", style="funbench")["options"]) == 5
    assert len(gen("D", "T4", style="omni")["options"]) == 4
    assert len(gen("B3", "T5")["options"]) == 4


def test_distractors_true_negatives():
    for s in range(200):
        q = gen("A3_mapped", "T2", s)          # mapped image: only counterpart negatives allowed
        allowed = set(json.loads(ROWS["A3_mapped"]["labels"])["A3"]["neg"]) | {"Central serous chorioretinopathy"}
        assert set(q["options"]) <= allowed
        q = gen("A3_native", "T2", s)          # native DR image: no finding-level associates of DR
        assert not (set(q["options"]) & MQ.ASSOC["Diabetic retinopathy"])
        q = gen("A2_multi", "T3", s)
        assert {"Cataract", "Diabetic retinopathy"} <= set(q["options"]) and set(q["gt_text"]) == {"Cataract", "Diabetic retinopathy"}
        q = gen("F", "T6", s)                  # ADAM style: eye-disease distractors must be annotated negatives
        for o in q["options"]:
            if o in MQ.ADAM_EYE: assert MQ.ADAM_EYE[o] in {"Glaucoma", "Cataract"}


def test_confusable_half():
    n_conf = collections.Counter()
    for s in range(300):
        q = gen("C", "T3", s); n_conf[len(q["meta"]["distractors"]["confusable"]) > 0] += 1
    assert n_conf[True] > 50


def test_correct_position_balanced_frozen():
    cnt = collections.Counter()
    for i in range(400):
        q = MQ.generate(ROWS["A1_dr"], "T1", random.Random(i), correct_pos=i % 2); cnt[q["gt_letters"][0]] += 1
    assert cnt["A"] == cnt["B"] == 200
    cnt = collections.Counter()
    for i in range(500):
        q = MQ.generate(ROWS["D"], "T4", random.Random(i), style="funbench", correct_pos=i % 5); cnt[q["gt_letters"][0]] += 1
    assert set(cnt.values()) == {100}


def test_random_position_roughly_uniform():
    cnt = collections.Counter(gen("B3", "T2", s)["gt_letters"][0] for s in range(2000))
    assert min(cnt.values()) > 380


def test_parse_strict():
    P = RW.parse_letters
    assert P("B", 4) == ["B"] and P(" (b) ", 4) == ["B"] and P("C.", 4) == ["C"]
    assert P("A, C", 5, multi=True) == ["A", "C"] and P("A,C", 5, multi=True) == ["A", "C"]
    for bad in ["B. Drusen", "Answer: B", "The answer is B", "E", "", "A and C", "BC"]:
        assert P(bad, 4) is None, bad
    assert P("A, C", 4) is None            # two letters for a single-answer question


def test_rewards():
    q = gen("A2_multi", "T3")
    g = q["gt_letters"]; wrong = [x for x in "ABCDE" if x not in g]
    assert RW.reward(q, ",".join(g)) == 1.0
    assert 0 < RW.reward(q, g[0]) < 1
    assert RW.reward(q, ",".join("ABCDE")) < 0.6          # selecting everything is not rewarded highly
    assert RW.reward(q, wrong[0]) == 0.0
    q = gen("D", "T4", style="funbench")                  # grade 2
    by = {q["ordinal"][i]: MQ.L[i] for i in range(5)}
    assert RW.reward(q, by[2]) == 1 and RW.reward(q, by[1]) == 0.25 and RW.reward(q, by[3]) == 0.25 and RW.reward(q, by[0]) == 0
    for s in range(50):
        q = gen("D", "T4", s, style="omni")
        for i, o in enumerate(q["ordinal"]):
            r = RW.reward(q, MQ.L[i])
            assert r == (0 if o is None else (1 if o == 2 else 0.25 if abs(o - 2) == 1 else 0))
    q = gen("B3", "T5")
    assert RW.reward(q, q["gt_letters"][0]) == 1


def test_answer_class():
    assert MQ.answer_class(ROWS["A1_dr"], "T1") == "Yes" and MQ.answer_class(ROWS["A1_norm"], "T1") == "No"
    assert MQ.answer_class(ROWS["D"], "T4") == "g2"
    assert MQ.answer_class(ROWS["B3"], "T5") == "Intermediate age-related macular degeneration"
    assert MQ.answer_class(ROWS["A2_multi"], "T3") == "Cataract|Diabetic retinopathy"


def test_unknown_family_is_refused():
    with pytest.raises(ValueError):
        gen("A1_dr", "T9")

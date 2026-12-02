"""make_data helpers: the rows file (one library label), the mix of the rows."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("pandas")

from cotap.train import make_data as MD  # noqa: E402


def q(qid, fam="T1", mod="OCT", gt="A"):
    return {"qid": qid, "family": fam, "modality": mod, "gt_letters": [gt], "options": ["x", "y"], "image_id": f"i{qid}", "source": "S", "style": ""}


def rows_file(tmp_path, rows):
    p = tmp_path / "rows.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def test_the_rows_file_keeps_the_order_and_refuses_unknown_labels_and_qids_and_duplicates(tmp_path):
    qs = [q("a"), q("b")]
    raw, labels = MD.load_rows_spec(rows_file(tmp_path, [{"qid": "b", "library_label": "H_t"}, {"qid": "a", "library_label": "H_t"}]), qs)
    assert [r["qid"] for r in raw] == ["b", "a"] and labels == ["H_t", "H_t"]
    for bad, pat in (([{"qid": "zz", "library_label": "H_t"}], "not in --questions"), ([{"qid": "a", "library_label": "H_cand"}], "library label"),
                     ([{"qid": "a", "library_label": "H_t"}] * 2, "duplicate"), ([], "empty")):
        with pytest.raises(SystemExit, match=pat):
            MD.load_rows_spec(rows_file(tmp_path, bad), qs)


def test_the_mix_counts_families_modalities_and_classes():
    m = MD.mix_of([q("a"), q("b", gt="B"), q("c", fam="T2", mod="CFP")])
    assert m["n"] == 3 and m["family"] == {"T1": 2, "T2": 1} and m["modality"] == {"CFP": 1, "OCT": 2} and m["answer_position"] == {"A": 2, "B": 1}
    assert m["family_modality"]["T1|OCT"] == 2 and m["class"]["T1|x"] == 1 and m["class"]["T1|y"] == 1

"""The facts-only ledger (cotap/optim/ledger.py): overview, the seven queries, coverage, memory cards.  Synthetic run written by tests/optim_world.py."""
from __future__ import annotations

import json

import pytest

from cotap.optim import ledger as L
from tests.optim_world import GEN, make_world

CARDS = [{"step": 1, "side": "harness", "card": "T4 CFP", "text": "Step 1: 0.41 on 6q. dr421 and pdr share one error."}, {"step": 2, "side": "model", "card": "cfp_pdr_cascade", "text": "Step 2: called in 58% of T4 CFP answers."},
         {"step": 2, "side": "harness", "card": "T7 CFP", "text": "Step 2: 0.61 on 11q, glc and glwk agree."}]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return make_world(tmp_path_factory.mktemp("ledger_world"))


def make_ledger(world, cards_lines=()):
    cards = L.CardLines()
    cards.lines = list(cards_lines)
    run = world["run"]

    def log(s):
        p = run / "coevolution" / f"step_{s:04d}.json"
        return json.load(open(p)) if p.exists() else None

    return L.Ledger(lambda s: world["rows"][(s - 1) * world["batch"]: s * world["batch"]], log, world["evidence"], run / "train" / "trajectories", cards, rollouts=8)


@pytest.fixture()
def led(world):
    lv = make_ledger(world, [c for c in CARDS if c["step"] < 3])
    lv.load_history(3)
    return lv


def test_overview_head_and_counts(led, world):
    ov = led.overview(3)
    assert ov.startswith("STEP 3: 48 questions x 8 answers, accuracy ")
    head = led.head(3, world["logs"][3]["library_before"])
    assert head.startswith("STEP 3 (memory cards cover steps 1..2). ") and "\n\nLEDGER FOR STEP 3:\n" in head
    assert "Q1 " in ov and "Q48 " in ov and "\nQ49 " not in ov
    assert led.overview(3) == ov                                                           # deterministic


def test_counts_follow_the_data_not_the_literals_48_and_8(tmp_path):
    w = make_world(tmp_path, steps=2, batch=6)
    lv = make_ledger(w)
    lv.load_history(2)
    assert lv.ledger(1).startswith("STEP 1: 6 questions x 8 answers, accuracy ")


def test_the_seven_queries_return_facts_and_bad_arguments_are_value_errors(led):
    for name, args in (("rollout", {"q": 1, "j": 1}), ("compare", {"q": 1}), ("tool_output", {"q": 1, "tool": "pdr"}), ("tool_stats", {"tool": "pdr", "type": "T4 CFP"}),
                       ("type_errors", {"type": "T4 CFP"}), ("uncalled", {"type": "T4 CFP"}), ("card", {"name": "T4 CFP"})):
        try:
            out = led.query(3, name, args)
        except ValueError:
            continue                                                                       # a tool the type never showed: an error text, never another exception
        assert isinstance(out, str) and out
    for name, args in (("rollout", {"q": 99, "j": 1}), ("rollout", {"q": 1, "j": 9}), ("rollout", {"q": 1}), ("bogus", {}), ("card", {"name": "zzz"}), ("tool_stats", {"tool": "pdr", "type": "T9 CFP"})):
        with pytest.raises(ValueError):
            led.query(3, name, args)


def test_uncalled_shows_the_stored_output_of_the_evidence_map(led):
    out = led.query(3, "uncalled", {"type": "T4 CFP"})
    assert "called by" in out and ("stored output of" in out or "no stored output" in out)


def test_the_current_step_is_added_from_the_loops_records_and_earlier_steps_are_read_on_demand(world):
    lv = make_ledger(world)
    lv.add_step(3, world["records"][3])
    assert list(lv.steps) == [3] and lv.load_history(2) == [1, 2] and sorted(lv.steps) == [1, 2, 3]
    assert lv.load_history(3) == []
    lv2 = make_ledger(world)
    lv2.load_history(3)
    assert lv2.ledger(3) == lv.ledger(3)                                                   # the same facts from the loop's records and from the files


def test_validation_answers_are_never_a_steps_rollouts(world, tmp_path):
    lv = make_ledger(world)
    lv.load_history(1)
    n = sum(len(v) for v in lv.steps[1].E.values())
    extra = dict(world["records"][1][0], training=False)
    d = tmp_path / "traj"
    d.mkdir()
    (d / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in world["records"][1] + [extra]))
    lv2 = L.Ledger(lambda s: world["rows"][(s - 1) * 48: s * 48], lambda s: None, None, d, L.CardLines(), rollouts=8)
    lv2.load_history(1)
    assert sum(len(v) for v in lv2.steps[1].E.values()) == n


def test_card_lines_are_persisted_truncated_and_shown_on_the_cards(tmp_path, world):
    path = tmp_path / "card_lines.json"
    c = L.CardLines(path)
    c.add([{"step": 1, "side": "harness", "card": "T4 CFP", "text": "a 0.5"}, {"step": 2, "side": "model", "card": "T4 CFP", "text": "b 0.6"}])
    assert [x["step"] for x in L.CardLines(path).lines] == [1, 2]
    lv = make_ledger(world)
    lv.cards = L.CardLines(path)
    lv.load_history(3)
    assert "[step 1, harness] a 0.5" in lv.q_card(3, "T4 CFP") and "[step 2, model] b 0.6" in lv.q_card(3, "T4 CFP")
    assert "[step 2, model] b 0.6" not in lv.q_card(2, "T4 CFP")                           # only lines of EARLIER steps
    assert L.CardLines(path).truncate(2) == 1 and [x["step"] for x in L.CardLines(path).lines] == [1]


def test_a_generated_tool_has_a_card_from_the_step_that_created_it(world):
    lv = make_ledger(world)
    lv.load_history(2)
    assert GEN in lv.q_card(2, GEN)
    lv1 = make_ledger(world)
    lv1.load_history(1)
    lv1.steps = {1: lv1.steps[1]}
    with pytest.raises(ValueError, match="no such card"):
        lv1.q_card(1, GEN)


def test_a_question_without_trajectories_is_left_out_and_logged(world):
    lv = make_ledger(world)
    drop = world["qids"][3][4]
    lv.add_step(3, [r for r in world["records"][3] if r["qid"] != drop])
    lv.load_history(2)
    ov = lv.overview(3)
    assert "Coverage: 47 of 48 scheduled questions have recorded answers; no recorded answers for: Q5 (left out below" in ov and ov.startswith("STEP 3: 47 questions x 8 answers")
    assert "\nQ5 " not in ov and "\nQ4 " in ov and "\nQ6 " in ov
    cov = lv.coverage(3)
    assert cov["scheduled"] == 48 and cov["with_answers"] == 47 and cov["missing"] == [drop] and cov["partial"] == {}
    for name, args in (("rollout", {"q": 5, "j": 1}), ("compare", {"q": 5}), ("tool_output", {"q": 5, "tool": "pdr"})):
        with pytest.raises(ValueError, match="Q5 has no recorded answers"):
            lv.query(3, name, args)
    full = make_ledger(world)
    full.load_history(3)
    assert "Coverage:" not in full.overview(3) and full.coverage(3)["missing"] == []
    part = make_ledger(world)
    part.add_step(3, [r for r in world["records"][3] if not (r["qid"] == drop and r["strict_exact"] is False)])        # only the right answers of one question were recorded
    part.load_history(2)
    pc = part.coverage(3)
    assert pc["with_answers"] == 48 and list(pc["partial"]) == [drop]


def test_trajectory_files_are_read_in_sorted_order(world, tmp_path):
    d = tmp_path / "t"
    d.mkdir()
    recs = world["records"][1]
    (d / "b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[:len(recs) // 2]))
    (d / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[len(recs) // 2:]))
    lv = L.Ledger(lambda s: world["rows"][(s - 1) * 48: s * 48], lambda s: None, None, d, L.CardLines(), rollouts=8)
    lv.load_history(1)
    first_q = next(q for q in lv.steps[1].qids if lv.steps[1].E[q])
    assert lv.steps[1].E[first_q][0]["qid"] == first_q

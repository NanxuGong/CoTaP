"""Tests of cotap/optim/tool_optimizer.py: the program checks (decision words, statistics, pseudo-diagnosis wording on render output, label-access static check, data card without per-label
medians), prechecks, design flows with a scripted fake language model and a fake tool API, the step under the communication's decision, candidates, postponement, persistence."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from cotap.optim import tool_optimizer as HO  # noqa: E402

GRADES = ["No any diabetic retinopathy", "Mild nonproliferative diabetic retinopathy", "Moderate nonproliferative diabetic retinopathy",
          "Severe nonproliferative diabetic retinopathy", "Proliferative diabetic retinopathy"]


# --------------------------------------------------------------------------- fixtures: training questions, a fake hx, a scripted LLM
def make_questions():
    Q = {}
    for i in range(40):
        Q[f"q{i:03d}"] = {"qid": f"q{i:03d}", "family": "T4", "modality": "CFP", "question": "What is the DR grade?", "options": list(GRADES), "gt_letters": ["ABCDE"[i % 5]]}
    for i in range(30):
        Q[f"g{i:03d}"] = {"qid": f"g{i:03d}", "family": "T7", "modality": "CFP", "question": "Is glaucoma present?", "options": ["Yes", "No"], "gt_letters": ["A"] if i % 6 == 0 else ["B"]}
    for i in range(12):
        Q[f"o{i:03d}"] = {"qid": f"o{i:03d}", "family": "T5", "modality": "OCT", "question": "Which AMD category?", "options": ["Normal", "Early AMD", "Late AMD"], "gt_letters": ["ABC"[i % 3]]}
    return Q


def _idx(qid):
    return int(qid[1:])


def _fields(qid):
    i = _idx(qid)
    if qid.startswith("q"):
        return {"retsam:summary.hem_count": float(4 * (i % 5) + i % 3), "retsam:summary.vCDR": 0.3 + 0.01 * (i % 7), "tool:cfp_x:const": 1.0}
    if qid.startswith("g"):
        return {"retsam:summary.vCDR": 0.4 + 0.02 * (i % 6) + (0.2 if i % 6 == 0 else 0.0), "tool:cfp_glaucoma_workup:p": 0.1 * (i % 4)}
    return {"tool:oct_fmue_16class:eamd": 0.1 * (i % 3), "tool:oct_fmue_16class:const": 5.0}


FAKE_HX = SimpleNamespace(fields=_fields, field=lambda qid, path, default=None: _fields(qid).get(path, default),
                          mask_area=lambda qid, name: 0.001 * (_idx(qid) % 5) if name == "lesion_dr_hemorrhage" else 0.0,
                          MASK_NAMES=["lesion_dr_hemorrhage", "lesion_dr_exudate", "fundus_mask", "od_oc_mask"])


def fake_exec(code, filename="tool.py"):
    ns = {"hx": FAKE_HX}
    exec(compile(code, filename, "exec"), ns)
    ns.setdefault("render", lambda v: "; ".join(f"{k}={x}" for k, x in (v or {}).items()))
    return ns


GOOD = '''DESCRIPTION = "Counts retinal hemorrhages from the RetSAM analysis and reports the ICDR 4-2-1 category it meets; CFP only."
def compute(qid):
    h = hx.field(qid, "retsam:summary.hem_count", 0.0)
    v = hx.field(qid, "retsam:summary.vCDR", 0.3)
    return {"hem_x_cdr": h * v, "quadrants": float(min(4, int(h // 4)))}
def render(values):
    q = int(values["quadrants"])
    return "4-2-1 rule: " + ("severe NPDR" if q >= 4 else "below severe NPDR") + f" (hemorrhages in {q} quadrants)"
'''


def variant(old, new):
    assert old in GOOD
    return GOOD.replace(old, new)


def block(code):
    return f"```python\n{code}```"


GOOD_OLD = GOOD + "# the previous version\n"          # a current version that differs from the design reply (an unchanged rewrite fails the check)


class Script:
    """a fake llm_call: replies are looked up by a substring of the tag and popped from lists; every call is recorded."""

    def __init__(self, replies=None, delay=0.0):
        self.replies, self.calls, self.delay = replies or {}, [], delay
        self.lock = threading.Lock()

    def __call__(self, system, user, tag):
        with self.lock:
            self.calls.append({"tag": tag, "user": user, "system": system})
        if self.delay:
            time.sleep(self.delay)
        for key, r in self.replies.items():
            if key in tag:
                with self.lock:
                    v = r.pop(0) if isinstance(r, list) else r
                return json.dumps(v) if isinstance(v, dict) else v
        return None

    def tags(self):
        return [c["tag"] for c in self.calls]


def fake_tool_record(q, tool, lib):
    """library.tool_record's shape: {"record": the tool's raw record, "rendered": its current text}; cfp tools have a record on CFP questions only"""
    if q["modality"] != "CFP" or not tool.startswith("cfp_"):
        return None
    i = int(q["qid"][1:])
    p = {"vcdr": round(0.3 + 0.01 * i, 2), "p": 0.039, "morphology_override": i % 2 == 0, "n_lesions": i % 5}
    return {"record": {"status": "ok", "predictions": p}, "rendered": f"referable_glaucoma={'yes' if p['morphology_override'] else 'no'} p={p['p']}; vCDR={p['vcdr']}"}


GOOD_RENDER = '''import math
def render(record):
    p = record.get("predictions", {})
    flag = "morphology override (vertical cup-to-disc ratio above the cutoff)" if p.get("morphology_override") else "no morphology override"
    return "glaucoma workup: vertical cup-to-disc ratio %.2f; %s; model probability %.3f" % (p.get("vcdr", 0.0), flag, p.get("p", 0.0))
'''
A_RENDER = {"op": "modify", "item": "H1", "tool": "cfp_glaucoma_workup", "change": "render", "target": "T7 CFP", "types": ["T7 CFP"], "problem": "p", "idea": "show the override"}


def make_opt(tmp_path, script=None, **kw):
    kw.setdefault("atomic_tools", ["cfp_glaucoma_workup", "cfp_pdr_cascade", "cfp_dr_421_assessment", "oct_fmue_16class", "oct_fluid_segmentation"])
    return HO.ToolOptimizer(tmp_path / "ho", make_questions(), llm_call=script or Script(), hx=FAKE_HX, api_doc="def field(qid, path, default=None): one numeric field",
                               exec_source=fake_exec, register=lambda qs: None, runner=lambda fn: fn(), warm=lambda code: None, atomic_descriptions={"cfp_pdr_cascade": "PDR cascade tool"},
                               tool_record=fake_tool_record, **kw)


STATE = {"generated": {}, "descriptions": {}, "scope_removed": {}, "deleted": []}


# --------------------------------------------------------------------------- text rules
@pytest.mark.parametrize("text,bad", [("Measures the vertical cup-to-disc ratio and outputs it with the rim width.", None),
                                      ("The reader should check this tool first.", "should"), ("Do not use on OCT.", "do not"), ("Select the option with the highest score.", "select"),
                                      ("Mapped to the 4-2-1 rule.", "mapped to"), ("Correct in 6 of 21 cases.", "statistics"), ("It matched 6 of 21 cases.", "6 of 21"), ("Reaches 87% agreement.", "87%"), ("precision is low", "precision")])
def test_description_rules(text, bad):
    why = HO.check_description(text, 600)
    if bad is None:
        assert why is None
    else:
        assert why and bad.lower() in why.lower()
    assert HO.check_description("", 600) and HO.check_description("x" * 401, 400) and HO.check_description("x" * 400, 400) is None
    assert HO.check_description("x" * 601, 600) and HO.check_description("x" * 600, 600) is None


@pytest.mark.parametrize("phrase", ["the answer is", "Answer:", "diagnosis:", "the correct option", "The Correct Choice", "the final answer", "correct answer", "the diagnosis is"])
def test_direct_conclusions_are_found_case_insensitively(phrase):
    assert HO.conclusion_wording(f"Reading: {phrase.upper()} moderate NPDR") is not None
    assert HO.conclusion_wording(f"so {phrase} severe") is not None


@pytest.mark.parametrize("text", ["Likely moderate NPDR, confidence 0.8", "p(PDR)=0.62 (62%)", "hint of tortuosity; best fit line slope 0.3", "suggests thinning; consistent with the rim notch",
                                  "4-2-1 rule: severe NPDR (hemorrhages in 4 quadrants)", "vCDR 0.62; rim thinning at the inferior pole", "probability 0.04, confidence interval 0.01-0.09",
                                  "the answers of the quadrants differ", "diagnostic criteria met: 2 of 3"])
def test_probabilities_numbers_and_hedges_are_allowed_in_the_render_output(text):
    assert HO.conclusion_words(text) == [] and HO.conclusion_wording(text) is None


@pytest.mark.parametrize("code", ["x = hx.dev_labeled('T4:CFP')", "q = hx.task_questions('T4')", "d = _Q['a']", "d = hx._Q", "d = hx._VAL", "def compute(qid):\n    return hx._q(qid)['gt_letters']",
                                  "import json\nP = '/data/runs/r1/data/train.jsonl'\nd = json.load(open(P))", "d = open('/x/valset/valset.jsonl').read()",
                                  "import json\njson.load(open('/data/questions.json'))", "g = Q['gt_letters']", "f = getattr(hx, 'dev_labeled')"])
def test_label_access_is_rejected(code):
    why = HO.label_access(code)
    if "getattr" in code:
        assert why  # the string 'dev_labeled' is a label source too
    assert why and "label" in why.lower() or why and "private" in why or why and "parse" in why


@pytest.mark.parametrize("code", [GOOD, "DESCRIPTION = 'counts questions of the hemorrhage lesion'\ndef compute(qid):\n    return {'a': hx.field(qid, 'x', 0.0)}\n",
                                  '"""Reads questions about hemorrhages."""\nimport numpy as np\ndef compute(qid):\n    m = hx.mask(qid, "lesion_dr_hemorrhage")\n    return {"a": float(np.mean(m))}\n'])
def test_ordinary_tool_code_passes_the_static_check(code):
    assert HO.label_access(code) is None


def test_label_access_reports_a_syntax_error():
    assert "does not parse" in HO.label_access("def compute(:\n")


# --------------------------------------------------------------------------- the data card
def test_datacard_has_paths_and_overall_ranges_but_no_per_label_values(tmp_path):
    ho = make_opt(tmp_path)
    card = ho.datacard("T4:CFP")
    lines = card.splitlines()
    assert lines[0].startswith("DATA CARD (T4 CFP, 40 training questions)") and "medians" not in card.lower().replace("[min, median, max]", "") and "sep " not in card
    f = [l for l in lines if l.startswith("  retsam:") or l.startswith("  tool:")]
    assert f and f[0].startswith("  retsam:summary.hem_count   range [0.0, ") and all("range [" in l and "{" not in l for l in f)
    assert [l.split()[0] for l in f] == sorted(l.split()[0] for l in f) and [l.split()[0] for l in f] == ["retsam:summary.hem_count", "retsam:summary.vCDR"]          # ordered by name (no label ranking)
    assert any(l.startswith("  lesion_dr_hemorrhage   range [0.0, ") for l in lines) and not any("fundus_mask" in l or "od_oc_mask" in l for l in lines)
    assert all(g not in card for g in GRADES) and "NPDR" not in card and "no DR" not in card                                  # no option wording, no label at all
    assert (tmp_path / "ho" / "datacard" / "T4_CFP.txt").read_text() == card and ho.datacard("T4 CFP") == card                   # cached
    oct_card = ho.datacard("T5:OCT")
    assert "no RetSAM masks or measurements for OCT images" in oct_card and "What OCT offers: the OCT B-scan (hx.image" in oct_card and "NOT available" in oct_card and "constant" not in card.lower()
    assert "What CFP offers: the colour fundus image" in card and "hx.clip_scores" in card and "hx.mask_area" in card


def test_datacard_shows_no_label_and_does_not_depend_on_labels(tmp_path):
    card = make_opt(tmp_path).datacard("T7 CFP")
    assert card.split("\n")[0] == "DATA CARD (T7 CFP, 30 training questions)."                       # no label names, no counts
    assert "retsam:summary.vCDR" in card and "yes" not in card.lower() and "{" not in card


# --------------------------------------------------------------------------- check()
def test_good_tool_passes_and_reports_medians_by_label(tmp_path):
    ck = make_opt(tmp_path).check(GOOD, "T4:CFP")
    assert ck["verdict"] == "PASS" and ck["questions"] == 40 and ck["errors"] == 0 and ck["render"]["max_chars"] <= 300
    v = ck["values"]["hem_x_cdr"]
    assert v["CONSTANT"] is False and v["copy_of_existing_field"] is None
    med = v["median_by_correct_label"]
    assert set(med) == {"no DR", "mild NPDR", "moderate NPDR", "severe NPDR", "PDR"} and med["PDR"] > med["no DR"]
    assert ck["example_text"].startswith("4-2-1 rule:")


@pytest.mark.parametrize("name,code,expect", [
    ("conclusion", variant('"4-2-1 rule: " + ("severe NPDR" if q >= 4 else "below severe NPDR") + f" (hemorrhages in {q} quadrants)"', 'f"The answer is moderate NPDR ({q})"'), "states a conclusion ['the answer is']"),
    ("diagnosis", variant('f" (hemorrhages in {q} quadrants)"', 'f"; Diagnosis: PDR"'), "states a conclusion ['diagnosis:']"),
    ("letter", variant('f" (hemorrhages in {q} quadrants)"', '" (answer B fits)"'), "option letter"),
    ("long", variant('f" (hemorrhages in {q} quadrants)"', '" (" + "x" * 320 + ")"'), "characters; at most 300"),
    ("constant", variant('return {"hem_x_cdr": h * v, "quadrants": float(min(4, int(h // 4)))}', 'return {"a": 1.0, "b": 2.0, "quadrants": 4.0}'), "every value is constant"),
    ("errors", variant('h = hx.field(qid, "retsam:summary.hem_count", 0.0)', 'h = hx.field(qid, "retsam:summary.hem_count", 0.0)\n    if int(qid[1:]) % 2: raise ValueError("boom")'), "errors on >20%"),
    ("label", variant('v = hx.field(qid, "retsam:summary.vCDR", 0.3)', 'v = hx.task_questions("T4:CFP")'), "label access"),
    ("desc_decision", variant("reports the ICDR 4-2-1 category it meets", "you should report the ICDR 4-2-1 category"), "decision wording 'should'"),
    ("desc_stats", variant("CFP only.", "correct in 6 of 21 cases."), "training-set statistic"),
    ("desc_long", variant("CFP only.", "x" * 600), "longer than 600"),
    ("no_compute", "DESCRIPTION = 'x'\ndef render(v):\n    return 'a'\n", "compute(qid)"),
    ("syntax", "def compute(:\n", "does not parse"),
    ("load_error", "import no_such_module_xyz\nDESCRIPTION = 'x'\ndef compute(qid):\n    return {}\n", "not allowed"),
])
def test_check_failures(tmp_path, name, code, expect):
    ck = make_opt(tmp_path).check(code, "T4:CFP")
    assert ck["verdict"].startswith("FAIL: ") and expect in ck["verdict"], ck["verdict"]


def test_check_failure_lists_every_reason_and_the_examples(tmp_path):
    bad = variant('"4-2-1 rule: " + ("severe NPDR" if q >= 4 else "below severe NPDR") + f" (hemorrhages in {q} quadrants)"', 'f"The answer is PDR, option B ({q}%)"')
    ck = make_opt(tmp_path).check(bad, "T4:CFP")
    assert "states a conclusion ['the answer is']" in ck["verdict"] and "option letter" in ck["verdict"]
    assert ck["conclusion_wording"]["count"] == 40 and len(ck["conclusion_wording"]["examples"]) == 3 and "The answer is" in ck["conclusion_wording"]["examples"][0]["text"]


def test_probabilities_percentages_hedges_and_copied_fields_now_pass(tmp_path):
    """numbers, probabilities, percentages, 'likely', 'confidence' are allowed in the output; 'every value is a copy of an existing field' no longer fails
    (the information stays in the report); a 600-character DESCRIPTION is fine."""
    ho = make_opt(tmp_path)
    ok = variant('"4-2-1 rule: " + ("severe NPDR" if q >= 4 else "below severe NPDR") + f" (hemorrhages in {q} quadrants)"',
                 'f"Likely moderate NPDR (p=0.{q}, 95% of lesions, confidence {q}0%)"')
    ck = ho.check(ok, "T4:CFP")
    assert ck["verdict"] == "PASS", ck["verdict"]
    copy = variant('return {"hem_x_cdr": h * v, "quadrants": float(min(4, int(h // 4)))}', 'return {"hem_x_cdr": h * 2.0, "quadrants": h + 1.0}')
    ck = ho.check(copy, "T4:CFP")
    assert ck["verdict"] == "PASS" and ck["values"]["hem_x_cdr"]["copy_of_existing_field"] == "retsam:summary.hem_count" and ck["renamed_values"] == 2         # information only
    assert ho.check(variant("CFP only.", "x" * (600 - len(GOOD.split('"')[1]) + len("CFP only."))), "T4:CFP")["verdict"] == "PASS"
    assert "longer than 600" in ho.check(variant("CFP only.", "x" * 600), "T4:CFP")["verdict"]


def test_top_level_code_is_not_an_objection_but_a_module_that_never_loads_fails_by_timeout(tmp_path, monkeypatch):
    from cotap.tools import runtime as TR

    ho = make_opt(tmp_path)
    top = ("DESCRIPTION = 'x'\nTABLE = {k: float(k) for k in range(3)}\nprint('loaded')\nfor i in range(3):\n    pass\nclass A:\n    pass\n"
           "def deco(f):\n    return f\n@deco\ndef compute(qid, k=int('2')):\n    return {'a': float(int(qid[1:]) % 4), 'b': TABLE[k]}\n")
    assert ho.check(top, "T4:CFP")["verdict"].startswith("PASS")
    monkeypatch.setattr(TR, "LOAD_LIMIT_S", 0.3)
    t0 = time.time()
    ck = ho.check("DESCRIPTION = 'x'\nwhile True:\n    pass\ndef compute(qid):\n    return {}\n", "T4:CFP")
    assert ck["verdict"].startswith("FAIL: tool.py fails when loaded: ToolTimeout") and time.time() - t0 < 5


NA_TOOL = '''DESCRIPTION = "Reads the drusen contour from masks."
def compute(qid):
    m = hx.mask(qid, "oct_drusen_contour")
    return {"a": float(int(qid[1:]) % 5), "has": 0.0 if m is None else 1.0}
def render(values):
    return "drusen contour: " + ("n/a" if not values["has"] else "%d px" % values["a"]) + "; a=%d" % values["a"]
'''


@pytest.mark.parametrize("text,marked", [("vCDR n/a; rim 0.2", True), ("VCDR N/A", True), ("area not available", True), ("cup=None", False), ("area: nan", True), ("x=none", False), ("hemorrhage=none", False),
                                         ("vCDR: ; rim 0.2", True), ("peak: ()", True), ("counts: []", True), ("", True), ("   ", True), ("Counts: None", False), ("rim=null", True), ("rim=NaN", True),
                                         ("hemorrhages: none; exudates: none", False), ("None of the 4 arms met", False), ("vCDR 0.61; rim 0.2", False), ("na", False), ("min/avg 3/4", False),
                                         ("4-2-1 rule: severe NPDR (hemorrhages in 4 quadrants)", False)])
def test_unavailable_markers(text, marked):
    assert bool(HO.unavailable_markers(text)) is marked


def test_most_outputs_saying_n_a_fail_the_design_check(tmp_path, monkeypatch):
    """run s1: gen_T4_CFP_s13 printed n/a in 219 of 224 outputs (guessed field names) and an OCT drusen contour read masks that do not exist; both fail now, with a reason the retry
    can use."""
    monkeypatch.setattr(FAKE_HX, "mask", lambda qid, name: None, raising=False)                 # OCT: no masks
    ho = make_opt(tmp_path)
    ck = ho.check(NA_TOOL, "T5:OCT")
    assert ck["verdict"].startswith("FAIL: ") and "outputs contain a missing value" in ck["verdict"] and ck["unavailable"]["outputs"] == len(ho.type_questions("T5 OCT"))
    assert ck["unavailable"]["count"] == ck["unavailable"]["outputs"] and "n/a" in ck["unavailable"]["markers"] and ck["unavailable"]["examples"][0]["text"].startswith("drusen contour: n/a")
    assert "guessed field names" in ck["verdict"] and "no RetSAM masks" in ck["verdict"] and "hx.fields(qid)" in ck["verdict"]
    guessed = variant('v = hx.field(qid, "retsam:summary.vCDR", 0.3)', 'v = hx.field(qid, "retsam:summary.no_such_cdr", 0.3)').replace(
        'return "4-2-1 rule: " + ("severe NPDR" if q >= 4 else "below severe NPDR") + f" (hemorrhages in {q} quadrants)"', 'return f"4-2-1 rule: hemorrhages in {q} quadrants; cup/disc n/a"')
    ck = ho.check(guessed, "T4:CFP")
    assert ck["verdict"].startswith("FAIL: ") and "outputs contain a missing value" in ck["verdict"]
    # the threshold: MORE than half fails, half does not
    def half(k):
        return variant('return "4-2-1 rule: " + ("severe NPDR" if q >= 4 else "below severe NPDR") + f" (hemorrhages in {q} quadrants)"',
                       'return "4-2-1 rule: hemorrhages in %d quadrants%s" % (q, "; cup/disc n/a" if values["has"] >= KK else "")'.replace("KK", str(k))).replace(
            'return {"hem_x_cdr": h * v, "quadrants": float(min(4, int(h // 4)))}', 'return {"hem_x_cdr": h * v, "quadrants": float(min(4, int(h // 4))), "has": float(int(qid[1:]) % 4)}')
    ck = ho.check(half(2), "T4:CFP")                      # has in {2, 3} on half of the 40 questions: exactly 20 of 40 -> passes
    assert ck["unavailable"]["count"] == 20 and ck["verdict"] == "PASS", ck["verdict"]
    ck = ho.check(half(1), "T4:CFP")                      # 30 of 40
    assert ck["unavailable"]["count"] == 30 and "30 of 40 outputs contain a missing value" in ck["verdict"]
    assert ho.check(GOOD, "T4:CFP")["unavailable"]["count"] == 0


def test_design_check_and_apply_time_validation_agree(tmp_path, monkeypatch):
    """``apply_check`` is the library's own validator (the retry fixes what apply time would refuse); with the top-level rule relaxed on both sides they still agree."""
    from cotap.library import versions as library
    from cotap.tools import runtime as TR

    ho = make_opt(tmp_path)
    head = "DESCRIPTION = 'x'\n"
    codes = {
        "top-level call": head + "X = float('1')\ndef compute(qid):\n    return {'a': float(int(qid[1:]) % 3), 'b': X}\n",
        "non-literal default": head + "def compute(qid, k=int('3')):\n    return {'a': float(int(qid[1:]) % 3) + k}\n",
        "decorator": head + "def d(f):\n    return f\n@d\ndef compute(qid):\n    return {'a': float(int(qid[1:]) % 3)}\n",
        "import os": head + "import os\ndef compute(qid):\n    return {}\n",
        "np.load": head + "import numpy as np\ndef compute(qid):\n    return {'n': np.load('x.npy')}\n",
        "open at top level": head + "X = open('f')\ndef compute(qid):\n    return {}\n",
        "raises at load": head + "raise RuntimeError('no')\ndef compute(qid):\n    return {}\n",
        "no compute": head + "X = 1\n",
        "syntax": "def compute(:\n",
        "long description": "DESCRIPTION = '" + "x" * 601 + "'\ndef compute(qid):\n    return {}\n",
        "global": head + "def compute(qid):\n    global G\n    return {}\n",
    }
    monkeypatch.setattr(TR, "LOAD_LIMIT_S", 0.3)
    codes["never loads"] = head + "while True:\n    pass\ndef compute(qid):\n    return {}\n"
    for why, code in codes.items():
        lib = library.validate_tool_source(code)
        assert HO.apply_check(code, "tool") == lib, why
        ck = ho.check(code, "T4:CFP")
        if lib is None:
            assert ck["verdict"].startswith("PASS"), (why, ck["verdict"])
        else:
            assert ck["verdict"].startswith("FAIL: ") and (lib in ck["verdict"] or why in ("long description", "syntax")), (why, ck["verdict"])
    assert HO.apply_check(codes["top-level call"], "tool") is None and HO.apply_check(codes["import os"], "tool")
    # the render side too
    for code, ok in (("TABLE = dict()\ndef render(record):\n    return 'x'\n", True), ("for i in range(3):\n    pass\ndef render(record):\n    return 'x'\n", True),
                     ("import os\ndef render(record):\n    return 'x'\n", False), ("def render(record):\n    return open('f')\n", False)):
        assert (HO.apply_check(code, "render") is None) is ok and (HO.render_static_check(code) is None) is ok, code


def test_check_runs_on_the_training_questions_of_its_type_only(tmp_path):
    seen = []
    ns_code = 'DESCRIPTION = "Reads the disc."\ndef compute(qid):\n    SEEN.append(qid)\n    return {"a": float(len(qid)), "b": float(int(qid[1:]) % 3)}\n'
    import builtins

    builtins.SEEN = seen
    try:
        ck = make_opt(tmp_path).check(ns_code, "T7:CFP")
    finally:
        del builtins.SEEN
    assert ck["questions"] == 30 and set(seen) == {f"g{i:03d}" for i in range(30)}


# --------------------------------------------------------------------------- design: one round, a second only when the check fails
def test_design_passes_in_one_round(tmp_path):
    s = Script({"design": [block(GOOD)]})
    code, ck, hist = make_opt(tmp_path, s).design("T4 CFP", "missing 4-2-1", "grade by 4-2-1", "LEDGER", tag="s10_a0")
    assert code == GOOD and ck["verdict"] == "PASS" and [h["round"] for h in hist] == [1] and s.tags() == ["s10_a0_design1"]
    u = s.calls[0]["user"]
    assert "DATA CARD (T4 CFP" in u and "CLINICAL REFERENCE: (use these definitions" in u and "4-2-1 rule" in u and "LEDGER" in u and "def field(qid" in u and "median_by_correct_label" not in u
    assert "Thresholds come ONLY from the clinical reference" in u and "<standard name>: <category> (<conditions met>)" in u
    assert "dev_labeled" not in u and "task_questions" not in u
    assert (tmp_path / "ho" / "tools" / "s10_a0_r1.py").read_text() == GOOD


def test_design_second_round_after_a_failed_check_with_feedback(tmp_path):
    bad = variant('f" (hemorrhages in {q} quadrants)"', '" (the answer is B)"')
    s = Script({"design": [block(bad), block(GOOD)]})
    code, ck, hist = make_opt(tmp_path, s).design("T4 CFP", "p", "i", "LEDGER", tag="s10_a0")
    assert code == GOOD and [h["check"][:4] for h in hist] == ["FAIL", "PASS"] and s.tags() == ["s10_a0_design1", "s10_a0_design2"]
    u2 = s.calls[1]["user"]
    assert "PROGRAM CHECK FAILED" in u2 and "states a conclusion" in u2 and "median_by_correct_label" in u2 and "[ASSISTANT]\n```python" in u2         # medians appear in round 2 only
    assert "median_by_correct_label" not in s.calls[0]["user"]


def test_design_gives_up_after_two_rounds_and_when_the_llm_is_down(tmp_path):
    bad = variant('f" (hemorrhages in {q} quadrants)"', '" (the answer is B)"')
    s = Script({"design": [block(bad), block(bad), block(bad)]})
    code, ck, hist = make_opt(tmp_path, s).design("T4 CFP", "p", "i", "L", tag="t")
    assert code is None and len(hist) == 2 and ck["verdict"].startswith("FAIL") and len(s.calls) == 2
    s2 = Script({})
    code, ck, hist = make_opt(tmp_path, s2).design("T4 CFP", "p", "i", "L", tag="t")
    assert code is None and ck["verdict"] == "FAIL: no reply from the optimizer" and len(s2.calls) == 1
    s3 = Script({"design": ["I cannot write code.", block(GOOD)]})
    code, ck, hist = make_opt(tmp_path, s3).design("T4 CFP", "p", "i", "L", tag="t")
    assert code == GOOD and "no python code block" in hist[0]["check"]


def test_modify_code_shows_the_current_version(tmp_path):
    s = Script({"design": [block(GOOD)]})
    make_opt(tmp_path, s).design("T4 CFP", "p", "i", "L", start_code=GOOD_OLD, tag="t")
    assert "CURRENT VERSION (revise it):\n```python\nDESCRIPTION" in s.calls[0]["user"]


def test_modify_code_that_returns_the_current_version_fails_the_check(tmp_path):
    s = Script({"design": [block(GOOD), block(GOOD)]})
    code, ck, hist = make_opt(tmp_path, s).design("T4 CFP", "p", "i", "L", start_code=GOOD, tag="t")
    assert code is None and "identical to the current version" in ck["verdict"] and len(hist) == 2


# --------------------------------------------------------------------------- precheck / bookkeeping
def pre(ho, a, state=None, **kw):
    return ho.precheck(a, state or STATE, **kw)


def test_precheck_rules(tmp_path):
    ho = make_opt(tmp_path)
    gen_state = {**STATE, "generated": {"gen_T4_CFP_s10": {"task": "T4 CFP", "description": "d", "code": GOOD, "created_step": 10}}, "deleted": ["oct_fluid_segmentation"],
                 "scope_removed": {"cfp_glaucoma_workup": ["T7 CFP"]}}
    ok = lambda a, **kw: pre(ho, a, gen_state, **kw)          # noqa: E731
    assert ok({"op": "bogus"}) == (False, "unknown action bogus/None")
    assert ok({"op": "modify", "change": "stuff", "tool": "cfp_pdr_cascade", "target": "T4 CFP"})[0] is False
    assert "deleted earlier" in ok({"op": "modify", "change": "description", "tool": "oct_fluid_segmentation", "target": "T5 OCT", "text": "x"})[1]
    assert "unknown tool" in ok({"op": "delete", "tool": "cfp_made_up", "target": "T4 CFP"})[1]
    assert "generated tools only" in ok({"op": "modify", "change": "code", "tool": "cfp_pdr_cascade", "target": "T4 CFP"})[1]
    assert ok({"op": "modify", "change": "code", "tool": "gen_T4_CFP_s10", "target": "T4 CFP"}) == (True, "")
    assert "already not shown" in ok({"op": "modify", "change": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 CFP"], "target": "T7 CFP"})[1]
    assert "never shown on" in ok({"op": "modify", "change": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T5 OCT"], "target": "T7 CFP"})[1]
    assert ok({"op": "modify", "change": "scope", "tool": "cfp_pdr_cascade", "remove": ["T7 CFP"], "target": "T7 CFP"}) == (True, "")
    assert "decision wording" in ok({"op": "modify", "change": "description", "tool": "cfp_pdr_cascade", "target": "T4 CFP", "text": "Never use it."})[1]
    assert "training-set statistics" in ok({"op": "modify", "change": "description", "tool": "cfp_pdr_cascade", "target": "T4 CFP", "text": "Right in 40%."})[1]
    assert "1..600" in ok({"op": "modify", "change": "description", "tool": "cfp_pdr_cascade", "target": "T4 CFP", "text": "x" * 601})[1]
    assert "1..600" in ok({"op": "modify", "change": "description", "tool": "gen_T4_CFP_s10", "target": "T4 CFP", "text": "x" * 601})[1]          # a generated tool's own limit is 600 now too
    assert ok({"op": "modify", "change": "description", "tool": "gen_T4_CFP_s10", "target": "T4 CFP", "text": "x" * 450})[0] is True
    assert ok({"op": "modify", "change": "description", "tool": "cfp_pdr_cascade", "target": "T4 CFP", "text": "Reports the PDR cascade category."}) == (True, "")
    assert "family T1..T7" in ok({"op": "generate", "family": "T9", "modality": "CFP"})[1] and ok({"op": "generate", "family": "T4", "modality": "CFP"}) == (True, "")
    assert "names its target type" in ok({"op": "delete", "tool": "cfp_pdr_cascade"})[1] and "serves ONE question type" in ok({"op": "modify", "change": "code", "tool": "gen_T4_CFP_s10"})[1]
    # the render op, items, duplicates, contradictions
    rend = {"op": "modify", "change": "render", "tool": "cfp_glaucoma_workup", "target": "T7 CFP", "types": ["T7 CFP"]}
    assert ok(rend) == (True, "")
    assert "atomic tools only" in ok({**rend, "tool": "gen_T4_CFP_s10"})[1] and "needs 'types'" in ok({**rend, "types": []})[1] and "needs 'types'" in ok({**rend, "types": ["T9 CFP"]})[1]
    assert "never shown on" in ok({**rend, "types": ["T7 CFP", "T5 OCT"]})[1] and "must be one of its types" in ok({**rend, "target": "T4 CFP"})[1]
    assert "names its target type" in ok({k: v for k, v in rend.items() if k != "target"})[1] and "unknown tool" in ok({**rend, "tool": "cfp_nope"})[1]
    a1 = {"op": "delete", "tool": "cfp_pdr_cascade", "target": "T4 CFP"}
    assert "already proposed" in ok(a1, batch=[a1])[1]
    assert "contradictory" in ok({"op": "modify", "change": "description", "tool": "cfp_pdr_cascade", "target": "T4 CFP", "text": "Reports PDR."}, batch=[a1])[1]


def test_there_is_no_toplevel_check_any_more():
    assert not hasattr(HO, "toplevel_check") and not hasattr(HO, "pseudo_words") and not hasattr(HO, "PSEUDO_WORDS")


def test_loading_a_tool_runs_inside_the_runner_time_limit(tmp_path):
    ho = make_opt(tmp_path)
    calls = []
    ho.runner = lambda fn: calls.append(1) or fn()
    ho.check(GOOD, "T4:CFP")
    assert len(calls) == 1 + 40                                                                    # one load + 40 questions
    ho.check_render(GOOD_RENDER, "cfp_glaucoma_workup", ["T7 CFP"], STATE)
    assert len(calls) == 1 + 40 + 1 + 30

    def hang(fn):
        raise TimeoutError("more than 10 s")

    ho.runner = hang
    assert "fails when loaded: TimeoutError" in ho.check(GOOD, "T4:CFP")["verdict"] and "fails when loaded: TimeoutError" in ho.check_render(GOOD_RENDER, "cfp_glaucoma_workup", ["T7 CFP"], STATE)["verdict"]


A_GEN = {"op": "generate", "item": "H2", "family": "T4", "modality": "CFP", "problem": "p", "idea": "grade by the 4-2-1 rule"}
A_DESC_BAD = {"op": "modify", "item": "H1", "tool": "cfp_pdr_cascade", "change": "description", "target": "T7 CFP", "text": "You should use this for PDR."}
A_DEL_PROTECTED = {"op": "delete", "item": "M1", "tool": "oct_fmue_16class", "target": "T5 OCT", "problem": "p"}


# --------------------------------------------------------------------------- background thread


# --------------------------------------------------------------------------- the gate's side


def test_design_prompt_states_the_relaxed_rules_and_the_modality(tmp_path):
    ho = make_opt(tmp_path)
    u = ho.design_prompt("T5 OCT", "p", "i", "LEDGER", None)
    assert "<= 600 characters" in u and "Numbers, probabilities and percentages are fine" in u and "never state the conclusion itself" in u and '"the answer is", "answer:", "diagnosis:"' in u
    assert "more than\nhalf of the outputs of the tool contain" in u and "Top-level code is allowed" in u
    assert "Visual raw materials of OCT images: the OCT B-scan" in u and "pseudo-diagnosis" not in u and "a percentage or a confidence" not in u
    assert "Visual raw materials of CFP images: the colour fundus image" in ho.design_prompt("T4 CFP", "p", "i", "L", None)
    assert "scipy" in u


# --------------------------------------------------------------------------- the library diff, the API text, the reliability card


def test_optimizer_refuses_a_hx_with_label_access(tmp_path):
    bad = SimpleNamespace(**{**vars(FAKE_HX), "dev_labeled": lambda t: []})
    with pytest.raises(ValueError, match="dev_labeled"):
        HO.ToolOptimizer(tmp_path, make_questions(), llm_call=Script(), hx=bad, api_doc="", exec_source=fake_exec, register=lambda q: None, runner=lambda f: f(), warm=lambda c: None,
                            atomic_tools=["a"])


# --------------------------------------------------------------------------- with the negotiation module


# --------------------------------------------------------------------------- the render op
def rvariant(old, new):
    assert old in GOOD_RENDER
    return GOOD_RENDER.replace(old, new)


@pytest.mark.parametrize("code,expect", [
    ("import os\ndef render(record):\n    return 'x'\n", "imports are limited to math and re"),
    ("from math import sqrt\nimport numpy\ndef render(record):\n    return 'x'\n", "imports are limited to math and re"),
    ("def render(record):\n    return hx.field('q', 'p')\n", "no hx, file or network access"),
    ("def render(record):\n    return open('/etc/passwd').read()\n", "'open'"),
    ("def render(record):\n    return getattr(record, 'x')\n", "'getattr'"),
    ("def render(record):\n    return record.__class__.__name__\n", "private attribute"),
    ("def render(record):\n    return str(other_data)\n", "undefined name(s) ['other_data']"),
    ("class A:\n    pass\ndef render(record):\n    return 'x'\n", "ClassDef is not allowed in a render"),
    ("x = open('f')\ndef render(record):\n    return 'x'\n", "uses 'open'"),
    ("def render(record, extra):\n    return 'x'\n", "exactly one parameter"),
    ("def show(record):\n    return 'x'\n", "exactly one parameter"),
    ("def render(:\n", "does not parse"),
])
def test_render_static_check_rejects(code, expect):
    assert expect in (HO.render_static_check(code) or "")


def test_render_static_check_accepts_record_math_re_and_local_helpers():
    ok = ("import math, re\nfrom math import sqrt\nFLAGS = {'a': 1}\ndef _norm(x):\n    return round(sqrt(abs(x)), 2)\n"
          "def render(record):\n    p = record.get('predictions') or {}\n    items = [str(k) + '=' + str(v) for k, v in sorted(p.items()) if isinstance(v, (int, float))]\n"
          "    try:\n        z = math.floor(p['vcdr'] * 10)\n    except KeyError as e:\n        z = 0\n    return re.sub(r'\\s+', ' ', '; '.join(items)) + str(z) + str(_norm(-4))\n")
    assert HO.render_static_check(ok) is None
    assert HO.render_static_check(GOOD_RENDER) is None
    for relaxed in ("for i in range(3):\n    pass\ndef render(record):\n    return 'x'\n", "TABLE = dict(a=1)\ndef render(record):\n    return str(TABLE)\n",
                    "def h(x=len('ab')):\n    return x\ndef render(record):\n    return str(h())\n"):
        assert HO.render_static_check(relaxed) is None, relaxed                                   # no top-level rule
    ns = HO.exec_render(ok)
    assert ns["render"]({"predictions": {"vcdr": 0.55, "p": 0.1}}).endswith("52.0") or ns["render"]({"predictions": {"vcdr": 0.55}})


def test_exec_render_has_no_builtins_to_escape_with():
    ns = HO.exec_render("import math\ndef render(record):\n    return str(math.sqrt(4))\n")
    assert ns["render"]({}) == "2.0"
    with pytest.raises(ImportError):
        HO.exec_render("import os\ndef render(record):\n    return ''\n")
    ns2 = HO.exec_render("def render(record):\n    return open('x')\n")                     # not reachable through the static check, and not available at run time either
    with pytest.raises(NameError):
        ns2["render"]({})


def test_new_matches_ignore_what_the_original_rendering_already_says():
    assert HO.new_matches(HO.STATS_IN_TEXT, "agreement 87%; recall 3/4", "agreement 87%") == ["3/4"]
    assert HO.new_matches(HO.DECISION_WORDS, "You should look", "never mind") == ["should"] and HO.new_matches(HO.DECISION_WORDS, "never", "never") == []


def render_opt(tmp_path, script=None):
    return make_opt(tmp_path, script)


def test_check_render_passes_a_good_render_and_reports_the_example(tmp_path):
    ck = render_opt(tmp_path).check_render(GOOD_RENDER, "cfp_glaucoma_workup", ["T7 CFP"], STATE)
    assert ck["verdict"] == "PASS" and ck["questions"] == 30 and ck["errors"] == 0 and ck["differs"] == 30 and ck["max_chars"] <= 800
    assert ck["example"]["original"].startswith("referable_glaucoma=") and ck["example"]["new"].startswith("glaucoma workup: vertical cup-to-disc ratio")


@pytest.mark.parametrize("name,code,expect", [
    ("empty", rvariant("return \"glaucoma", "return \"  \" if True else \"glaucoma"), "the output is empty on 30 questions"),
    ("long", rvariant("% (p.get(\"vcdr\", 0.0), flag, p.get(\"p\", 0.0))", "% (p.get(\"vcdr\", 0.0), flag, p.get(\"p\", 0.0)) + 'x' * 800"), "at most 800"),
    ("letter", rvariant("model probability", "answer B, model probability"), "option letter"),
    ("stats", rvariant("model probability", "recall 6 of 21 model probability"), "training-set statistic"),
    ("decision", rvariant("model probability", "you should trust the model probability"), "decision wording"),
    ("only_na", "def render(record):\n    return 'n/a'\n", "30 of 30 outputs contain a missing value"),
    ("identical", "def render(record):\n    p = record['predictions']\n    return f\"referable_glaucoma={'yes' if p['morphology_override'] else 'no'} p={p['p']}; vCDR={p['vcdr']}\"\n", "identical to the original rendering"),
    ("errors", rvariant('p = record.get("predictions", {})', 'p = record["nope"]'), "errors on >20%"),
    ("not_str", "def render(record):\n    return 3\n", "errors on >20%"),
    ("hx", "def render(record):\n    return hx.field('q', 'p')\n", "no hx, file or network access"),
    ("import", "import json\ndef render(record):\n    return json.dumps(record)\n", "imports are limited"),
])
def test_check_render_failures(tmp_path, name, code, expect):
    ck = render_opt(tmp_path).check_render(code, "cfp_glaucoma_workup", ["T7 CFP"], STATE)
    assert ck["verdict"].startswith("FAIL: ") and expect in ck["verdict"], ck["verdict"]


def test_check_render_does_not_apply_the_pseudo_diagnosis_words_and_ignores_the_tools_own_wording(tmp_path):
    ok = rvariant("model probability", "model probability (confidence)")                          # 'confidence' is a pseudo-diagnosis word for generated tools, not for a render
    assert render_opt(tmp_path).check_render(ok, "cfp_glaucoma_workup", ["T7 CFP"], STATE)["verdict"] == "PASS"

    def tr(q, tool, lib):                                                                       # the tool's own text contains a percentage and 'never': kept by the render, not flagged
        r = fake_tool_record(q, tool, lib)
        return {"record": r["record"], "rendered": r["rendered"] + "; agreement 87%, never empty"}

    ho = render_opt(tmp_path / "b")
    ho.tool_record = tr
    keep = rvariant("model probability", "agreement 87%%, never empty, model probability")
    assert ho.check_render(keep, "cfp_glaucoma_workup", ["T7 CFP"], STATE)["verdict"] == "PASS"


def test_check_render_n_a_only_when_the_original_had_none(tmp_path):
    ho = render_opt(tmp_path)
    half = "def render(record):\n    p = record['predictions']\n    return 'n/a' if p['n_lesions'] < 2 else 'lesions %d' % p['n_lesions']\n"
    ck = ho.check_render(half, "cfp_glaucoma_workup", ["T7 CFP"], STATE)             # n_lesions = i % 5: 2 of 5 questions say n/a -> 12 of 30
    assert ck["unavailable"] == {"count": 12, "outputs": 30} and ck["verdict"] == "PASS"
    most = half.replace("< 2", "< 4")                                                 # 24 of 30
    ck = ho.check_render(most, "cfp_glaucoma_workup", ["T7 CFP"], STATE)
    assert ck["verdict"].startswith("FAIL: ") and "24 of 30 outputs contain a missing value" in ck["verdict"]


def test_check_render_reads_only_the_questions_of_its_types_and_needs_records(tmp_path):
    ho = render_opt(tmp_path)
    ck = ho.check_render(GOOD_RENDER, "cfp_glaucoma_workup", ["T4 CFP", "T7 CFP"], STATE)
    assert ck["questions"] == 70 and ck["verdict"] == "PASS"
    ck2 = ho.check_render(GOOD_RENDER, "oct_fmue_16class", ["T5 OCT"], STATE)                      # the fake has no record for an OCT tool
    assert ck2["verdict"].startswith("FAIL: oct_fmue_16class has no record")


# --------------------------------------------------------------------------- the tool_record query


# --------------------------------------------------------------------------- conflict rule (b): postponement
def test_postponement_rule():
    P = HO.ToolOptimizer.postponement
    taught = {"cfp_glaucoma_workup": ["T7 CFP"], "oct_fmue_16class": []}
    assert "rule (b)" in P({"op": "delete", "tool": "cfp_glaucoma_workup"}, taught)[0] and P({"op": "delete", "tool": "cfp_pdr_cascade"}, taught) == (None, None)
    assert "rule (b)" in P({"op": "delete", "tool": "oct_fmue_16class"}, taught)[0]
    assert "hiding it is postponed" in P({"op": "modify", "change": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 CFP"]}, taught)[0]
    assert P({"op": "modify", "change": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 CFP", "T4 CFP"]}, taught) == (None, ["T4 CFP"])          # only the taught type waits
    assert P({"op": "modify", "change": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T4 CFP"]}, taught) == (None, ["T4 CFP"])
    assert "postponed" in P({"op": "modify", "change": "scope", "tool": "oct_fmue_16class", "remove": ["T5 OCT"]}, taught)[0]               # [] = taught on every type
    assert P({"op": "modify", "change": "description", "tool": "cfp_glaucoma_workup"}, taught) == (None, None) and P({"op": "delete", "tool": "x"}, None) == (None, None)


def test_the_data_card_is_the_same_whatever_the_labels_are(tmp_path):
    Q = make_questions()
    flipped = {k: {**q, "gt_letters": ["A"]} for k, q in Q.items()}
    a = HO.build_card("T4 CFP", [q for q in Q.values() if q["family"] == "T4"], FAKE_HX)
    b = HO.build_card("T4 CFP", [q for q in flipped.values() if q["family"] == "T4"], FAKE_HX)
    assert a == b
    # a group of sibling fields is sampled (at most per_group), the whole card is ordered by name
    many = SimpleNamespace(fields=lambda qid: {f"tool:x:grp.f{k:02d}": float(k + _idx(qid) % 3) for k in range(10)} | {"a:single": float(_idx(qid) % 4)}, mask_area=lambda q, n: 0.0, MASK_NAMES=[])
    card = HO.build_card("T7 CFP", [q for q in Q.values() if q["family"] == "T7"], many, per_group=3)
    names = [l.split()[0] for l in card.splitlines() if "range [" in l and "tool:" in l or l.startswith("  a:single")]
    assert names == ["a:single", "tool:x:grp.f00", "tool:x:grp.f01", "tool:x:grp.f02"]


# --------------------------------------------------------------------------- postponement


# --------------------------------------------------------------------------- one step under the communication's decision
V_ACT = {"item": "H1", "op": "modify", "change": "description", "tool": "cfp_pdr_cascade", "target": "T7 CFP", "text": "Reports the cascade category of proliferative diabetic retinopathy.", "problem": "p. Evidence: Q1"}


def payload(actions, taught=None, **kw):
    dec = {"actions": list(actions), "analysis": "because", "dropped": [{"action": {"id": "H9"}, "why": "dropped for the cap"}], "queries": [{"side": "harness", "round": 1, "n": 1, "name": "card"}],
           "turns": 4, "card_lines": [{"step": 10, "side": "harness", "card": "T7 CFP", "text": "x 1"}], "ops": [{"id": "H1"}], "failures": [], **kw}
    return {"overview": "THE OVERVIEW", "decide": lambda: dec, "taught": dict(taught or {})}


def run_step(ho, step, actions, state=STATE, taught=None, **kw):
    ho.start(step, state, payload(actions, taught, **kw))
    return ho.wait()


def test_the_step_takes_the_decision_of_the_communication(tmp_path):
    res = run_step(make_opt(tmp_path), 10, [V_ACT])
    assert res.record["skipped"] is False and [c.id for c in res.candidates] == ["s10_a0"]
    assert res.candidates[0].action == {"kind": "description", "tool": "cfp_pdr_cascade", "text": V_ACT["text"], "target": "T7 CFP"}
    assert res.record["analysis"] == "because" and res.record["queries"][0]["name"] == "card" and res.record["decision_turns"] == 4 and res.record["card_lines"][0]["card"] == "T7 CFP"
    assert res.record["dropped"][-1]["why"] == "dropped for the cap"


def test_the_cap_of_three_actions_and_conflict_rule_b_with_the_carry(tmp_path):
    acts = [dict(V_ACT, item=f"H{i}", text=f"Reports the cascade category number {i} of proliferative diabetic retinopathy.") for i in range(1, 5)]
    res = run_step(make_opt(tmp_path / "a"), 10, acts)
    assert len(res.candidates) == 3 and any("over the cap of 3 actions per step" in d["why"] for d in res.record["dropped"])
    d = {"item": "H2", "op": "delete", "tool": "oct_fmue_16class", "target": "T5 OCT", "problem": "p. Evidence: Q2"}
    res = run_step(make_opt(tmp_path / "b"), 10, [d], taught={"oct_fmue_16class": ["T5 OCT"]})
    assert res.candidates == [] and res.record["postponed_new"][0]["action"]["tool"] == "oct_fmue_16class" and res.record["actions"][0]["status"] == "postponed"
    ho2 = make_opt(tmp_path / "c")
    ho2.postponed = list(res.record["postponed_new"])                                              # carried to the next step when the conflict is gone
    r2 = run_step(ho2, 11, [])
    assert [c.action for c in r2.candidates] == [{"kind": "delete", "tool": "oct_fmue_16class", "target": "T5 OCT"}]
    assert r2.record["postponed_carried"][0]["tool"] == "oct_fmue_16class" and r2.record["actions"][0]["carried_from_step"] == 10 and ho2.postponed == []


def test_a_postponed_action_is_dropped_when_the_conflict_persists_or_it_is_too_old(tmp_path):
    dele = {"op": "delete", "item": "H1", "tool": "oct_fmue_16class", "target": "T5 OCT", "problem": "p"}
    taught = {"oct_fmue_16class": []}
    ho = make_opt(tmp_path)
    run_step(ho, 10, [dele], taught=taught)
    assert [p["step"] for p in ho.postponed] == [10]
    r11 = run_step(ho, 11, [], taught=taught)                                                       # still taught
    assert r11.candidates == [] and "the conflict persists" in r11.record["postponed_dropped"][0]["why"] and ho.postponed == []
    ho.postponed = [{"step": 8, "action": dict(dele), "reason": "old"}]
    r12 = run_step(ho, 12, [])
    assert "older than one step" in r12.record["postponed_dropped"][0]["why"] and r12.candidates == [] and ho.postponed == []


def test_postponed_actions_count_within_the_cap_of_three(tmp_path):
    ho = make_opt(tmp_path)
    dele = {"op": "delete", "item": "H1", "tool": "oct_fmue_16class", "target": "T5 OCT", "problem": "p"}
    scopes = [{"op": "modify", "item": "H1", "tool": t, "change": "scope", "target": "T7 CFP", "remove": ["T7 CFP"], "problem": "p"} for t in ("cfp_glaucoma_workup", "cfp_pdr_cascade", "cfp_flair")]
    ho.postponed = [{"step": 10, "action": a, "reason": "r"} for a in [dele] + scopes]               # four postponed actions, the cap is three
    r = run_step(ho, 11, [])
    assert len(r.record["postponed_carried"]) == 3 and len(r.record["postponed_dropped"]) == 1 and "over the cap of 3" in r.record["postponed_dropped"][0]["why"]
    assert len(r.record["actions"]) == 3


def test_a_partly_postponed_hide_keeps_its_postponed_types_for_the_next_step(tmp_path):
    hide = {"op": "modify", "item": "H1", "tool": "cfp_glaucoma_workup", "change": "scope", "target": "T7 CFP", "remove": ["T7 CFP", "T4 CFP"], "problem": "p"}
    ho = make_opt(tmp_path)
    r = run_step(ho, 10, [hide], taught={"cfp_glaucoma_workup": ["T4 CFP"]})
    assert r.candidates[0].action["remove"] == ["T7 CFP"] and [p["action"]["remove"] for p in ho.postponed] == [["T4 CFP"]]
    assert r.record["actions"][0]["postponed_types"] == ["T4 CFP"]
    r2 = run_step(make_opt(tmp_path / "b"), 10, [hide], taught={"cfp_glaucoma_workup": ["T7 CFP", "T4 CFP"]})
    assert r2.candidates == [] and r2.record["actions"][0]["status"] == "postponed"


def test_an_action_still_meets_the_programs_checks(tmp_path):
    res = run_step(make_opt(tmp_path), 10, [dict(V_ACT, text="You should use this tool for PDR.")])
    assert res.candidates == [] and res.record["actions"][0]["status"] == "rejected" and "should" in res.record["actions"][0]["rejected_by_bookkeeping"]


def test_a_failed_design_is_not_a_candidate_and_a_passing_one_is(tmp_path):
    bad = block(variant('f" (hemorrhages in {q} quadrants)"', '" (the answer is B)"'))
    ho = make_opt(tmp_path / "a", Script({"design": [bad, bad]}))
    r = run_step(ho, 10, [A_GEN])
    a = r.record["actions"][0]
    assert r.candidates == [] and a["status"] == "design_failed" and [h["check"][:4] for h in a["design_rounds"]] == ["FAIL", "FAIL"]
    r2 = run_step(make_opt(tmp_path / "b", Script({"design": [block(GOOD)]})), 10, [A_GEN])
    (c,) = r2.candidates
    assert c.kind == "generate" and c.target == "T4 CFP" and c.action["name"] == "gen_T4_CFP_s10" and c.action["code"] == GOOD and c.action["step"] == 10 and c.action["task"] == "T4 CFP"


def test_two_generates_of_one_type_get_distinct_names(tmp_path):
    r = run_step(make_opt(tmp_path, Script({"design": [block(GOOD), block(GOOD)]})), 10, [A_GEN, {**A_GEN, "idea": "another"}])
    assert [c.action["name"] for c in r.candidates] == ["gen_T4_CFP_s10", "gen_T4_CFP_s10_b"]


def test_modify_code_of_a_generated_tool_targets_its_type_and_shows_the_current_version(tmp_path):
    state = {**STATE, "generated": {"gen_T4_CFP_s10": {"task": "T4 CFP", "description": "d", "code": GOOD_OLD, "created_step": 10}}}
    a = {"op": "modify", "item": "H1", "tool": "gen_T4_CFP_s10", "change": "code", "target": "T4 CFP", "problem": "p", "idea": "fix"}
    s = Script({"design": [block(GOOD)]})
    r = run_step(make_opt(tmp_path, s), 20, [a], state=state)
    (c,) = r.candidates
    assert c.kind == "code" and c.action == {"kind": "code", "tool": "gen_T4_CFP_s10", "code": GOOD, "step": 20, "target": "T4 CFP"}
    assert "CURRENT VERSION (revise it)" in [x for x in s.calls if "design1" in x["tag"]][0]["user"]


def test_a_render_action_becomes_a_candidate_and_a_failed_render_does_not(tmp_path):
    r = run_step(make_opt(tmp_path, Script({"design": [block(GOOD_RENDER)]})), 10, [A_RENDER])
    (c,) = r.candidates
    assert c.kind == "render" and c.target == "T7 CFP" and c.item == "H1"
    assert c.action == {"kind": "render", "tool": "cfp_glaucoma_workup", "code": GOOD_RENDER, "types": ["T7 CFP"], "target": "T7 CFP", "step": 10}
    assert r.record["actions"][0]["check"]["verdict"] == "PASS"
    bad = {**A_RENDER, "idea": "again"}
    r2 = run_step(make_opt(tmp_path / "b", Script({"design": [block("def render(record):\n    return ''\n"), block("import os\ndef render(record):\n    return ''\n")]})), 10, [bad])
    assert r2.candidates == [] and r2.record["actions"][0]["status"] == "design_failed"


def test_every_candidate_kind_is_a_library_action_and_a_candidate_writes_its_version(tmp_path):
    from cotap.library import versions as library

    state = {**STATE, "generated": {"gen_T4_CFP_s5": {"task": "T4 CFP", "description": "d", "code": GOOD_OLD, "created_step": 5}, "gen_T7_CFP_s5": {"task": "T7 CFP", "description": "d", "code": GOOD, "created_step": 5}}}
    acts = [A_GEN, {"op": "modify", "item": "H1", "tool": "gen_T4_CFP_s5", "change": "code", "target": "T4 CFP", "idea": "fix"},
            {"op": "modify", "item": "H1", "tool": "cfp_pdr_cascade", "change": "description", "target": "T4 CFP", "text": "Reports the cascade category."}]
    r = run_step(make_opt(tmp_path, Script({"design": [block(GOOD), block(GOOD)]})), 10, acts, state=state)
    r2 = run_step(make_opt(tmp_path / "b"), 10, [{"op": "modify", "item": "H1", "tool": "cfp_glaucoma_workup", "change": "scope", "target": "T7 CFP", "remove": ["T7 CFP"]},
                                              {"op": "delete", "item": "H1", "tool": "gen_T7_CFP_s5", "target": "T7 CFP"}], state=state)
    cands = r.candidates + r2.candidates
    assert [c.kind for c in cands] == ["generate", "code", "description", "scope", "delete"]
    for c in cands:
        a = library.normalize_action(c.action)
        assert a["kind"] == c.kind and a["target"] == c.target and (c.kind != "generate" or a["task"] == "T4 CFP" and a["step"] == 10)
    lib = tmp_path / "lib"
    lib.mkdir()
    out = r.candidates[0].write(lib)
    assert out["name"] == "gen_T4_CFP_s10" and (lib / "gen_tools" / "gen_T4_CFP_s10" / "tool.py").read_text().strip() == GOOD.strip()
    assert json.loads((lib / "gen_tools" / "gen_T4_CFP_s10" / "meta.json").read_text())["created_step"] == 10 and library.generated_tools(lib)["gen_T4_CFP_s10"].task == "T4 CFP"
    st = HO.state_from_library(lib)
    assert st["generated"]["gen_T4_CFP_s10"]["code"].strip() == GOOD.strip() and st["deleted"] == []


def test_deleting_a_generated_tool_is_a_candidate_like_any_other(tmp_path):
    state = {**STATE, "generated": {"gen_T7_CFP_s5": {"task": "T7 CFP", "description": "d", "code": GOOD, "created_step": 5}}}
    a = {"op": "delete", "item": "H1", "tool": "gen_T7_CFP_s5", "target": "T7 CFP", "problem": "unused"}
    (c,) = run_step(make_opt(tmp_path), 10, [a], state=state).candidates
    assert c.kind == "delete" and c.action == {"kind": "delete", "tool": "gen_T7_CFP_s5", "target": "T7 CFP"} and c.target == "T7 CFP"


def test_one_step_runs_in_a_background_thread_and_a_bug_becomes_a_skip(tmp_path):
    ho = make_opt(tmp_path)
    assert ho.wait() is None
    slow = payload([])
    inner = slow["decide"]
    slow["decide"] = lambda: (time.sleep(0.4), inner())[1]
    t0 = time.time()
    ho.start(10, STATE, slow)
    assert time.time() - t0 < 0.2 and ho._thread.is_alive()
    with pytest.raises(RuntimeError, match="still running"):
        ho.start(11, STATE, payload([]))
    res = ho.wait()
    assert res.step == 10 and res.wait_s >= 0.2 and res.record["wait_s"] == res.wait_s and ho.wait() is None
    boom = payload([])
    boom["decide"] = lambda: 1 / 0
    ho.start(12, STATE, boom)
    r = ho.wait()
    assert r.record["skipped"] and "ZeroDivisionError" in r.record["reason"] and r.candidates == []


def test_expired_or_abandoned_work_commits_nothing(tmp_path):
    act = dict(V_ACT)
    # 1. a deadline that had passed before the work started: nothing is started; an ABANDONED step commits nothing at all
    ho = make_opt(tmp_path / "a")
    ho.postponed = [{"step": 9, "action": {"op": "delete", "tool": "oct_fmue_16class", "target": "T5 OCT"}, "reason": "r"}]
    before = list(ho.postponed)
    pl = payload([act])
    pl["deadline"] = time.time()
    ho.start(10, STATE, pl)
    res = ho.wait()
    assert res.candidates == [] and res.record["actions"][0]["status"] == "deadline" and "deadline_passed" in res.record
    ho1b = make_opt(tmp_path / "a2")
    ho1b.postponed = list(before)
    cancel = threading.Event()
    plc = payload([act])
    cancel.set()                                                                                   # abandoned before it could do anything
    plc["cancel"] = cancel
    ho1b.start(10, STATE, plc)
    ho1b.wait()
    assert ho1b._result is None and ho1b.postponed == before            # abandoned: no result delivered, no queue update


def test_the_settings_defaults():
    s = HO.ToolSettings()
    assert (s.max_actions, s.design_rounds, s.gen_desc_max, s.desc_max, s.render_max, s.error_frac) == (3, 2, 600, 600, 300, 0.2)

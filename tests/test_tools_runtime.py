"""Unit tests of the generated-tool runtime on synthetic data: static checks, time and output limits, tool packages, render overrides and the primitive API."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
from PIL import Image

from cotap.tools import runtime as TR

TOOL = '''
DESCRIPTION = "toy: image size and a cached value"
def compute(qid):
    img = hx.image(qid)
    return {"w": img.size[0], "h": img.size[1], "q": hx.field(qid, "tool:cfp_eyeq:score", -1.0), "n": len(hx.fields(qid))}
def render(v):
    return "; ".join(f"{k}={round(x, 3) if isinstance(x, float) else x}" for k, x in v.items())
'''


@pytest.fixture()
def question(tmp_path):
    p = tmp_path / "img.png"
    Image.fromarray(np.full((48, 64, 3), 120, dtype=np.uint8)).save(p)
    q = {"qid": "E_T1_50001", "image_id": "pool/a", "path": str(p), "family": "T1", "modality": "CFP", "source": "X", "options": ["a", "b"], "gt_letters": ["A"], "gt_text": "a"}
    entry = {"tools": {"cfp_eyeq": {"status": "ok", "predictions": {"score": 0.25, "nested": {"x": 1}}}}}
    TR.register_question(q, entry)
    return q, entry


def package(lib, name, code=TOOL, task="T1 CFP", **meta):
    d = lib / TR.GEN_DIR / name
    d.mkdir(parents=True)
    (d / TR.TOOL_FILE).write_text(code)
    (d / TR.META_FILE).write_text(json.dumps({"name": name, "task": task, "created_step": 3, **meta}))
    return d


def test_api_surface_and_the_registry_keeps_no_label(question):
    q, _ = question
    for n in TR.API_NAMES:
        assert hasattr(TR.hx, n), n
    for n in TR.FORBIDDEN_NAMES:
        assert not hasattr(TR.hx, n)
    assert "dev_labeled" not in TR.api_doc() and TR.api_doc().startswith("MASK_NAMES = ")
    assert not ({"gt_letters", "options", "gt_text"} & set(TR._REG[q["qid"]]))
    assert TR.hx.MASK_NAMES.__class__ is tuple
    ns = TR.exec_tool_source("import hx_api as hx2\nfrom hx_api import field\nDESCRIPTION='d'\ndef compute(qid): return {}\n")
    assert ns["hx2"] is TR.hx and ns["field"] is TR.field


def test_primitives_read_the_registered_question(question):
    q, entry = question
    assert TR.image(q["qid"]).size == (64, 48)
    assert TR.fields(q["qid"])["tool:cfp_eyeq:score"] == 0.25 and TR.fields(q["qid"])["tool:cfp_eyeq:nested.x"] == 1.0
    assert TR.field(q["qid"], "tool:cfp_eyeq:score") == 0.25 and TR.field(q["qid"], "nope", 7) == 7
    out = TR.tool_output(q["qid"], "cfp_eyeq")
    out["score"] = 99                                          # a copy: the cache entry is never changed
    assert TR.tool_output(q["qid"], "cfp_eyeq")["score"] == 0.25 and entry["tools"]["cfp_eyeq"]["predictions"]["score"] == 0.25
    assert TR.tool_output(q["qid"], "cfp_none") == {}
    assert TR.crop(TR.image(q["qid"]), (0, 0, 10, 10), 2.0).size[0] >= 10
    with pytest.raises(KeyError):
        TR.image("not-registered")


def test_static_checks():
    ok = "DESCRIPTION='x'\ndef compute(qid):\n    return {'a': 1}\n"
    assert TR.validate_tool_static(ok) is None
    for bad in ("import os\n" + ok, "import numpy as np\nnp.load('f')\n" + ok, "DESCRIPTION='x'\ndef compute(q):\n    return open('f')\n", "DESCRIPTION='x'\ndef compute(q):\n    return {}.__class__\n",
                "x = (", "def compute(q): return {}\n", "DESCRIPTION='x'\nglobal g\ndef compute(q): return {}\n"):
        assert TR.validate_tool_static(bad), bad
    assert TR.validate_render_source("def render(r):\n    return str(r)\n") is None
    for bad in ("import os\ndef render(r): return ''\n", "def f(r): return 1\n", "def render(r):\n    return open('x').read()\n"):
        assert TR.validate_render_source(bad), bad
    assert TR.task_key("t4_cfp") == "T4 CFP" and TR.task_key("T7:oct") == "T7 OCT" and TR.task_key("x") is None


def test_time_limit_and_output_limit():
    assert TR.call_limited(lambda: 5, 1.0) == 5
    with pytest.raises(TR.ToolTimeout):
        TR.call_limited(lambda: [None for _ in iter(int, 1)], 0.3)
    text, cut = TR.clip_output("x" * 500, TR.OUTPUT_LIMIT, "t")
    assert len(text) == TR.OUTPUT_LIMIT and text.endswith(TR.TRUNC_MARK) and cut
    assert TR.clip_output("short", TR.OUTPUT_LIMIT, "t") == ("short", False)
    assert TR.truncation_stats()["t"]["truncated"] >= 1


def test_generated_tool_package(tmp_path, question):
    q, entry = question
    package(tmp_path, "gen_T1_CFP_s3")
    package(tmp_path, "gen_T2_CFP_s4", task="T2 CFP")
    tools = TR.load_generated(str(tmp_path))
    assert sorted(tools) == ["gen_T1_CFP_s3", "gen_T2_CFP_s4"]
    t = tools["gen_T1_CFP_s3"]
    assert t.applies_to("CFP", "T1") and not t.applies_to("CFP", "T2") and not t.applies_to("OCT", "T1")
    assert t.schema() == {"type": "function", "function": {"name": "gen_T1_CFP_s3", "description": "toy: image size and a cached value",
                                                            "parameters": {"type": "object", "properties": {}, "required": []}}}
    r = t.execute(q, entry)
    assert r["error"] is None and r["text"] == "- gen_T1_CFP_s3: w=64; h=48; q=0.25; n=2" and r["raw"] == "w=64; h=48; q=0.25; n=2"
    assert len(t.sha256()) == 64 and TR.load_generated(str(tmp_path)) is TR.load_generated(str(tmp_path))
    assert TR.load_generated("none") == {} and TR.load_generated(str(tmp_path / "missing")) == {}


def test_a_failing_tool_reports_error_and_a_broken_package_is_skipped(tmp_path, question):
    q, entry = question
    package(tmp_path, "gen_T1_CFP_s1", 'DESCRIPTION = "raises"\ndef compute(qid):\n    raise RuntimeError("boom")\n')
    package(tmp_path, "gen_T1_CFP_s2", "import os\nDESCRIPTION='x'\ndef compute(q): return {}\n")
    tools = TR.load_generated(str(tmp_path))
    assert sorted(tools) == ["gen_T1_CFP_s1"]
    r = tools["gen_T1_CFP_s1"].execute(q, entry)
    assert r["text"] == "- gen_T1_CFP_s1: error" and r["error"].startswith("RuntimeError") and any("gen_T1_CFP_s2" in e for e in TR.LOAD_ERRORS)


def test_long_output_is_cut_and_a_slow_tool_times_out(tmp_path, question, monkeypatch):
    q, entry = question
    package(tmp_path, "gen_T1_CFP_s5", 'DESCRIPTION = "long"\ndef compute(qid):\n    return {"t": "z" * 1000}\n')
    r = TR.load_generated(str(tmp_path))["gen_T1_CFP_s5"].execute(q, entry)
    assert r["truncated"] and r["raw"].endswith(TR.TRUNC_MARK) and len(r["raw"]) == TR.OUTPUT_LIMIT
    lib2 = tmp_path / "lib2"
    package(lib2, "gen_T1_CFP_s6", 'DESCRIPTION = "slow"\ndef compute(qid):\n    while True:\n        pass\n')
    monkeypatch.setattr(TR, "CALL_LIMIT_S", 0.5)
    t0 = time.time()
    r = TR.load_generated(str(lib2))["gen_T1_CFP_s6"].execute(q, entry)
    assert r["text"] == "- gen_T1_CFP_s6: error" and "ToolTimeout" in r["error"] and time.time() - t0 < 5


def test_atomic_render_override(tmp_path):
    d = tmp_path / TR.RENDER_DIR
    d.mkdir()
    (d / "cfp_eyeq.py").write_text("def render(record):\n    return '- cfp_eyeq: custom ' + str(record['predictions']['score'])\n")
    (d / "cfp_eyeq.json").write_text(json.dumps({"tool": "cfp_eyeq", "types": ["T1 CFP"]}))
    over = TR.load_atomic_render(str(tmp_path))
    assert sorted(over) == ["cfp_eyeq"] and over["cfp_eyeq"].types == {"T1 CFP"}
    rec = {"status": "ok", "predictions": {"score": 0.5}}
    text, err = over["cfp_eyeq"].observation(rec, lambda: "original")
    assert text == "- cfp_eyeq: custom 0.5" and err is None
    (d / "cfp_eyeq.py").write_text("def render(record):\n    return 'x' * 2000\n")
    text, err = TR.load_atomic_render(str(tmp_path))["cfp_eyeq"].observation(rec, lambda: "original")
    assert err is None and len(text) == TR.RENDER_MAX_CHARS and text.endswith(TR.TRUNC_MARK)       # a long override is cut, not dropped
    (d / "cfp_eyeq.py").write_text("def render(record):\n    return 12\n")
    text, err = TR.load_atomic_render(str(tmp_path))["cfp_eyeq"].observation(rec, lambda: "original")
    assert text == "original" and err.startswith("ValueError")                                     # an override that fails falls back to the original rendering
    assert TR.load_atomic_render("none") == {} and TR.load_atomic_render(str(tmp_path / "missing")) == {}

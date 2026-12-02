"""Library versions (cotap/library/store.py, versions.py): the version directories, tool generation, code / description / scope / render changes, deletion, fingerprints, replay of an action
on another base.  Toy library, no cache, no data."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from cotap.env import agent_env as ME
from cotap.library import store as L
from cotap.library import versions as L2
from cotap.tools import runtime as TR

CODE = 'DESCRIPTION = "facts: measures x"\ndef compute(qid):\n    return {"x": 1}\ndef render(v):\n    return "x=1"\n'


class NoCache:
    def entry(self, image_id, path=None, sha256=None):
        return None

    def resolve(self, image_id, path=None, sha256=None):
        return None


def _q(family="T4", modality="CFP", qid="t1"):
    return {"qid": qid, "image_id": "x/1.jpg", "modality": modality, "family": family, "prompt": "Which?", "options": ["A1", "B1"], "gt_letters": ["A"], "path": None, "sha256": None}


def _store(tmp_path):
    h0 = tmp_path / "H0"
    h0.mkdir(parents=True)
    (h0 / "library_meta.json").write_text(json.dumps({"library": "toy", "skills": []}))
    return L.LibraryStore.create(tmp_path / "lib", h0)


def _env(lib, q=None):
    env = ME.AgentEnv(str(lib), cache=NoCache())
    env.reset(q or _q())
    return env


def _names(env):
    return [t["function"]["name"] for t in env.tools]


def _gen(store, base=None, **kw):
    a = {"kind": "generate", "task": "T4 CFP", "name": "gen_T4_CFP_s5", "step": 5, "code": CODE, **kw}
    return L2.build_candidate(store, base or store.current(), a)


def _tree(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*")) if p.is_file()}


def test_version_format_is_the_step_librarys(tmp_path):
    store = _store(tmp_path)
    before = _tree(store.current())
    c = _gen(store)
    assert c.ok and c.version.name == "v0001" and c.version.parent == store.versions
    assert _tree(store.current()) == before and store.current().name == "v0000"            # the base version is never modified
    assert json.loads((c.version / "gen_tools" / "gen_T4_CFP_s5" / "meta.json").read_text()) == {"name": "gen_T4_CFP_s5", "task": "T4 CFP", "created_step": 5}
    assert (c.version / "gen_tools" / "gen_T4_CFP_s5" / "tool.py").read_text() == CODE
    last = json.loads((c.version / L2.LAST_FILE).read_text())
    assert last["parent"] == "v0000" and last["action"]["kind"] == "generate" and "code" not in last["action"]
    meta = json.loads((c.version / "library_meta.json").read_text())
    assert meta["version"] == "v0001" and meta["parent"] == "v0000"                           # trajectories record the version through library_meta.json
    L2.adopt(store, c.version)
    assert store.current().name == "v0001" and store.candidate_link.resolve().name == "v0001"
    c2 = _gen(store, step=6, name="gen_T4_CFP_s6")                                                                  # builds on the NEW current; numbering continues
    assert c2.version.name == "v0002" and set(L2.generated_tools(c2.version)) == {"gen_T4_CFP_s5", "gen_T4_CFP_s6"}
    assert not (c.version / "gen_tools" / "gen_T4_CFP_s6").exists()


def test_generate_names_and_code_checks(tmp_path):
    store = _store(tmp_path)
    c = _gen(store)
    assert c.action["name"] == "gen_T4_CFP_s5"
    assert not _gen(store, base=c.version).ok                                                 # the name exists
    bad = {
        "no compute": 'DESCRIPTION = "x"\n',
        "no description": "def compute(qid):\n    return {}\n",
        "syntax": "def compute(qid:\n",
        "label access": 'DESCRIPTION = "x"\ndef compute(qid):\n    return {"n": len(hx.dev_labeled("T4"))}\n',
        "label access 2": 'DESCRIPTION = "x"\ndef compute(qid):\n    return {"n": len(task_questions("T4"))}\n',
        "label access 3": 'DESCRIPTION = "x"\ndef compute(qid):\n    return {"n": len(_Q)}\n',
        "fails at load": 'DESCRIPTION = "x"\nraise RuntimeError("no")\ndef compute(qid):\n    return {}\n',
        "long description": 'DESCRIPTION = "' + "x" * 700 + '"\ndef compute(qid):\n    return {}\n',
    }
    for why, code in bad.items():
        r = _gen(store, code=code)
        assert not r.ok and r.error and not r.version.exists(), why                           # rejected, and no stray version directory is left
    assert sorted(p.name for p in store.versions.iterdir()) == ["v0000", "v0001"]
    with pytest.raises(L2.ActionError):
        L2.normalize_action({"kind": "generate", "task": "T4 CFP"})


def test_generated_tool_listed_only_on_its_type_and_fingerprint(tmp_path):
    store = _store(tmp_path)
    c = _gen(store)
    name = c.action["name"]
    on, off1, off2 = _env(c.version), _env(c.version, _q("T1", "CFP")), _env(c.version, _q("T4", "OCT"))
    assert name in _names(on) and name not in _names(off1) and name not in _names(off2)
    # a tool package of the library changes nothing for the other types: the whole initial prompt is identical
    base = _env(store.current(), _q("T1", "CFP"))
    assert base.tools == off1.tools and base.messages == off1.messages and base.tool_shas() == off1.tool_shas()
    assert on.tool_shas() == {f"gen:{name}": on.gen_tools[name].sha256()}


def test_modify_code_description_scope_delete(tmp_path):
    store = _store(tmp_path)
    c = _gen(store)
    name = c.action["name"]
    # code: generated tools only; the tool keeps its type and name
    c1 = L2.build_candidate(store, c.version, {"kind": "code", "tool": name, "code": CODE.replace("x=1", "x=2"), "step": 9})
    assert c1.ok and c1.action["target"] == "T4 CFP" and "x=2" in (c1.version / "gen_tools" / name / "tool.py").read_text()
    assert json.loads((c1.version / "gen_tools" / name / "meta.json").read_text())["created_step"] == 5
    assert not L2.build_candidate(store, c.version, {"kind": "code", "tool": "cfp_flair", "code": CODE, "target": "T4 CFP"}).ok
    # description of a generated tool: meta override (the code is untouched); of an atomic tool: atomic_descriptions.json (the environment's DESCRIPTIONS_FILE)
    d1 = L2.build_candidate(store, c.version, {"kind": "description", "tool": name, "text": "new facts", "target": "T4 CFP"})
    sch = {t["function"]["name"]: t["function"]["description"] for t in _env(d1.version).tools}
    assert sch[name] == "new facts" and (d1.version / "gen_tools" / name / "tool.py").read_text() == CODE
    d2 = L2.build_candidate(store, c.version, {"kind": "description", "tool": "cfp_dr_421_assessment", "text": "Counts lesions per quadrant.", "target": "T4 CFP"})
    assert json.loads((d2.version / "atomic_descriptions.json").read_text()) == {"cfp_dr_421_assessment": "Counts lesions per quadrant."}
    sch = {t["function"]["name"]: t["function"]["description"] for t in _env(d2.version).tools}
    assert sch["cfp_dr_421_assessment"] == "Counts lesions per quadrant." and sch["cfp_flair"] == ME.RV.DESCRIPTIONS["cfp_flair"]
    d3 = L2.build_candidate(store, d2.version, {"kind": "description", "tool": "cfp_flair", "text": "FLAIR scores.", "target": "T4 CFP"})
    assert set(json.loads((d3.version / "atomic_descriptions.json").read_text())) == {"cfp_dr_421_assessment", "cfp_flair"}              # earlier overrides are kept
    assert not L2.build_candidate(store, c.version, {"kind": "description", "tool": "cfp_flair", "text": "x" * 601, "target": "T4 CFP"}).ok
    assert not L2.build_candidate(store, c.version, {"kind": "description", "tool": "cfp_flair", "text": "ok"}).ok          # no target type
    # scope: atomic_scope.json; the tool disappears from that type only
    s1 = L2.build_candidate(store, c.version, {"kind": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 CFP"], "target": "T7 CFP"})
    assert json.loads((s1.version / "atomic_scope.json").read_text()) == {"cfp_glaucoma_workup": ["T7 CFP"]}
    assert "cfp_glaucoma_workup" not in _names(_env(s1.version, _q("T7", "CFP"))) and "cfp_glaucoma_workup" in _names(_env(s1.version, _q("T2", "CFP")))
    s2 = L2.build_candidate(store, s1.version, {"kind": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T2 CFP", "T7 CFP"], "target": "T2 CFP"})
    assert L2.scope_removed(s2.version) == {"cfp_glaucoma_workup": ["T2 CFP", "T7 CFP"]}
    assert not L2.build_candidate(store, s1.version, {"kind": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 CFP"], "target": "T7 CFP"}).ok      # nothing new
    assert not L2.build_candidate(store, c.version, {"kind": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 OCT"], "target": "T7 OCT"}).ok     # a CFP tool is not on OCT
    # delete: removed.json for an atomic tool, the package for a generated one; the name never comes back
    x1 = L2.build_candidate(store, c.version, {"kind": "delete", "tool": "oct_fluid_segmentation", "target": "T1 OCT"})
    assert json.loads((x1.version / "removed.json").read_text()) == {"removed": ["oct_fluid_segmentation"]}
    assert "oct_fluid_segmentation" not in _names(_env(x1.version, _q("T1", "OCT"))) and "oct_fluid_segmentation" in _names(_env(c.version, _q("T1", "OCT")))
    x2 = L2.build_candidate(store, c.version, {"kind": "delete", "tool": name, "target": "T4 CFP"})
    assert x2.ok and not (x2.version / "gen_tools" / name).exists() and name not in _names(_env(x2.version))
    assert not _gen(store, base=x2.version, name=name).ok
    assert not L2.build_candidate(store, c.version, {"kind": "delete", "tool": "no_such_tool", "target": "T4 CFP"}).ok
    assert not L2.build_candidate(store, x1.version, {"kind": "description", "tool": "oct_fluid_segmentation", "text": "x", "target": "T1 OCT"}).ok


def test_fingerprint_changes_exactly_where_expected(tmp_path):
    from cotap.eval.evaluate import _prompt_fingerprint

    store = _store(tmp_path)
    def fp(lib, q):
        env = _env(lib, q)
        return _prompt_fingerprint(env.messages, env.tools, env.tool_shas())
    types = [("T4", "CFP"), ("T7", "CFP"), ("T1", "OCT"), ("T5", "OCT"), ("T3", "UWF")]
    base = {t: fp(store.current(), _q(*t)) for t in types}
    def changed(c):
        return sorted(f"{a} {b}" for (a, b) in types if fp(c.version, _q(a, b)) != base[(a, b)])
    assert changed(L2.build_candidate(store, store.current(), {"kind": "description", "tool": "cfp_dr_421_assessment", "text": "test", "target": "T4 CFP"})) == ["T4 CFP", "T7 CFP"]
    assert changed(L2.build_candidate(store, store.current(), {"kind": "scope", "tool": "cfp_glaucoma_workup", "remove": ["T7 CFP"], "target": "T7 CFP"})) == ["T7 CFP"]
    assert changed(L2.build_candidate(store, store.current(), {"kind": "delete", "tool": "oct_fluid_segmentation", "target": "T1 OCT"})) == ["T1 OCT", "T5 OCT"]
    assert changed(_gen(store, task="T5 OCT", name="gen_T5_OCT_s5")) == ["T5 OCT"]
    c = _gen(store)
    c2 = L2.build_candidate(store, c.version, {"kind": "code", "tool": c.action["name"], "code": CODE + "# v2\n", "step": 7})
    assert fp(c.version, _q("T4", "CFP")) != fp(c2.version, _q("T4", "CFP")) and fp(c.version, _q("T7", "CFP")) == fp(c2.version, _q("T7", "CFP"))


def test_actions_are_replayable_on_another_base_and_diff(tmp_path):
    store = _store(tmp_path)
    a1 = {"kind": "description", "tool": "cfp_flair", "text": "FLAIR scores.", "target": "T4 CFP"}
    a2 = {"kind": "generate", "task": "T4 CFP", "name": "gen_T4_CFP_s5", "step": 5, "code": CODE}
    c1 = L2.build_candidate(store, store.current(), a1)
    c2 = L2.build_candidate(store, c1.version, a2)                                           # a2 replayed on top of a1 (the gate's "old" after adopting a1)
    d = L2.diff(c1.version, c2.version)
    assert d["generated_added"] == ["gen_T4_CFP_s5"] and d["descriptions_changed"] == [] and d["new"] == c2.version.name
    assert L2.diff(store.current(), c2.version)["descriptions_changed"] == ["cfp_flair"]
    v = L2.view(c2.version)
    assert v["generated_tools"]["gen_T4_CFP_s5"]["task"] == "T4 CFP" and v["description_overrides"] == {"cfp_flair": "FLAIR scores."}
    assert L2.normalize_action({"kind": "scope", "tool": "cfp_flair", "remove": ["t7:cfp"], "target": "T7 CFP"})["remove"] == ["T7 CFP"]
    for bad in ({"kind": "frobnicate"}, {"kind": "delete"}, {"kind": "scope", "tool": "cfp_flair", "target": "T7 CFP"}):
        with pytest.raises(L2.ActionError):
            L2.normalize_action(bad)


def test_libraries_without_the_new_files_are_untouched(tmp_path):
    store = _store(tmp_path)
    env = _env(store.current())
    assert env.all_gen == {} and env.gen_tools == {} and env.atomic_scope == {} and "gen:" not in json.dumps(env.tool_shas())
    assert ME.load_atomic_scope(None) == {} and ME.load_generated_tools("none") == {} and ME.load_generated_tools(str(store.current())) == {}


GOOD_RENDER = (
    "import math\nimport re\n"
    "def _pct(x):\n    return f'{round(100 * x)}'\n"
    "def render(record):\n"
    "    p = (record.get('predictions') or {})\n"
    "    return 'REWRITTEN vCDR=' + str(round(p.get('morphology_vCDR', math.nan), 2)) + ' override=' + str(p.get('morphology_override')) + ' ' + re.sub('x', 'y', 'xx')\n")


def test_validate_render_source():
    assert L2.validate_render_source(GOOD_RENDER) is None
    assert L2.validate_render_source("def render(record):\n    return '- t: ' + ', '.join(sorted(str(k) for k in record))\n") is None
    bad = {
        "import os": "import os\ndef render(record):\n    return 'x'\n",
        "import inside": "def render(record):\n    import sys\n    return 'x'\n",
        "from import": "from os import path\ndef render(record):\n    return 'x'\n",
        "open(": "def render(record):\n    return str(open('/etc/passwd'))\n",
        ".read(": "def render(record):\n    return record.read()\n",
        "hx.": "def render(record):\n    return str(hx.field('q', 'a'))\n",
        "__import__": "def render(record):\n    return __import__('os').getcwd()\n",
        "eval": "def render(record):\n    return eval('1')\n",
        "dunder attr": "def render(record):\n    return str(record.__class__)\n",
        "free name": "STATE = {}\ndef render(record):\n    return str(UNKNOWN)\n",
        "no render": "def other(record):\n    return 'x'\n",
        "two params": "def render(record, extra):\n    return 'x'\n",
        "class": "class A:\n    pass\ndef render(record):\n    return 'x'\n",
        "syntax": "def render(record:\n",
        "empty": "  \n",
    }
    for why, code in bad.items():
        assert L2.validate_render_source(code), why
    # no rule on the top level -- a call, a loop, a decorator, a non-literal default are fine (the module still loads under the render time limit)
    relaxed = {
        "top-level call": "TABLE = dict()\ndef render(record):\n    return 'x'\n",
        "decorator": "def deco(f):\n    return f\n@deco\ndef render(record):\n    return 'x'\n",
        "non-literal default": "def helper(x=len('ab')):\n    return x\ndef render(record):\n    return 'x'\n",
        "top-level loop": "for i in range(3):\n    pass\ndef render(record):\n    return 'x'\n",
        "comprehension": "NAMES = [str(i) for i in range(3)]\ndef render(record):\n    return ','.join(NAMES)\n",
    }
    for why, code in relaxed.items():
        assert L2.validate_render_source(code) is None, why
    assert "'os'" in L2.validate_render_source(bad["import os"]) or "os" in L2.validate_render_source(bad["import os"])
    assert "open" in L2.validate_render_source(bad["open("]) and "hx" in L2.validate_render_source(bad["hx."])


def test_apply_time_validation_has_no_top_level_rule_but_keeps_the_load_time_limit(tmp_path, monkeypatch):
    """a call, a comprehension, a loop, a decorator, a class, a non-literal default argument at module level are accepted at apply time; a module that
    never finishes loading is refused cleanly by the load time limit (the same validator the design check uses)."""
    from cotap.tools import runtime as TR

    store = _store(tmp_path)
    ok = {
        "top-level call": 'DESCRIPTION = "d"\nTABLE = dict(a=1)\ndef compute(qid):\n    return {"n": TABLE["a"]}\n',
        "comprehension": 'DESCRIPTION = "d"\nSQ = [i * i for i in range(4)]\ndef compute(qid):\n    return {"n": sum(SQ)}\n',
        "finite loop": 'DESCRIPTION = "d"\nTOTAL = 0\nfor i in range(5):\n    TOTAL += i\ndef compute(qid):\n    return {"n": TOTAL}\n',
        "decorator + class": 'DESCRIPTION = "d"\ndef deco(f):\n    return f\nclass K:\n    v = 3\n@deco\ndef compute(qid):\n    return {"n": K.v}\n',
        "non-literal default": 'DESCRIPTION = "d"\ndef compute(qid, k=int("3"), m=[1, 2]):\n    return {"n": k + len(m)}\n',
        "description in an if": 'if True:\n    DESCRIPTION = "d"\ndef compute(qid):\n    return {}\n',
        "600-character description": 'DESCRIPTION = "' + "x" * 600 + '"\ndef compute(qid):\n    return {}\n',
    }
    for why, code in ok.items():
        assert L2.validate_tool_source(code) is None, why
        assert _gen(store, code=code, step=7).ok, why
    monkeypatch.setattr(TR, "LOAD_LIMIT_S", 0.3)
    t0 = time.time()
    loop = 'DESCRIPTION = "d"\nwhile True:\n    pass\ndef compute(qid):\n    return {}\n'
    err = L2.validate_tool_source(loop)
    assert err and "ToolTimeout" in err and "0.3" in err and time.time() - t0 < 5
    r = _gen(store, code=loop, step=8)
    assert not r.ok and "ToolTimeout" in r.error and not r.version.exists()                  # refused, no stray version directory
    monkeypatch.setattr(TR, "RENDER_LIMIT_S", 0.3)
    err = L2.validate_render_source("while True:\n    pass\ndef render(record):\n    return 'x'\n")
    assert err and "ToolTimeout" in err
    # the other rules stay
    assert L2.validate_tool_source('DESCRIPTION = "' + "x" * 601 + '"\ndef compute(qid):\n    return {}\n')
    assert L2.validate_tool_source('import os\nDESCRIPTION = "d"\ndef compute(qid):\n    return {}\n')
    assert L2.validate_tool_source('DESCRIPTION = "d"\nX = open("f")\ndef compute(qid):\n    return {}\n')


def test_render_action_files_view_diff_and_rejections(tmp_path):
    store = _store(tmp_path)
    a = {"kind": "render", "tool": "cfp_glaucoma_workup", "target": "T7 CFP", "types": ["T7 CFP"], "code": GOOD_RENDER}
    c = L2.build_candidate(store, store.current(), a)
    assert c.ok and c.action["kind"] == "render" and c.action["types"] == ["T7 CFP"]
    d = c.version / "atomic_render"
    assert (d / "cfp_glaucoma_workup.py").read_text() == GOOD_RENDER and json.loads((d / "cfp_glaucoma_workup.json").read_text()) == {"tool": "cfp_glaucoma_workup", "types": ["T7 CFP"]}
    assert L2.view(c.version)["render_overrides"]["cfp_glaucoma_workup"]["types"] == ["T7 CFP"]
    assert L2.diff(store.current(), c.version)["render_changed"] == ["cfp_glaucoma_workup"] and L2.diff(store.current(), store.current())["render_changed"] == []
    # one render per tool: a new action replaces the earlier code and types
    c2 = L2.build_candidate(store, c.version, dict(a, types=["T2 CFP", "T7 CFP"], code=GOOD_RENDER + "# v2\n"))
    assert L2.render_overrides(c2.version)["cfp_glaucoma_workup"]["types"] == ["T2 CFP", "T7 CFP"]
    assert (c.version / "atomic_render" / "cfp_glaucoma_workup.py").read_text() == GOOD_RENDER                        # the base version is untouched
    for why, bad in {"target not in types": dict(a, target="T2 CFP"), "wrong modality": dict(a, types=["T7 OCT"], target="T7 OCT"), "no types": dict(a, types=[]),
                     "bad code": dict(a, code="import os\ndef render(record):\n    return 'x'\n"), "unknown tool": dict(a, tool="cfp_nope"),
                     "no target": {k: v for k, v in a.items() if k != "target"}}.items():
        assert not L2.build_candidate(store, store.current(), bad).ok, why
    g = _gen(store)                                                                                                  # a generated tool has no raw record to render
    assert not L2.build_candidate(store, g.version, dict(a, tool=g.action["name"], types=["T4 CFP"], target="T4 CFP")).ok
    assert sorted(p.name for p in store.versions.iterdir()) == ["v0000", "v0001", "v0002", "v0003"]


def test_a_render_merges_per_type(tmp_path):
    """a render on a NEW type keeps the tool's override on its other types; a render of a type replaces that type's entry only"""
    store = _store(tmp_path)
    tool = "cfp_glaucoma_workup"
    codeA, codeB, codeC = GOOD_RENDER + "# A\n", GOOD_RENDER + "# B\n", GOOD_RENDER + "# C\n"
    act = lambda code, types, target: {"kind": "render", "tool": tool, "target": target, "types": types, "code": code}      # noqa: E731
    c1 = L2.build_candidate(store, store.current(), act(codeA, ["T7 CFP"], "T7 CFP"))
    c2 = L2.build_candidate(store, c1.version, act(codeB, ["T2 CFP"], "T2 CFP"))
    assert c1.ok and c2.ok
    d = c2.version / "atomic_render"
    assert sorted(p.name for p in d.iterdir()) == [f"{tool}.json", f"{tool}.py", f"{tool}__1.json", f"{tool}__1.py"]
    g = TR.load_atomic_render(str(c2.version))[tool]
    assert g.types == {"T7 CFP", "T2 CFP"} and g.for_type("T7 CFP").source.strip().endswith("# A") and g.for_type("T2 CFP").source.strip().endswith("# B") and g.for_type("T1 CFP") is None
    assert L2.render_overrides(c2.version)[tool]["types"] == ["T2 CFP", "T7 CFP"] and L2.diff(c1.version, c2.version)["render_changed"] == [tool]
    # the same type again replaces only that type's entry; a render that covers both types removes the older entries
    c3 = L2.build_candidate(store, c2.version, act(codeC, ["T7 CFP"], "T7 CFP"))
    g3 = TR.load_atomic_render(str(c3.version))[tool]
    assert g3.for_type("T7 CFP").source.strip().endswith("# C") and g3.for_type("T2 CFP").source.strip().endswith("# B")
    c4 = L2.build_candidate(store, c3.version, act(codeA, ["T2 CFP", "T7 CFP"], "T7 CFP"))
    assert sorted(p.name for p in (c4.version / "atomic_render").iterdir()) == [f"{tool}.json", f"{tool}.py"] and TR.load_atomic_render(str(c4.version))[tool].types == {"T2 CFP", "T7 CFP"}
    # the environment hands each question the entry of ITS type
    e7, e2, e1 = _env(c3.version, _q("T7", "CFP")), _env(c3.version, _q("T2", "CFP")), _env(c3.version, _q("T1", "CFP"))
    assert e7.render_over[tool].source.strip().endswith("# C") and e2.render_over[tool].source.strip().endswith("# B") and tool not in e1.render_over

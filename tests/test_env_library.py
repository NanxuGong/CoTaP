"""Unit tests of the tool-library files the environment reads: guideline entries, the library metadata, the declaration files and the tool-name aliases."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cotap.env import agent_env as AE
from cotap.env import guideline as GB
from cotap.env import library_loader as LK

H0 = Path(__file__).resolve().parents[1] / "library" / "H0"


def make_rule(lib, name, modalities, findings, text="Definition: x.\nThresholds: y > 1 [s]."):
    d = Path(lib) / name
    d.mkdir(parents=True)
    (d / "rule.json").write_text(json.dumps({"name": name, "modalities": modalities, "findings": findings, "text": text, "sources": []}))
    return d


def test_the_shipped_initial_library_loads_with_verification():
    rules = GB.load_rules(H0, verify=True)
    assert len(rules) == 43 and "rule_glaucoma_cfp" in rules
    assert set(GB.rules_for(rules, "OCT")) <= set(rules) and all(r.applies("OCT") for r in GB.rules_for(rules, "oct").values())
    meta = json.loads((H0 / LK.LIBRARY_META).read_text())
    assert sorted(meta["rules"]) == meta["rules"] and set(meta["rule_sha256"]) == set(meta["rules"])


def test_lookup_schema_and_output(tmp_path):
    make_rule(tmp_path, "rule_b_cfp", ["CFP"], ["b"])
    make_rule(tmp_path, "rule_a_cfp", ["CFP", "OCT"], ["a"], text="Definition: A.")
    rules = GB.load_rules(tmp_path)
    sch = GB.lookup_schema(rules)
    assert sch["function"]["name"] == GB.GUIDELINE_LOOKUP and sch["function"]["parameters"]["properties"]["name"]["enum"] == ["rule_a_cfp", "rule_b_cfp"]
    assert sch["function"]["description"].endswith("Available: rule_a_cfp, rule_b_cfp.")
    assert rules["rule_a_cfp"].lookup_output() == "Guideline entry rule_a_cfp (a, CFP/OCT):\nDefinition: A."
    assert sorted(GB.rules_for(rules, "OCT")) == ["rule_a_cfp"]


def test_library_meta_hashes_are_verified_on_load(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    make_rule(lib, "rule_x_cfp", ["CFP"], ["x"])
    meta = LK.write_library_meta(lib, version="1")
    assert meta["rules"] == ["rule_x_cfp"] and meta["rule_sha256"]["rule_x_cfp"] == GB.rule_sha256(lib / "rule_x_cfp")
    assert set(GB.load_rules(lib, verify=True)) == {"rule_x_cfp"}
    rj = lib / "rule_x_cfp" / "rule.json"
    d = json.loads(rj.read_text())
    d["text"] += "\nmore"
    rj.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="sha256 differs"):
        GB.load_rules(lib, verify=True)
    GB.load_rules(lib)                                                       # without verification the edit is read as it is
    LK.write_library_meta(lib, version="2", parent="1")
    assert GB.load_rules(lib, verify=True)["rule_x_cfp"].text.endswith("more")


def test_declaration_files(tmp_path):
    lib = tmp_path
    assert AE.load_removed(lib) == set() and AE.load_atomic_scope(lib) == {} and AE.load_tool_descriptions(lib) == {}
    (lib / AE.REMOVED_FILE).write_text(json.dumps({"removed": ["cfp_eyeq"]}))
    (lib / AE.SCOPE_FILE).write_text(json.dumps({"cfp_flair": ["T7 CFP", "T4:cfp", "bad"], "x": []}))
    (lib / AE.DESCRIPTIONS_FILE).write_text(json.dumps({"cfp_efiqa": "new text", "cfp_eyeq": "  "}))
    assert AE.load_removed(lib) == {"cfp_eyeq"}
    assert AE.load_atomic_scope(lib) == {"cfp_flair": {"T7 CFP", "T4 CFP"}}
    assert AE.load_tool_descriptions(lib) == {"cfp_efiqa": "new text"}
    (lib / AE.REMOVED_FILE).write_text(json.dumps({"removed": ["cfp_glaucoma"]}))            # re-read when the file changes
    assert AE.load_removed(lib) == {"cfp_glaucoma"}
    (lib / AE.REMOVED_FILE).write_text("not json")
    assert AE.load_removed(lib) == set()


def test_unknown_tool_names_get_the_closest_names_and_prefix_aliases_resolve():
    shown = ["cfp_eyeq", "cfp_efiqa", "cfp_flair", "gen_T1_CFP_s2", "guideline_lookup", "finalize"]
    assert AE.closest_tools("cfp_eyeqq", shown, 2)[0] == "cfp_eyeq"
    assert AE.resolve_alias("oct_eyeq", shown) == "cfp_eyeq" and AE.resolve_alias("eyeq", shown) == "cfp_eyeq"
    assert AE.resolve_alias("cfp_eyeq", shown) is None                        # already a shown name
    assert AE.resolve_alias("skill_eyeq", shown) is None                      # a skill_ spelling is never resolved
    assert AE.resolve_alias("finalize", ["cfp_eyeq"]) is None and AE.resolve_alias("nothing", shown) is None
    assert AE.alias_key(" Cfp-EyeQ  ") == "cfp_eyeq"


def test_the_library_directory_is_cached_by_its_resolved_path(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    make_rule(a, "rule_a_cfp", ["CFP"], ["a"])
    LK.write_library_meta(a, version="1")
    shutil.copytree(a, b, dirs_exist_ok=True)
    make_rule(b, "rule_b_cfp", ["CFP"], ["b"])
    LK.write_library_meta(b, version="2")
    link = tmp_path / "current"
    link.symlink_to(a)
    assert set(AE.load_rules(str(link))) == {"rule_a_cfp"}
    link.unlink()
    link.symlink_to(b)
    assert set(AE.load_rules(str(link))) == {"rule_a_cfp", "rule_b_cfp"}
    assert AE.load_rules("none") == {} and AE.load_rules(None) == {}

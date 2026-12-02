"""Text renderers of the cached atomic-tool records (CFP 15 / OCT 4 / UWF 3 tools) and the tool descriptions shown to the policy.

A record is an entry of the precomputed tool cache: {status, predictions, confidence, undetermined, summary, error, elapsed_s, ...}.
Every observation line starts with ``- <tool>`` and keeps the ``[undetermined]`` marker of the record.  Standard library only."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Tuple

# Chinese labels of the PDR cascade records (escaped) -> the English words used in the observation text
PDR_REASON_EN = {
    "\u89c6\u76d8\u65b0\u751f\u8840\u7ba1": "NVD",
    "\u89c6\u76d8\u4ee5\u5916\u65b0\u751f\u8840\u7ba1": "NVE",
    "\u73bb\u7483\u4f53\u6216\u89c6\u7f51\u819c\u524d\u51fa\u8840": "vitreous/preretinal hemorrhage",
    "\u7ea4\u7ef4\u8840\u7ba1\u589e\u6b96\u819c": "fibrovascular membrane",
    "\u64ad\u6563\u6027\u6fc0\u5149\u6591": "scatter laser spots",
    "\u7622\u75d5\u5316\u589e\u6b96\u819c": "scarred proliferative membrane",
}
PDR_CATEGORY_EN = {"\u65e0PDR": "no_PDR", "\u975e\u6d3b\u52a8\u6027PDR": "inactive_PDR", "\u6d3b\u52a8\u6027PDR": "active_PDR", "\u65e0\u6cd5\u5224\u65ad": "ungradable"}

CFP_TOOLS: Tuple[str, ...] = (
    "cfp_efiqa", "cfp_eyeq", "cfp_od_detection", "cfp_retsam_segmentation", "cfp_dr_421_assessment",
    "cfp_pdr_cascade", "cfp_dr_workup", "cfp_glaucoma", "cfp_glaucoma_workup", "cfp_clip_ensemble",
    "cfp_clip_multi_disease", "cfp_retizero", "cfp_flair", "cfp_openvocab_zeroshot", "cfp_paired5",
)
OCT_TOOLS: Tuple[str, ...] = ("oct_quality", "oct_fmue_16class", "oct_fluid_segmentation", "oct_layer_segmentation")
UWF_TOOLS: Tuple[str, ...] = ("uwf_multi_disease", "uwf_disease_7class", "uwf_vessel_segmentation")
TOOLS_BY_MODALITY: Dict[str, Tuple[str, ...]] = {"CFP": CFP_TOOLS, "OCT": OCT_TOOLS, "UWF": UWF_TOOLS}

#: what each tool RETURNS (written from the renderer / predictions fields, not from labels)
DESCRIPTIONS: Dict[str, str] = {
    "cfp_efiqa": "Image-quality assessment (EFIQA): Good / Usable / Reject with confidence, usable-area ratio and mean "
                 "degradation.",
    "cfp_eyeq": "Image-quality assessment (EyeQ): Good / Usable / Reject with confidence.",
    "cfp_od_detection": "Optic disc and fovea bounding boxes with confidence.",
    "cfp_retsam_segmentation": "Lesion and vessel segmentation with counts: DR-lesion heads (hemorrhage count and "
                               "area, hard exudates, cotton-wool spots, laser spots, DR-signal confidence, hemorrhage "
                               "etiology), AMD head (drusen, patch hemorrhage), venous tortuosity, myopic atrophy, "
                               "vessel calibres (CRAE / CRVE / AVR).",
    "cfp_dr_421_assessment": "ICDR 4-2-1 helper built on the lesion segmentation: lesion counts, hemorrhages per image "
                             "quadrant, the all-4-quadrant hemorrhage arm, heavy lesion burden, cotton-wool with "
                             "hemorrhage, venous beading and IRMA (not measured), a lesion-based severity proxy, "
                             "eligibility and etiology guard.",
    "cfp_pdr_cascade": "Proliferative-DR classifier: category (no / inactive / active PDR, ungradable) with "
                       "probabilities and per-sign scores (NVD, NVE, vitreous/preretinal hemorrhage, fibrovascular "
                       "membrane, scatter laser spots, scarred membrane).",
    "cfp_dr_workup": "PDR reporting check: PDR category after a confound guard (mimics such as vein occlusion), "
                     "detected PDR signs, whether PDR is reportable, and the CVL-CLIP disease top-3.",
    "cfp_glaucoma": "Referable-glaucoma classifier (JustRAIGS-style): referable-glaucoma probability and ten optic "
                    "disc / RNFL sign scores (rim notch, RNFL defects, disc haemorrhage, large cup, laminar dots, "
                    "bayonet vessels, nasal RNFL).",
    "cfp_glaucoma_workup": "Glaucoma work-up: whether the optic disc was localised, a segmentation-based vertical "
                           "cup-to-disc ratio, the referable-glaucoma probability and the predicted disc / RNFL signs.",
    "cfp_clip_ensemble": "Fused disease top-3 of three zero-shot fundus CLIP models (CVL, RetiZero, FLAIR) with their "
                         "agreement level and each model's top-1.",
    "cfp_clip_multi_disease": "Disease top-3 from the CVL fundus CLIP model.",
    "cfp_retizero": "Disease top-3 from the RetiZero zero-shot fundus model (broad disease vocabulary).",
    "cfp_flair": "Disease / finding top-3 from the FLAIR fundus CLIP model (fine-grained vocabulary incl. DR "
                 "severity and AMD stages).",
    "cfp_openvocab_zeroshot": "Disease top-3 from an open-vocabulary zero-shot classifier over a broad disease space.",
    "cfp_paired5": "5-class fundus classifier (Normal / DR / RVO / AMD / CSC) top-3.",
    "oct_quality": "OCT B-scan quality: high / low with probability and whether the scan is usable.",
    "oct_fmue_16class": "OCT B-scan classifier over 16 macular conditions (normal, ERM, dry / neovascular AMD, PCV, "
                        "DME, DR without edema, macular hole, CSC, RVO and others): top-3 with an evidential "
                        "uncertainty.",
    "oct_fluid_segmentation": "OCT fluid segmentation: whether intraretinal fluid (IRF), subretinal fluid (SRF) or "
                              "pigment-epithelial detachment (PED) is present and each one's area ratio.",
    "oct_layer_segmentation": "OCT retinal-layer segmentation: mean thickness (pixels) of each layer band from ILM to "
                              "RPE.",
    "uwf_multi_disease": "Ultra-widefield multi-label screen: probabilities for macular hole, retinitis pigmentosa, "
                         "AMD, vein occlusion, retinal detachment, glaucoma, DR and any retinal disease.",
    "uwf_disease_7class": "Ultra-widefield 7-class classifier (healthy, DR, AMD, pathologic myopia, RVO, uveitis, "
                          "retinal detachment) top-3.",
    "uwf_vessel_segmentation": "Ultra-widefield vessel segmentation: vessel area as a share of the field of view.",
}


def _f(x: Any, nd: int = 2) -> str:
    """Compact number: ints stay ints, floats get ``nd`` decimals, None -> 'na'."""
    if x is None:
        return "na"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if math.isnan(x):
            return "na"
        if abs(x) >= 100:
            return str(int(round(x)))
        return f"{x:.{nd}f}"
    return str(x)


def _yn(x: Any) -> str:
    if x is None:
        return "na"
    return "yes" if bool(x) else "no"



def _top3(items: Any, label_key: str = "label_en") -> str:
    out = []
    for e in (items or [])[:3]:
        if not isinstance(e, Mapping):
            continue
        lab = e.get(label_key) or e.get("label_en") or e.get("label") or "?"
        out.append(f"{lab} {_f(e.get('probability'))}")
    return ", ".join(out) if out else "na"


def _r_quality(e: Mapping[str, Any], tool: str) -> str:
    p = e.get("predictions") or {}
    s = f"quality={p.get('quality', 'na')} conf={_f(e.get('confidence'))}"
    if tool == "cfp_efiqa":
        s += (f" usable_area_ratio={_f(p.get('usable_area_ratio'))}"
              f" mean_degradation={_f(p.get('mean_degradation'))}")
    return s


def _r_retsam(e: Mapping[str, Any]) -> str:
    h = e.get("llm_headline") or {}
    s = h.get("diabetic_retinopathy_signs") or {}
    amd = h.get("amd_signs") or {}
    o = h.get("other_findings") or {}
    v = h.get("vessels") or {}
    et = (h.get("hemorrhage_etiology") or {}).get("status", "na")
    if not s:
        return str(e.get("summary") or "(no lesion quantification)")
    parts = [
        f"DR-lesion heads: hemorrhage n={_f(s.get('hemorrhage_count'))} area={_f(s.get('hemorrhage_area_px'))}px",
        f"hard exudate n={_f(s.get('exudate_count'))}",
        f"cotton-wool n={_f(s.get('cotton_wool_count'))}",
        f"laser_spot n={_f(s.get('laser_spot_count'))}",
        f"dr_signal_confidence={s.get('dr_signal_confidence', 'na')}",
        f"hemorrhage_etiology={et}",
        f"| AMD head: drusen n={_f(amd.get('drusen_count'))} patch_hemorrhage n={_f(amd.get('patch_hemorrhage_count'))}",
        f"| venous_tortuosity segments={_f(o.get('venous_tortuosity_count'))} (tortuosity, not beading)",
    ]
    myo = []
    if o.get("myopia_diffuse_atrophy_present"):
        myo.append("diffuse")
    if (o.get("myopia_patchy_atrophy_count") or 0) > 0:
        myo.append(f"patchy n={o.get('myopia_patchy_atrophy_count')}")
    if myo:
        parts.append("myopic atrophy: " + " ".join(myo))
    if v:
        parts.append(f"| vessels CRAE={_f(v.get('CRAE_px'), 1)}px CRVE={_f(v.get('CRVE_px'), 1)}px AVR={_f(v.get('AVR'))}")
    return "; ".join(parts).replace("; |", " |")


_Q_ABBR = (("superior_left", "SL"), ("superior_right", "SR"), ("inferior_left", "IL"), ("inferior_right", "IR"))


def _r_421(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    hq = p.get("hemorrhage_quadrants") or {}
    cq = hq.get("count_by_quadrant") or {}
    aq = hq.get("area_px_by_quadrant") or {}
    parts = [f"hemorrhage n={_f(p.get('hemorrhage_count'))} area={_f(p.get('hemorrhage_area_px'))}px, "
             f"exudate n={_f(p.get('exudate_count'))}, cotton-wool n={_f(p.get('cotton_wool_spot_count'))}, "
             f"laser_spot n={_f(p.get('laser_spot_count'))}"]
    if cq:
        parts.append("hemorrhages per image quadrant SL/SR/IL/IR: count="
                     + "/".join(_f(cq.get(k)) for k, _ in _Q_ABBR)
                     + " area_px=" + "/".join(_f(aq.get(k)) for k, _ in _Q_ABBR))
    parts.append("4-2-1 hemorrhage arm: strict(>=20 in all 4)=" + _yn(p.get("rule_4_hemorrhage_all_quadrants_strict"))
                 + " loose=" + _yn(p.get("rule_4_hemorrhage_all_quadrants_loose_proxy"))
                 + " area_weighted=" + _yn(p.get("rule_4_hemorrhage_area_weighted_proxy")))
    parts.append(f"heavy_lesion_burden={_yn(p.get('heavy_lesion_burden_proxy'))} "
                 f"cws_with_hemorrhage={_yn(p.get('cws_with_hemorrhage_proxy'))}")
    parts.append(f"venous_beading={p.get('rule_2_venous_beading', 'na')} IRMA={p.get('rule_1_irma', 'na')}")
    parts.append(f"severity_proxy={_f(p.get('severity_proxy'))} ({p.get('severity_label', 'na')}) conf={_f(e.get('confidence'))}")
    guard = (p.get("etiology_guard") or {}).get("status", "na")
    parts.append(f"eligible_for_dr_grading={_yn(p.get('eligible_for_dr_grading'))} etiology_guard={guard}")
    un = p.get("unadjusted_proxy_before_etiology_guard") or {}
    if un and un.get("severity_proxy") != p.get("severity_proxy"):
        parts.append(f"severity_proxy before etiology guard={_f(un.get('severity_proxy'))}")
    return "; ".join(parts)


def _reasons(items: Any) -> str:
    out = []
    for r in items or []:
        if not isinstance(r, Mapping):
            continue
        name = PDR_REASON_EN.get(r.get("name"), r.get("name"))
        out.append(f"{name} {_f(r.get('score'))}{'*' if r.get('predicted') else ''}")
    return ", ".join(out) if out else "none"


def _r_pdr(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    cat = p.get("category_en") or PDR_CATEGORY_EN.get(p.get("category"), p.get("category"))
    pr = p.get("probabilities_en") or {}
    head = p.get("by_head") or {}
    s = (f"category={cat} conf={_f(e.get('confidence'))} "
         f"(P no/inactive/active/ungradable={_f(pr.get('no_PDR'))}/{_f(pr.get('inactive_PDR'))}/"
         f"{_f(pr.get('active_PDR'))}/{_f(pr.get('ungradable'))})")
    if head:
        s += f"; active-head reasons: {_reasons(head.get('active'))}; inactive-head reasons: {_reasons(head.get('inactive'))}"
    else:
        s += f"; reasons: {_reasons(p.get('active_reasons'))}"
    s += f" (* = tool flag); mixed_pattern={_yn(p.get('mixed_pattern'))}"
    return s


def _r_workup(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    cat = PDR_CATEGORY_EN.get(p.get("pdr_category"), p.get("pdr_category"))
    signs = [PDR_REASON_EN.get(x, x) for x in (p.get("pdr_signs") or [])]
    s = (f"pdr_category={cat} signs=[{', '.join(signs)}]; "
         f"pdr_eligible_for_reporting={_yn(p.get('pdr_eligible_for_reporting'))} "
         f"do_not_report_as_pdr={_yn(p.get('do_not_report_as_pdr'))}")
    conf_by = p.get("pdr_confounded_by") or []
    if conf_by:
        s += ("; pdr_confounded_by=" + ", ".join(f"{c.get('label')} {_f(c.get('probability'))}" for c in conf_by
                                                 if isinstance(c, Mapping))
              + f" (confound severity {p.get('pdr_confound_severity', 'na')})")
    raw = p.get("raw_pdr_category_before_confound_guard")
    if raw:
        s += f"; raw cascade category before guard={PDR_CATEGORY_EN.get(raw, raw)}"
    s += f"; CVL-CLIP top3: {_top3(p.get('clip_top3'))}"
    return s




def _r_ensemble(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    per = p.get("per_tool_top3") or {}
    names = {"cfp_clip_multi_disease": "CVL", "cfp_retizero": "RetiZero", "cfp_flair": "FLAIR"}
    s = f"fused top3: {_top3(p.get('fused_top3'))}; agreement={p.get('agreement_level', 'na')}"
    tops = []
    for k, lst in per.items():
        if lst and isinstance(lst[0], Mapping):
            tops.append(f"{names.get(k, k)} {lst[0].get('label_en')} {_f(lst[0].get('probability'))}")
    if tops:
        s += "; per-model top1: " + ", ".join(tops)
    return s


def _r_od(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    best = p.get("best") or {}
    parts = []
    for lab in ("OD", "Fovea"):
        b = best.get(lab) or {}
        if b.get("xywh"):
            x, y, w, h = b["xywh"]
            parts.append(f"{lab} box center=({_f(x + w / 2, 0)},{_f(y + h / 2, 0)}) size={_f(w, 0)}x{_f(h, 0)}px conf={_f(b.get('confidence'))}")
        else:
            parts.append(f"{lab}=not found")
    return "; ".join(parts)


def _r_generic(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    for key in ("top_3", "top3", "top5"):
        if isinstance(p.get(key), list):
            return f"top3: {_top3(p.get(key), 'label_en')}"
    if isinstance(p.get("ranked"), list):
        return f"top3: {_top3(p.get('ranked'), 'label')}"
    return str(e.get("summary") or "(no summary)")



def _pct(x: Any) -> str:
    try:
        return f"{100 * float(x):.1f}%"
    except (TypeError, ValueError):
        return "na"


def _r_glaucoma(p: Mapping[str, Any], signs_key: str) -> str:
    prob = p.get("referable_glaucoma_probability")
    ref = p.get("referable_glaucoma")
    signs = p.get(signs_key) or {}
    pred = [v.get("description", k) for k, v in signs.items() if isinstance(v, Mapping) and v.get("predicted")]
    top = sorted(((float(v.get("probability") or 0.0), v.get("description", k)) for k, v in signs.items()
                  if isinstance(v, Mapping)), reverse=True)[:3]
    s = (f"referable_glaucoma={_yn(ref)} p={_f(prob, 3)}; predicted disc/RNFL signs: "
         f"[{', '.join(pred) if pred else 'none'}]")
    if top:
        s += "; highest sign scores: " + ", ".join(f"{d} {_f(pv)}" for pv, d in top)
    return s


def _r_glaucoma_workup(p: Mapping[str, Any]) -> str:
    s = (f"optic_disc_localised={_yn(p.get('optic_disc_localised'))} (conf {_f(p.get('od_confidence'))}); "
         f"vertical cup-to-disc ratio (segmentation)={_f(p.get('morphology_vCDR'))}; ")
    return s + _r_glaucoma(p, "aux_signs")


def _r_oct_quality(e: Mapping[str, Any]) -> str:
    p = e.get("predictions") or {}
    probs = p.get("probabilities") or {}
    q = p.get("quality", "na")
    return f"quality={q} (p={_f(probs.get(q, e.get('confidence')))}) usable={_yn(p.get('is_usable'))}"


def _r_fmue(p: Mapping[str, Any]) -> str:
    top = p.get("top_3") or []
    items = [f"{t.get('label')} ({t.get('description')}) {_f(t.get('probability'))}" for t in top if isinstance(t, Mapping)]
    s = "top3: " + (", ".join(items) if items else "na")
    if p.get("evidential_uncertainty") is not None:
        s += f"; evidential uncertainty {_f(p.get('evidential_uncertainty'))}"
    return s


def _r_fluid(p: Mapping[str, Any]) -> str:
    ar = p.get("area_ratios") or {}
    parts = [f"{k} {_f(ar.get(k), 4)}" for k in ("IRF", "SRF", "PED") if k in ar]
    pos = p.get("positive_classes") or []
    return (f"fluid_present={_yn(p.get('fluid_present'))} positive=[{', '.join(pos) if pos else 'none'}]; "
            f"area ratio {' '.join(parts)} (total {_f(p.get('total_fluid_ratio'), 4)})")


def _r_layers(p: Mapping[str, Any]) -> str:
    th = p.get("mean_column_thickness_px") or {}
    size = p.get("input_size_px")
    parts = [f"{k} {_f(v, 1)}" for k, v in th.items()]
    s = "mean layer thickness (px" + (f", {size[0]}x{size[1]} scan" if isinstance(size, list) and len(size) == 2 else "")
    return s + "): " + (", ".join(parts) if parts else "na")


def _r_uwf_multi(p: Mapping[str, Any]) -> str:
    per = p.get("per_label") or {}
    parts = []
    for k, v in per.items():
        if not isinstance(v, Mapping):
            continue
        name = "any retinal disease" if k == "any_retina_disease" else k
        parts.append(f"{name} {_f(v.get('probability'))}{'*' if v.get('predicted') else ''}")
    return "probabilities (* = tool flag): " + (", ".join(parts) if parts else "na")


def _r_uwf7(p: Mapping[str, Any]) -> str:
    top = p.get("top_3") or []
    items = [f"{t.get('label')} ({t.get('description')}) {_f(t.get('probability'))}" for t in top if isinstance(t, Mapping)]
    return "top3: " + (", ".join(items) if items else "na")


def _r_vessel(p: Mapping[str, Any]) -> str:
    return f"vessel area = {_pct(p.get('vessel_ratio'))} of the field of view"


def render_atomic(tool: str, entry: Mapping[str, Any]) -> str:
    """One observation line for a cache record: a failed or empty record is reported as "no result"."""
    if entry.get("status") != "ok":
        err = str(entry.get("error") or "no result")[:160]
        return f"- {tool}: no result for this image ({err})"
    p = entry.get("predictions") or {}
    if tool in ("cfp_efiqa", "cfp_eyeq"):
        body = _r_quality(entry, tool)
    elif tool == "cfp_retsam_segmentation":
        body = _r_retsam(entry)
    elif tool == "cfp_dr_421_assessment":
        body = _r_421(entry)
    elif tool == "cfp_pdr_cascade":
        body = _r_pdr(entry)
    elif tool == "cfp_dr_workup":
        body = _r_workup(entry)
    elif tool == "cfp_clip_ensemble":
        body = _r_ensemble(entry)
    elif tool == "cfp_od_detection":
        body = _r_od(entry)
    elif tool == "cfp_glaucoma":
        body = _r_glaucoma(p, "auxiliary_signs")
    elif tool == "cfp_glaucoma_workup":
        body = _r_glaucoma_workup(p)
    elif tool == "oct_quality":
        body = _r_oct_quality(entry)
    elif tool == "oct_fmue_16class":
        body = _r_fmue(p)
    elif tool == "oct_fluid_segmentation":
        body = _r_fluid(p)
    elif tool == "oct_layer_segmentation":
        body = _r_layers(p)
    elif tool == "uwf_multi_disease":
        body = _r_uwf_multi(p)
    elif tool == "uwf_disease_7class":
        body = _r_uwf7(p)
    elif tool == "uwf_vessel_segmentation":
        body = _r_vessel(p)
    else:  # the generic CLIP-style tools (FLAIR, RetiZero, CVL, open vocabulary, 5-class): top-3 or the record's summary
        body = _r_generic(entry)
    tag = " [undetermined]" if entry.get("undetermined") is True else ""
    return f"- {tool}{tag}: {body}"


def elapsed(entry: Mapping[str, Any]) -> float:
    """Seconds the tool took when the record was computed (0 when missing)."""
    try:
        v = float(entry.get("elapsed_s") or 0.0)
        return 0.0 if math.isnan(v) else v
    except (TypeError, ValueError):
        return 0.0


__all__ = ["CFP_TOOLS", "OCT_TOOLS", "UWF_TOOLS", "TOOLS_BY_MODALITY", "DESCRIPTIONS", "render_atomic", "elapsed"]

"""Question generator for the pool rows: task families T1-T6, isomorphic to the benchmark questions but not copied from them.

    generate(row, family, rng, style=None, correct_pos=None) -> question dict
    answer_class(row, family)                                 -> label used to balance the answer classes
    load_rows(split, pool_path)                               -> pool rows of one split as plain dicts

``row`` is one record of the pool table (labels may be a JSON string).  A question dict has the fields qid, image_id, path, family, style, bucket, prompt, options, gt_letters,
gt_text, multi, reward_type, ordinal (per-option ordinal value, or None; T4 / T5) and meta (label origin and the distractors, random and confusable).  Per-source option
vocabularies and option counts follow the benchmark; phrasing tables for the JSIEC, DR-grade and ADAM styles; distractors are true negatives only (classes annotated negative
for the image; for single-label datasets the other classes excluding finding-level associations), half random and half from the confusable-pair table; the options are shuffled and
the position of the correct letter can be fixed through ``correct_pos``.  The vocabulary lists are in ``question_vocab.json``.
"""
from __future__ import annotations

import collections
import json
import os
import re

from cotap.utils import POOL

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB = json.load(open(os.path.join(HERE, "question_vocab.json")))
L = "ABCDEFGH"
HEAD_SINGLE = "Please choose the most suitable option based on the image and the question. Answer with the option's letter directly."
HEAD_MULTI = ("Please choose all the suitable options based on the image and the question. Answer with the option's letter directly. "
              "Please separate the answers with commas if needed.")
FAMILY_REWARD = {"T1": "single", "T2": "single", "T3": "multi", "T4": "ordinal", "T5": "ordinal", "T6": "single"}
BUCKET_FAMILIES = {"A1": ["T1", "T3"], "A2": ["T1", "T3"], "A3": ["T1", "T2", "T6"], "B1": ["T1", "T2"], "B2": ["T1", "T2"],
                   "B3": ["T1", "T2", "T5"], "B4": ["T1", "T2"], "C": ["T1", "T3"], "D": ["T4"], "D2": ["T4"], "E": [], "F": ["T6"]}
SRC_OF = {"A1": "RFMiD", "A2": "OIA-ODIR", "A3": "JSIEC", "B1": "UCSD", "B2": "NEH", "B3": "OCTDL", "B4": "OCTID", "C": "TOP"}
FB4B = VOCAB["funbench"]["L4b"]["per_source"]
DR5 = ["No any diabetic retinopathy", "Mild nonproliferative diabetic retinopathy", "Moderate nonproliferative diabetic retinopathy",
       "Severe nonproliferative diabetic retinopathy", "Proliferative diabetic retinopathy"]
AMD4 = ["No any age-related macular degeneration", "Early age-related macular degeneration", "Intermediate age-related macular degeneration",
        "Late age-related macular degeneration"]
DR_OMNI = {"eyepacs": ["No diabetic retinopathy.", "Mild diabetic retinopathy.", "Moderate diabetic retinopathy.", "Severe diabetic retinopathy.",
                       "Proliferative diabetic retinopathy."],
           "aptos": ["No Diabetic Retinopathy", "Mild Diabetic Retinopathy", "Moderate Diabetic Retinopathy", "Severe Diabetic Retinopathy",
                     "Proliferative Diabetic Retinopathy"]}
ADAM_AMD, ADAM_NORMAL = "Age-related Macular degeneration (AMD).", "There are no specific abnormalities observed in this image."
ADAM_NONSENSE = [p for p in VOCAB["omni"]["ADAM"]["distractor_phrases"] if p.startswith("The abnormality shown")]
# ADAM-style eye-disease distractors -> canonical class that must be annotated NEGATIVE for the image
ADAM_EYE = {"Glaucoma": "Glaucoma", "Diabetic retinopathy": "Diabetic retinopathy", "Retinal detachment": "Retinal detachment",
            "Retinitis pigmentosa": "Retinitis pigmentosa", "Cataracts": "Cataract"}
_BAD = re.compile(r"(negative|positive|confirmed|identified|found|diagnosed|detected|evident|case|\.$)", re.I)
GENERIC = sorted({p for p in VOCAB["omni"]["generic_nonfundus_distractors"] if not _BAD.search(p)})
# JSIEC class -> Omni answer phrase (Omni folder phrases; classes absent from Omni get the same naming style)
JSIEC_FOLDER_PHRASE = dict(VOCAB["omni"]["JSIEC_folder_phrase"])
JSIEC_FOLDER_PHRASE.update({"0.3.DR1": "Diabetic retinopathy level 1", "10.0.Possible glaucoma": "Possible glaucoma", "10.1.Optic atrophy": "Optic atrophy"})
JSIEC_CLASS_PHRASE = {"No abnormality": "Normal", "Tessellated fundus": "Tessellated fundus", "Large optic cup": "Large optic cup",
                      "Diabetic retinopathy": "Diabetic retinopathy", "Possible glaucoma": "Possible glaucoma", "Optic atrophy": "Optic atrophy",
                      "Hypertensive retinopathy": "Severe hypertensive retinopathy", "Disc swelling and elevation": "Disc swelling and elevation",
                      "Dragged disc": "Dragged disc", "Congenital disc abnormality": "Congenital disc abnormality",
                      "Retinitis pigmentosa": "Retinitis pigmentosa", "Bietti crystalline dystrophy": "Bietti crystalline dystrophy",
                      "Peripheral retinal degeneration and break": "Peripheral retinal degeneration and break",
                      "Myelinated nerve fiber": "Myelinated nerve fiber", "Vitreous particles": "Vitreous particles", "Fundus neoplasm": "Fundus neoplasm",
                      "Retinal vein occlusion": "Retinal vein occlusion", "Massive hard exudates": "Massive hard exudates",
                      "Yellow-white spots flecks": "Yellow-white spots-flecks", "Cotton wool spots": "Cotton-wool spots",
                      "Vessel tortuosity": "Vessel tortuosity", "Chorioretinal atrophy coloboma": "Chorioretinal atrophy-coloboma",
                      "Preretinal hemorrhage": "Preretinal hemorrhage", "Fibrosis": "Fibrosis", "Laser Spots": "Laser spots",
                      "Silicon oil in eye": "Silicon oil in the eye", "Blur fundus": "Blur fundus", "Retinal artery occlusion": "Retinal artery occlusion",
                      "Retinal detachment": "Rhegmatogenous retinal detachment", "Central serous chorioretinopathy": "Central serous chorioretinopathy (CSC)",
                      "Vogt-Koyanagi-Harada disease": "VKH disease", "Maculopathy": "Maculopathy", "Epiretinal membrane": "Epiretinal membrane",
                      "Macular hole": "Macular hole", "Pathological myopia": "Pathological myopia"}
# finding-level associations in the single-label JSIEC vocabulary: never used as each other's distractor (not guaranteed negative)
_ASSOC_PAIRS = [("Diabetic retinopathy", x) for x in ["Massive hard exudates", "Cotton wool spots", "Preretinal hemorrhage", "Fibrosis", "Laser Spots",
                                                       "Blur fundus", "Maculopathy", "Vitreous particles"]] + \
    [("Retinal vein occlusion", x) for x in ["Laser Spots", "Cotton wool spots", "Preretinal hemorrhage", "Fibrosis", "Vessel tortuosity",
                                             "Massive hard exudates", "Maculopathy"]] + \
    [("Hypertensive retinopathy", x) for x in ["Cotton wool spots", "Vessel tortuosity", "Massive hard exudates", "Disc swelling and elevation",
                                               "Maculopathy", "Diabetic retinopathy", "Retinal vein occlusion"]] + \
    [("Large optic cup", "Possible glaucoma"), ("Large optic cup", "Optic atrophy"), ("Possible glaucoma", "Optic atrophy"),
     ("Pathological myopia", "Tessellated fundus"), ("Pathological myopia", "Chorioretinal atrophy coloboma"), ("Pathological myopia", "Maculopathy"),
     ("Pathological myopia", "Peripheral retinal degeneration and break"), ("Pathological myopia", "Retinal detachment"),
     ("Pathological myopia", "Macular hole"), ("Retinal detachment", "Peripheral retinal degeneration and break"),
     ("Retinal detachment", "Silicon oil in eye"), ("Retinal detachment", "Fibrosis"), ("Silicon oil in eye", "Fibrosis"),
     ("Maculopathy", "Epiretinal membrane"), ("Maculopathy", "Macular hole"), ("Maculopathy", "Yellow-white spots flecks"),
     ("Maculopathy", "Central serous chorioretinopathy"), ("Maculopathy", "Vogt-Koyanagi-Harada disease"), ("Maculopathy", "Massive hard exudates"),
     ("Vogt-Koyanagi-Harada disease", "Disc swelling and elevation"), ("Vogt-Koyanagi-Harada disease", "Retinal detachment"),
     ("Blur fundus", "Vitreous particles"), ("Blur fundus", "Preretinal hemorrhage"), ("Epiretinal membrane", "Macular hole"),
     ("Fundus neoplasm", "Retinal detachment"), ("Retinitis pigmentosa", "Maculopathy"), ("Retinitis pigmentosa", "Optic atrophy"),
     ("Bietti crystalline dystrophy", "Yellow-white spots flecks"), ("Laser Spots", "Fibrosis"), ("Laser Spots", "Preretinal hemorrhage"),
     ("Congenital disc abnormality", "Myelinated nerve fiber"), ("Congenital disc abnormality", "Dragged disc"),
     ("Dragged disc", "Retinal detachment"), ("Tessellated fundus", "Chorioretinal atrophy coloboma")]
ASSOC = collections.defaultdict(set)
for a, b in _ASSOC_PAIRS: ASSOC[a].add(b); ASSOC[b].add(a)
# confusable (look-alike, mutually exclusive by label) pairs per vocabulary — used for the "confusable" half of distractors
_CONF = {
    "JSIEC": [("Diabetic retinopathy", "Hypertensive retinopathy"), ("Diabetic retinopathy", "Retinal vein occlusion"),
              ("Retinal vein occlusion", "Retinal artery occlusion"), ("Retinitis pigmentosa", "Bietti crystalline dystrophy"),
              ("Retinitis pigmentosa", "Pathological myopia"), ("Central serous chorioretinopathy", "Vogt-Koyanagi-Harada disease"),
              ("Central serous chorioretinopathy", "Macular hole"), ("Disc swelling and elevation", "Optic atrophy"),
              ("Disc swelling and elevation", "Myelinated nerve fiber"), ("Large optic cup", "Congenital disc abnormality"),
              ("Possible glaucoma", "Myelinated nerve fiber"), ("Tessellated fundus", "No abnormality"), ("Blur fundus", "No abnormality"),
              ("Macular hole", "Epiretinal membrane"), ("Fundus neoplasm", "Chorioretinal atrophy coloboma"), ("Retinal detachment", "Retinitis pigmentosa"),
              ("Yellow-white spots flecks", "Massive hard exudates"), ("Cotton wool spots", "Massive hard exudates"),
              ("Vitreous particles", "Preretinal hemorrhage"), ("Laser Spots", "Chorioretinal atrophy coloboma"), ("Dragged disc", "Myelinated nerve fiber")],
    "UCSD": [("Choroidal neovascularization", "Drusen"), ("Choroidal neovascularization", "Diabetic macular edema"), ("Drusen", "No abnormality"),
             ("Diabetic macular edema", "No abnormality")],
    "NEH": [("Choroidal neovascularization", "Drusen"), ("Drusen", "No abnormality")],
    "OCTDL": [("Age-related macular degeneration", "Diabetic macular edema"), ("Diabetic macular edema", "Retinal vein occlusion"),
              ("Epiretinal membrane", "Vitreomacular Interface Disease"), ("Retinal artery occlusion", "Retinal vein occlusion"),
              ("No abnormality", "Epiretinal membrane")],
    "OCTID": [("Central Serous Retinopathy", "Macular hole"), ("Central Serous Retinopathy", "Age-related macular degeneration"),
              ("Diabetic retinopathy", "Age-related macular degeneration"), ("No abnormality", "Diabetic retinopathy")],
    "TOP": [("Diabetic retinopathy", "Retinal Vein Occlusion"), ("Retinal Vein Occlusion", "Retinal artery occlusion"),
            ("Retinal detachment", "Retinitis pigmentosa"), ("Glaucoma", "No abnormality"), ("Macular hole", "Age-related macular degeneration")],
    "ODIR": [("Diabetic retinopathy", "Hypertensive retinopathy"), ("Age-related macular degeneration", "Pathological myopia"),
             ("Glaucoma", "No abnormality"), ("Cataract", "No abnormality"), ("Other abnormalities not included in the options", "Pathological myopia")],
    "RFMiD": [("Diabetic retinopathy", "Hemorrhagic retinopathy"), ("Diabetic retinopathy", "Retinal Vein Occlusion"),
              ("Retinal Vein Occlusion", "Retinal artery occlusion"), ("Optic disc cupping", "Optic disc pallor"), ("Optic disc edema", "Optic disc pallor"),
              ("Tessellation", "Myopia"), ("Drusen", "Age-related macular degeneration"), ("Central serous retinopathy", "Macular scar"),
              ("Epiretinal membrane", "Macular hole"), ("Media haze", "Asteroid hyalosis"), ("Laser scar", "Chorioretinitis"),
              ("Retinitis", "Chorioretinitis"), ("Exudation", "Cotton wool spots"), ("Tortuous vessels", "Collateral"),
              ("Tilted disc", "Myopia"), ("Cystoid macular edema", "Central serous retinopathy"), ("Retinal traction", "Epiretinal membrane")]}
CONF = {v: collections.defaultdict(set) for v in _CONF}
for v, pairs in _CONF.items():
    for a, b in pairs: CONF[v][a].add(b); CONF[v][b].add(a)

# ------------------------------------------------ paraphrase templates (6–8 per family) --------------------------------
FB_L4A = VOCAB["funbench"]["L4a"]["questions"]            # 5 generic FunBench wordings ("fundus image" even for OCT)
FB_L4B = VOCAB["funbench"]["L4b"]["questions"]
FB_SING = [q for q in FB_L4B if not re.search(r"abnormalities|findings", q)]
FB_PLUR = [q for q in FB_L4B if re.search(r"abnormalities|findings", q)]
FB_L4C = VOCAB["funbench"]["L4c"]["questions"]
FB_L4D = VOCAB["funbench"]["L4d"]["questions"]
IMG_WORD = {"CFP": ["fundus image", "fundus photograph", "color fundus photograph"], "OCT": ["fundus image", "OCT image", "OCT B-scan"],
            "UWF": ["fundus image", "ultra-widefield fundus image", "ultra-widefield fundus photograph"]}
T1_OWN = ["Does this {img} show any pathology?", "Is there any sign of disease in this {img}?"]
T2_OWN = ["Which diagnosis best fits this {img}?", "What is the most likely diagnosis for this {img}?",
          "Which of the following conditions is shown in this {img}?"]
T3_OWN = ["Which of the following findings are present in this {img}?", "Select all conditions visible in this {img}.",
          "Which diagnoses apply to this {img}?"]
T4_FB_OWN = ["What is the diabetic retinopathy grade of this {img}?", "Grade the diabetic retinopathy in this {img}.",
             "Which diabetic retinopathy severity level does this {img} show?"]
T4_OMNI = ["What does this image show in terms of abnormality?", "What is the specific abnormality present in this image?",
           "What is the level of severity of diabetic retinopathy in the image?", "How would you classify the severity level of diabetic retinopathy in this image?",
           "What is the severity level of diabetic retinopathy observed in this image?", "What does this image reveal in terms of abnormality?",
           "Which abnormality is specifically observed in this image?", "What degree of diabetic retinopathy can be diagnosed from this photograph?"]
T5_OWN = ["What is the AMD stage of this {img}?", "Which stage of age-related macular degeneration is present in this {img}?",
          "How would you stage the age-related macular degeneration in this {img}?"]
T6_JSIEC = ["What abnormality is present in this fundus image?", "What is the diagnosis based on the appearance of this retinal photograph?",
            "What is the observed condition in this fundus image?", "What condition does this retinal photograph depict?",
            "What is the finding in this fundus image?", "What anomaly can be identified in this retinal image?",
            "What is the diagnosis of the fundus photograph?", "What is the abnormality observed in this fundus image?"]
T6_ADAM = ["What is the specific type of abnormality shown in this image?", "What type of abnormality, if any, is depicted in this image?",
           "What is the name of the condition depicted in this image?", "What does this image show in terms of abnormalities?",
           "What kind of abnormality, if any, is visible in this image?", "What type of abnormality, if any, is evident in this image?",
           "What does the image in question reveal in terms of abnormalities?"]


def _lab(row):
    l = row["labels"]; return json.loads(l) if isinstance(l, str) else l


def _img(row, rng):
    return rng.choice(IMG_WORD.get(row["modality"], IMG_WORD["CFP"]))


def _fill(q, row, rng):
    return q.format(img=_img(row, rng)) if "{img}" in q else q


def _pick_distractors(negs, answer_cls, k, vocab, rng):
    """half random, half confusable (true negatives only)"""
    negs = [x for x in negs if x != answer_cls]
    conf_pool = [x for x in negs if x in CONF.get(vocab, {}).get(answer_cls, set())]
    n_conf = min(len(conf_pool), k // 2 + (rng.random() < 0.5 if k % 2 else 0))
    conf = rng.sample(conf_pool, n_conf)
    rest = [x for x in negs if x not in conf]
    rnd = rng.sample(rest, min(k - n_conf, len(rest)))
    return rnd, conf


def _assemble(correct, distract, rng, correct_pos=None):
    """correct: list of option strings (1 for single), distract: list; returns options, gt_letters"""
    opts = list(distract); rng.shuffle(opts)
    if correct_pos is not None:
        first, rest = correct[0], list(correct[1:])
        opts = opts + rest; rng.shuffle(opts)
        opts.insert(min(correct_pos, len(opts)), first)
    else:
        opts = opts + list(correct); rng.shuffle(opts)
    gt = sorted(L[opts.index(c)] for c in correct)
    return opts, gt


def _prompt(q, opts, multi):
    return f"{HEAD_MULTI if multi else HEAD_SINGLE}\nThe question is: {q}\nThe options are: " + ", ".join(f"{L[i]}. {o}" for i, o in enumerate(opts)) + "."


def _bucket_for(row, family):
    b = [x for x in row["buckets"] if family in BUCKET_FAMILIES[x]]
    if not b: raise ValueError(f"family {family} not applicable to {row['image_id']} ({row['buckets']})")
    return b


def is_normal(lab):
    for b, v in lab.items():
        if v.get("pos") == ["No abnormality"] or v.get("answer") == "No abnormality": return True
    return False


def generate(row, family, rng, style=None, correct_pos=None):
    lab = _lab(row); buckets = _bucket_for(row, family); bk = buckets[0]; v = lab[bk]
    meta = {"label_origin": v.get("label_origin", "native"), "distractors": {}}
    multi = False; ordinal = None
    if family == "T1":
        yes = not is_normal({b: lab[b] for b in buckets})
        q = _fill(rng.choice(FB_L4A + T1_OWN), row, rng)
        opts = ["Yes", "No"]; rng.shuffle(opts)
        if correct_pos is not None and opts.index("Yes" if yes else "No") != correct_pos % 2: opts.reverse()
        correct = ["Yes" if yes else "No"]; gt = [L[opts.index(correct[0])]]
    elif family == "T2":
        bk = [b for b in buckets if b != "A1"][0]; v = lab[bk]; src = SRC_OF[bk]
        k = FB4B[src]["n_options"] - 1; ans = v["answer"]
        if bk == "A3":
            negs = v["neg"] if v.get("neg_mode") == "counterpart_negatives" else \
                [c for c in FB4B["JSIEC"]["vocab"] if c != ans and c not in ASSOC[ans]]
        else:
            negs = list(v["neg"])
        if ans != "No abnormality" and "No abnormality" in negs and rng.random() >= FB4B[src]["p_no_abnormality_option_when_abnormal"] and len(negs) > k:
            negs = [x for x in negs if x != "No abnormality"]
        rnd, conf = _pick_distractors(negs, ans, k, "JSIEC" if bk == "A3" else src, rng)
        meta["distractors"] = {"random": rnd, "confusable": conf}
        opts, gt = _assemble([ans], rnd + conf, rng, correct_pos); correct = [ans]
        q = _fill(rng.choice(FB_SING + T2_OWN), row, rng)
    elif family == "T3":
        src = SRC_OF[bk]; voc = "ODIR" if src == "OIA-ODIR" else src
        pos = list(v["pos"]); negs = list(v["neg"])
        if len(pos) > 4: pos = rng.sample(pos, 4)
        k = 5 - len(pos)
        if "No abnormality" not in pos and "No abnormality" in negs and rng.random() >= FB4B[src]["p_no_abnormality_option_when_abnormal"]:
            negs = [x for x in negs if x != "No abnormality"]
        anchor = rng.choice(pos)
        rnd, conf = _pick_distractors([x for x in negs if x not in pos], anchor, k, voc, rng)
        meta["distractors"] = {"random": rnd, "confusable": conf}
        opts, gt = _assemble(pos, rnd + conf, rng, correct_pos); correct = pos; multi = True
        q = _fill(rng.choice(FB_PLUR + T3_OWN), row, rng)
    elif family == "T4":
        g = v["grade"]; style = style or rng.choice(["funbench", "omni"])
        if style == "funbench":
            opts = list(DR5); rng.shuffle(opts)
            if correct_pos is not None:
                opts.remove(DR5[g]); opts.insert(correct_pos % 5, DR5[g])
            correct = [DR5[g]]; gt = [L[opts.index(DR5[g])]]; ordinal = [DR5.index(o) for o in opts]
            q = _fill(rng.choice(FB_L4C + T4_FB_OWN), row, rng)
        else:
            ph = DR_OMNI[rng.choice(["eyepacs", "aptos"])]
            m = rng.choice([1, 2, 3])
            others = [x for x in range(5) if x != g]
            adj = [x for x in others if abs(x - g) == 1]
            n_adj = min(len(adj), m // 2 + (rng.random() < 0.5 if m % 2 else 0))
            grades = rng.sample(adj, n_adj); grades += rng.sample([x for x in others if x not in grades], m - n_adj)
            unrelated = rng.sample(GENERIC, 3 - m)
            meta["distractors"] = {"random": [ph[x] for x in grades if abs(x - g) != 1] + unrelated, "confusable": [ph[x] for x in grades if abs(x - g) == 1]}
            opts, gt = _assemble([ph[g]], [ph[x] for x in grades] + unrelated, rng, correct_pos); correct = [ph[g]]
            ordinal = [ph.index(o) if o in ph else None for o in opts]
            q = rng.choice(T4_OMNI)
        meta["style"] = style
    elif family == "T5":
        s = AMD4.index(v["amd_stage"]); opts = list(AMD4); rng.shuffle(opts)
        if correct_pos is not None: opts.remove(AMD4[s]); opts.insert(correct_pos % 4, AMD4[s])
        correct = [AMD4[s]]; gt = [L[opts.index(AMD4[s])]]; ordinal = [AMD4.index(o) for o in opts]
        q = _fill(rng.choice(FB_L4D + T5_OWN), row, rng)
    elif family == "T6":
        if bk == "A3":
            style = "jsiec"; ans_cls = v["answer"]
            ans = JSIEC_FOLDER_PHRASE.get(v.get("folder", ""), None) if v.get("label_origin", "native") == "native" else None
            ans = ans or JSIEC_CLASS_PHRASE[ans_cls]
            negs = v["neg"] if v.get("neg_mode") == "counterpart_negatives" else \
                [c for c in FB4B["JSIEC"]["vocab"] if c != ans_cls and c not in ASSOC[ans_cls]]
            n_in = rng.choice([1, 2, 3]) if len(negs) >= 3 else len(negs)
            rnd, conf = _pick_distractors(negs, ans_cls, n_in, "JSIEC", rng)
            gen = rng.sample(GENERIC, 3 - len(rnd) - len(conf))
            meta["distractors"] = {"random": [JSIEC_CLASS_PHRASE[x] for x in rnd] + gen, "confusable": [JSIEC_CLASS_PHRASE[x] for x in conf]}
            opts, gt = _assemble([ans], [JSIEC_CLASS_PHRASE[x] for x in rnd + conf] + gen, rng, correct_pos); correct = [ans]
            q = rng.choice(T6_JSIEC)
        else:
            style = "adam"; amd = v["amd"] == 1; ans = ADAM_AMD if amd else ADAM_NORMAL
            neg = set(v.get("neg", []))
            eye = [p for p, c in ADAM_EYE.items() if c in neg]
            k_eye = min(len(eye), rng.choice([0, 1]))
            ds = [ADAM_NORMAL if amd else ADAM_AMD] + rng.sample(eye, k_eye)   # both phrases always shown (as in Omni ADAM)
            ds += rng.sample(ADAM_NONSENSE + [g for g in GENERIC if len(g) < 25], 3 - len(ds))
            meta["distractors"] = {"random": ds, "confusable": []}
            opts, gt = _assemble([ans], ds, rng, correct_pos); correct = [ans]
            q = rng.choice(T6_ADAM)
        meta["style"] = style
    else:
        raise ValueError(family)
    return {"qid": None, "image_id": row["image_id"], "path": row["path"], "modality": row["modality"], "source": row["source"],
            "family": family, "style": meta.get("style"), "bucket": bk, "prompt": _prompt(q, opts, multi), "question": q, "options": opts,
            "gt_letters": gt, "gt_text": correct if multi else correct[0], "multi": multi, "reward_type": FAMILY_REWARD[family],
            "ordinal": ordinal, "gt_ordinal": (ordinal[L.index(gt[0])] if ordinal else None), "meta": meta}


def answer_class(row, family):
    lab = _lab(row); b = _bucket_for(row, family); v = lab[b[0]]
    if family == "T1": return "No" if is_normal({x: lab[x] for x in b}) else "Yes"
    if family == "T2": return lab[[x for x in b if x != "A1"][0]]["answer"]
    if family == "T3": return "|".join(v["pos"])
    if family == "T4": return f"g{v['grade']}"
    if family == "T5": return v["amd_stage"]
    if family == "T6": return lab[b[0]].get("answer") or f"amd{v.get('amd')}"


def load_rows(split="E", pool_path=None):
    """pool.parquet rows of one split as plain dicts (buckets as list, labels kept as JSON string)."""
    import pandas as pd
    pool_path = pool_path or POOL
    df = pd.read_parquet(pool_path); df = df[df.split == split]
    rows = [dict(r) for r in df.to_dict("records")]
    for r in rows: r["buckets"] = list(r["buckets"])
    return rows

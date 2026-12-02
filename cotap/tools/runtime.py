"""Runtime of the tool library: the primitive API that generated tools read data through, the generated-tool packages, and the render overrides of atomic tools.

``hx`` is the primitive API (image, crop, masks, cached tool outputs, field paths, FLAIR zero-shot scores) available to every generated tool, for any question the environment
sees and without any label access.  A question becomes reachable through ``register_question`` (the environment does that when it exposes a generated tool); the data behind a qid are
its image path, the RetSAM outputs under ``<COTAP_DATA>/cache/tool_outputs/_retsam``, the atomic outputs of the cache entry of the image, and the FLAIR CLIP, which runs on CPU.

Packages of a library version:

    <lib>/gen_tools/<name>/tool.py     DESCRIPTION (str), compute(qid) -> dict, render(values) -> str   (render optional: "k=v; ..." by default)
    <lib>/gen_tools/<name>/meta.json   {"name", "task": "T4 CFP", "created_step": 10, "description"?: override of DESCRIPTION}
    <lib>/atomic_render/<tool>.py      def render(record) -> str   (reads only ``record``; imports limited to math and re)
    <lib>/atomic_render/<tool>.json    {"tool": "<tool>", "types": ["T7 CFP", ...]}

A generated tool is exposed on questions of its task only, with name and description and no arguments; a call runs ``render(compute(qid))`` (text cut to OUTPUT_LIMIT characters
and ended with "...[truncated]"; "error" on any exception or after 10 s).  A render override replaces the observation of an atomic tool on the listed question types when the
record is ok (observation starts "- <tool>", at most RENDER_MAX_CHARS characters); any failure falls back to the original rendering.  The code hashes go into the environment's
``tool_shas()``, so the fingerprint of the initial prompt changes with the code.

The tool code is the tool optimizer's output and is NOT sandboxed beyond the static checks and the time limit (an exception is injected into the tool's thread after the limit;
the caller gets "error" at once).

Atomic outputs come from the precomputed tool cache; its record format is described in ``cotap/env/agent_env.py`` (``ToolCache``).
"""
from __future__ import annotations

import builtins
import contextlib
import ctypes
import functools
import glob
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import time
import types
from collections import OrderedDict
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from cotap.utils import DATA_ROOT, TOOL_CACHE

log = logging.getLogger(__name__)

RETSAM_ROOT = f"{TOOL_CACHE}/_retsam"
RUNTIME_DIR = f"{DATA_ROOT}/runtime"
GEN_DIR = "gen_tools"               # <lib>/gen_tools/<name>/ : the generated tool packages of a library version
TOOL_FILE = "tool.py"
META_FILE = "meta.json"
CALL_LIMIT_S = 10.0                 # render(compute(qid)) and every primitive call chain of one tool call
OUTPUT_LIMIT = 300                  # characters of the text a generated tool's render() shows the model
TRUNC_MARK = "...[truncated]"       # the end of a text that was cut to its limit
ERROR_TEXT = "error"
OBS_FORMAT = "- {name}: {text}"     # the observation line (atomic outputs are "- <tool>: ..." too)
NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,63}")
TASK_RE = re.compile(r"(T[1-7])[ :_]+(CFP|OCT|UWF)", re.I)


def task_key(task: Any) -> Optional[str]:
    """'T4 CFP' from 'T4 CFP' / 'T4:CFP' / 't4_cfp'; None when it is not a task."""
    m = TASK_RE.fullmatch(str(task or "").strip())
    return f"{m.group(1).upper()} {m.group(2).upper()}" if m else None


# --------------------------------------------------------------------------- questions: what the primitives know about a qid
_KEEP = ("qid", "image_id", "path", "sha256", "family", "modality", "source")      # nothing else is kept: no options, no gt_letters, no gt_text
_REG: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_REG_LOCK = threading.Lock()
_REG_MAX = 8192
_CACHE_OBJ: Any = None
_FIELDS: "OrderedDict[str, Dict[str, float]]" = OrderedDict()


def _cache() -> Any:
    """the ToolCache the primitives read atomic outputs from when a question was registered without its entry (ToolCache() with the default roots)."""
    global _CACHE_OBJ
    if _CACHE_OBJ is None:
        from cotap.env.agent_env import ToolCache

        _CACHE_OBJ = ToolCache()
    return _CACHE_OBJ


def register_question(q: Mapping[str, Any], entry: Any = ...) -> None:
    """make ``q['qid']`` reachable through the primitives.  ``q`` = a normalized question (image_id, path, family, modality); only those fields are kept.
    ``entry``: the question's cache entry when the caller holds it (the environment does; None = it has none); omitted = read from the cache on first use."""
    rec = {k: q.get(k) for k in _KEEP}
    if not rec["qid"] or not rec["path"]:
        raise ValueError(f"cannot register a question without qid and path: {rec}")
    rec["qid"] = str(rec["qid"])
    if entry is not ...:
        rec["entry"], rec["entry_given"] = entry, True
    with _REG_LOCK:
        old = _REG.get(rec["qid"])
        if old is not None and all(old.get(k) == rec[k] for k in _KEEP) and (entry is ... or (old.get("entry_given") and old.get("entry") is entry)):
            _REG.move_to_end(rec["qid"])                  # the 8 rollouts of a question register the same thing: keep the loaded state
            return
        _REG[rec["qid"]] = rec
        _REG.move_to_end(rec["qid"])
        _FIELDS.pop(rec["qid"], None)
        while len(_REG) > _REG_MAX:
            _FIELDS.pop(_REG.popitem(last=False)[0], None)


def register_questions(rows: Iterable[Mapping[str, Any]], cache: Any = None) -> int:
    """register question rows (jsonl rows of a run's data, the validation set, a benchmark).  A benchmark row without ``image_id`` is normalized first.  -> count."""
    n = 0
    for r in rows:
        if "image_id" not in r or "family" not in r:
            from cotap.env.agent_env import normalize_question

            r = normalize_question(r, cache if cache is not None else _cache())
        register_question(r)
        n += 1
    return n


def _rec(qid: str) -> Dict[str, Any]:
    r = _REG.get(str(qid))
    if r is None:
        raise KeyError(f"question {qid!r} is not registered with tools_runtime (register_question)")
    return r


def _q(qid: str) -> Dict[str, Any]:
    return _rec(qid)


def _entry(qid: str) -> Dict[str, Any]:
    r = _rec(qid)
    if not r.get("entry_given") and "entry" not in r:
        r["entry"] = _cache().entry(r["image_id"], r["path"], r.get("sha256")) or {}
    return r.get("entry") or {}


def _image_path(r: Mapping[str, Any]) -> str:
    return str(r["path"])


# --------------------------------------------------------------------------- RetSAM outputs (all shards)
def _norm(p: str) -> str:
    return os.path.normpath(str(p))


@functools.lru_cache(maxsize=1)
def _retsam_index() -> Tuple[Dict[str, str], Dict[str, str]]:
    """({normalized image path: output dir}, {sample id (the cache's sha256): output dir}) over every shard index."""
    by_path: Dict[str, str] = {}
    by_sample: Dict[str, str] = {}
    for d in sorted(glob.glob(f"{RETSAM_ROOT}/shard_*")):
        try:
            images = json.load(open(f"{d}/index.json", encoding="utf-8")).get("images") or {}
        except (OSError, ValueError):
            continue
        for v in images.values():
            out = f"{d}/out/{v['stem']}"
            for ref in v.get("image_refs") or []:
                by_path[_norm(ref)] = out
            for sid in v.get("sample_ids") or []:
                by_sample[str(sid)] = out
    return by_path, by_sample


def retsam_dir(qid: str) -> Optional[str]:
    """the RetSAM output directory of the question's image (None: the image was not analysed, e.g. OCT / UWF)."""
    r = _rec(qid)
    if "retsam_dir" not in r:
        by_path, by_sample = _retsam_index()
        d = by_path.get(_norm(r["path"]))
        if d is None:
            sha = r.get("sha256") or ((_cache().resolve(r["image_id"], r["path"]) or {}).get("sha256") if r.get("image_id") else None)
            d = by_sample.get(str(sha)) if sha else None
        r["retsam_dir"] = d if d and os.path.isdir(d) else None
    return r["retsam_dir"]


@functools.lru_cache(maxsize=256)
def _analysis_json(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


# --------------------------------------------------------------------------- the primitive API (names and paths of hx_api.py)
def image(qid) -> Image.Image:
    """the question's image at its original resolution (RGB PIL image): a colour fundus photograph (CFP), an ultra-widefield fundus photograph (UWF) or an OCT B-scan (grey values in all three channels)"""
    return Image.open(_image_path(_rec(qid))).convert("RGB")


def crop(img, box, scale=1.0):
    """crop box=(x0,y0,x1,y1) in pixels, enlarged around its centre by `scale` (clipped to the image); any modality, any box you compute (CFP: od_box / fovea_box; OCT / UWF: coordinates you choose)"""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * scale, (y1 - y0) * scale
    W, H = img.size
    return img.crop((int(max(0, cx - w / 2)), int(max(0, cy - h / 2)), int(min(W, cx + w / 2)), int(min(H, cy + h / 2))))


def green_clahe(img):
    """contrast-enhanced green channel (CLAHE) as a 3-channel image: standard for small red lesions on CFP / UWF; on an OCT B-scan (grey, all channels equal) it is a plain local-contrast enhancement"""
    import cv2

    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(np.array(img)[:, :, 1])
    return Image.fromarray(np.stack([g] * 3, -1))


def tiles(img, n=2, overlap=0.05):
    """n x n overlapping tiles (list of PIL images, row-major)"""
    W, H = img.size
    out = []
    for r in range(n):
        for c in range(n):
            out.append(img.crop((int(max(0, (c / n - overlap) * W)), int(max(0, (r / n - overlap) * H)), int(min(W, ((c + 1) / n + overlap) * W)), int(min(H, ((r + 1) / n + overlap) * H)))))
    return out


def od_box(qid):
    """optic-disc box (x0,y0,x1,y1) in original pixels, or None.  CFP only (read from cfp_od_detection): always None for OCT / UWF"""
    d = ((_entry(qid).get("tools") or {}).get("cfp_od_detection") or {}).get("predictions") or {}
    b = [x for x in d.get("detections") or [] if x.get("canonical_label") == "OD"]
    return tuple(b[0]["xyxy"]) if b else None


def fovea_box(qid):
    """fovea box (x0,y0,x1,y1) in original pixels, or None.  CFP only (read from cfp_od_detection): always None for OCT / UWF"""
    d = ((_entry(qid).get("tools") or {}).get("cfp_od_detection") or {}).get("predictions") or {}
    b = [x for x in d.get("detections") or [] if x.get("canonical_label") == "fovea"]
    return tuple(b[0]["xyxy"]) if b else None


MASK_NAMES = ["lesion_dr_hemorrhage", "lesion_dr_exudate", "lesion_dr_cotton_wool_spot", "lesion_dr_laser_spot", "lesion_dr_mask", "lesion_amd_drusen",
              "lesion_amd_patch_hemorrhage", "lesion_amd_mask", "lesion_others_macular_hole", "lesion_others_retinal_scar", "lesion_others_epiretinal_membrane",
              "lesion_others_artifact", "lesion_others_mask", "possible_lesions_myelinated_nerve_fiber", "possible_lesions_venous_tortuosity",
              "possible_lesions_other_lesions", "possible_lesions_mask", "od_oc_mask", "artery_vein_mask", "tessellation_mask", "myopia_mask", "fundus_mask"]


def mask(qid, name):
    """boolean numpy mask (H,W) at the original resolution, or None (od_oc_mask / artery_vein_mask are label images: >0 means present).  CFP only: RetSAM masks exist for CFP images,
    never for OCT / UWF (None there; the layer / fluid / vessel segmentations of the OCT / UWF tools are tool outputs, not masks)"""
    d = retsam_dir(qid)
    if d is None:
        return None
    p = f"{d}/masks/{name}.png"
    return (np.array(Image.open(p)) > 0) if os.path.exists(p) else None


def retsam_analysis(qid):
    """dict: RetSAM quantitative analysis (keys 'summary' and 'modules': vessels CRAE/CRVE/AVR/tortuosity, disc_cup vCDR/rim, lesions counts/areas per class, myopia, tessellation).
    CFP only: {} for OCT / UWF"""
    d = retsam_dir(qid)
    if d is None:
        return {}
    p = f"{d}/analysis.json"
    return json.loads(_analysis_json(p)) if os.path.exists(p) else {}


def tool_output(qid, tool):
    """predictions dict of an existing tool on this image (e.g. cfp_dr_421_assessment, cfp_pdr_cascade, cfp_glaucoma_workup, cfp_glaucoma, cfp_flair, cfp_retizero,
    cfp_clip_ensemble, cfp_openvocab_zeroshot, cfp_paired5, cfp_dr_workup, cfp_efiqa, cfp_eyeq); {} if missing"""
    import copy

    return copy.deepcopy(((_entry(qid).get("tools") or {}).get(tool) or {}).get("predictions")) or {}      # a copy: the cache entry is shared by every rollout of the question


# ---- zero-shot CLIP scorer (the fundus CLIP "flair"), on CPU
_CLIP: Dict[str, Any] = {}
_CLIP_TEXT: Dict[Tuple[str, str], Any] = {}
_CLIP_FAIL: Dict[str, str] = {}
_CLIP_LOCK = threading.RLock()
CLIP_THREADS = 4


def _runtime_paths(model: str) -> Tuple[Path, Path, str, str]:
    """(source root, weights, package, class) of the CLIP, under ``<COTAP_DATA>/runtime`` (``external/flair`` and ``checkpoints/cfp/flair.pth``)."""
    if model == "flair":
        return Path(RUNTIME_DIR) / "external" / "flair", Path(RUNTIME_DIR) / "checkpoints" / "cfp" / "flair.pth", "flair", "FLAIRModel"
    raise ValueError(f"clip model must be flair, got {model!r}")


@contextlib.contextmanager
def _hf_cache_fallback():
    """The text encoder (Bio_ClinicalBERT) is read from ``<COTAP_DATA>/runtime/cache/huggingface/hub`` when the active hub cache lacks it; while the CLIP is built that
    cache is used offline, and the process-wide setting is restored afterwards."""
    rt = Path(RUNTIME_DIR) / "cache" / "huggingface" / "hub"
    old = None
    try:
        import huggingface_hub.constants as hc

        if (rt / "models--emilyalsentzer--Bio_ClinicalBERT").is_dir() and not (Path(hc.HF_HUB_CACHE) / "models--emilyalsentzer--Bio_ClinicalBERT").is_dir():
            old = (hc, hc.HF_HUB_CACHE, getattr(hc, "HF_HUB_OFFLINE", None))
            hc.HF_HUB_CACHE, hc.HF_HUB_OFFLINE = str(rt), True
    except Exception:       # noqa: BLE001
        old = None
    try:
        yield
    finally:
        if old is not None:
            old[0].HF_HUB_CACHE, old[0].HF_HUB_OFFLINE = old[1], old[2]


def _clip(model: str = "flair"):
    """the CLIP on CPU, loaded once per process: the upstream FLAIR model class with the released weights."""
    with _CLIP_LOCK:
        if model in _CLIP:
            return _CLIP[model]
        if model in _CLIP_FAIL:                      # a model that did not load is not retried on every call
            raise RuntimeError(f"{model} did not load: {_CLIP_FAIL[model]}")
        try:
            return _load_clip(model)
        except Exception as e:      # noqa: BLE001
            _CLIP_FAIL[model] = f"{type(e).__name__}: {str(e)[:200]}"
            raise


def _load_clip(model: str):
    with _CLIP_LOCK:
        import torch

        root, weights, pkg, cls = _runtime_paths(model)
        if not weights.is_file() or not root.is_dir():
            raise FileNotFoundError(f"{model}: weights {weights} / source {root} not found (COTAP_DATA/runtime)")
        torch.set_num_threads(max(1, CLIP_THREADS))
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        for m in list(sys.modules):
            if m == pkg or m.startswith(pkg + "."):
                del sys.modules[m]
        mod = __import__(pkg)
        with _hf_cache_fallback():
            net = getattr(mod, cls)(from_checkpoint=False, weights_path=str(weights), vision_type="resnet_v1", vision_pretrained=False)
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        missing, unexpected = net.load_state_dict(state, strict=False)
        unexpected = [k for k in unexpected if not k.endswith("position_ids")]
        if missing or unexpected:
            log.warning("%s load mismatches: missing=%s unexpected=%s", model, missing[:3], unexpected[:3])
        net.to("cpu").eval()
        owner = sys.modules.get(type(net).__module__)
        if owner is not None and hasattr(owner, "device"):
            owner.device = "cpu"
        _CLIP[model] = net
        return net


def _clip_texts(model: str, net, texts: Sequence[str]):
    import torch

    missing = [t for t in texts if (model, t) not in _CLIP_TEXT]
    for t in missing:                                # the text encoder embeds every category on its own: a per-text cache is exact
        with redirect_stdout(io.StringIO()), torch.no_grad():
            emb = net.compute_text_embeddings([t], domain_knowledge=False)
        emb = emb[0] if isinstance(emb, tuple) else emb
        _CLIP_TEXT[(model, t)] = torch.nn.functional.normalize(emb[t], dim=-1).to("cpu")
    return torch.cat([_CLIP_TEXT[(model, t)] for t in texts], dim=0)


def clip_scores(img, label_texts, model="flair"):
    """img: PIL image (e.g. a crop) ; label_texts: {label: [text, ...]} ; returns {label: probability} (max over its texts, renormalised).
    Each text is compared with the image by the fundus CLIP; texts should describe what is VISIBLE.  The CLIP is trained on colour fundus photographs: use it on CFP images / crops only."""
    import torch

    panel, lab = [], {}
    for L, ts in label_texts.items():
        for t in ts:
            t = str(t)[:240]
            if t not in lab:
                panel.append(t)
                lab[t] = L
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)         # the CLIP reads the crop as a jpeg file
    buf.seek(0)
    arr = np.asarray(Image.open(buf).convert("RGB"))
    with _CLIP_LOCK, torch.no_grad():
        net = _clip(model)
        x = net.preprocess_image(arr)
        img_emb = torch.nn.functional.normalize(net.vision_model(x.to("cpu")), dim=-1)
        logits = (img_emb @ _clip_texts(model, net, panel).T) * net.logit_scale.exp()
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    ranked = dict(zip(panel, probs))
    per = {L: max([ranked.get(t, 0.0) for t in panel if lab[t] == L] or [0.0]) for L in label_texts}
    s = sum(per.values()) or 1.0
    return {L: v / s for L, v in per.items()}


# ---- grounded access: real field paths and mask areas
def _flat(d, p="", out=None):
    out = {} if out is None else out
    if isinstance(d, dict):
        for k, v in d.items():
            _flat(v, f"{p}.{k}" if p else str(k), out)
    elif isinstance(d, bool):
        out[p] = float(d)
    elif isinstance(d, (int, float)) and d == d:
        out[p] = float(d)
    return out


def fields(qid):
    """{path: value} of every numeric field available for this image: 'retsam:<dotted path in the RetSAM analysis>' and 'tool:<tool>:<dotted path in its predictions>'"""
    qid = str(qid)
    out = _FIELDS.get(qid)
    if out is None:
        out = {f"retsam:{k}": v for k, v in _flat(retsam_analysis(qid)).items()}
        for T, rec in ((_entry(qid).get("tools") or {}).items()):
            if isinstance(rec, dict) and rec.get("status") == "ok":
                out.update({f"tool:{T}:{k}": v for k, v in _flat(rec.get("predictions") or {}).items()})
        with _REG_LOCK:
            _FIELDS[qid] = out
            while len(_FIELDS) > 256:
                _FIELDS.popitem(last=False)
    return dict(out)


def field(qid, path, default=None):
    """one numeric field by its path from fields() / the data card, e.g. field(qid, 'retsam:summary.vCDR'); default when missing"""
    return fields(qid).get(path, default)


def mask_area(qid, name):
    """area of a RetSAM mask as a fraction of the fundus area (0 when the mask file is absent).  CFP only: raises ValueError for OCT / UWF images, which have no RetSAM masks
    (a silent 0 would look like a measurement)"""
    if str(_rec(qid).get("modality") or "").upper() not in ("", "CFP"):
        raise ValueError(f"mask_area: RetSAM masks exist for CFP images only; {qid} is a {str(_rec(qid).get('modality')).upper()} image")
    m = mask(qid, name)
    f = mask(qid, "fundus_mask")
    if m is None:
        return 0.0
    return float(m.sum()) / float((f.sum() if f is not None else m.size) or 1)


API_NAMES = ("image", "crop", "green_clahe", "tiles", "od_box", "fovea_box", "MASK_NAMES", "mask", "retsam_analysis", "tool_output", "clip_scores", "fields", "field", "mask_area")
FORBIDDEN_NAMES = ("dev_labeled", "task_questions", "_Q", "_VAL")        # never part of the tool namespace (the tool optimizer's static check rejects them too)


def _make_hx() -> types.ModuleType:
    m = types.ModuleType("hx")
    m.__doc__ = "primitives of generated tools"
    for n in API_NAMES:
        setattr(m, n, tuple(globals()[n]) if n == "MASK_NAMES" else globals()[n])      # immutable: a tool cannot change the list the others read
    m.__all__ = list(API_NAMES)
    return m


hx = _make_hx()


def api_doc() -> str:
    """the primitive API as the tool optimizer's prompt shows it: one line per function with its docstring."""
    import inspect

    lines = [f"MASK_NAMES = {MASK_NAMES}"]
    for n in API_NAMES:
        f = globals()[n]
        if callable(f):
            lines.append(f"def {n}{inspect.signature(f)}: " + " ".join((inspect.getdoc(f) or "").split()))
    return "\n".join(lines)


# --------------------------------------------------------------------------- time limit
class ToolTimeout(Exception):
    pass


def _async_raise(tid: Optional[int], exc: type) -> None:
    if tid is not None:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(tid), ctypes.py_object(exc))


def call_limited(fn: Callable[[], Any], seconds: Optional[float] = None) -> Any:
    """fn() in a helper thread; after ``seconds`` the caller gets ToolTimeout at once and ToolTimeout is injected into the helper (it stops at its next python
    bytecode; a long native call ends on its own)."""
    seconds = CALL_LIMIT_S if seconds is None else seconds
    box: Dict[str, Any] = {}

    def target() -> None:
        try:
            box["v"] = fn()
        except BaseException as e:      # noqa: BLE001
            box["e"] = e

    th = threading.Thread(target=target, daemon=True, name="gen-tool")
    th.start()
    th.join(seconds)
    if th.is_alive():
        _async_raise(th.ident, ToolTimeout)
        raise ToolTimeout(f"more than {seconds:g} s")
    if "e" in box:
        raise box["e"]
    return box.get("v")


# --------------------------------------------------------------------------- generated tool packages
_DENIED_BUILTINS = {"open", "eval", "exec", "compile", "input", "__import__", "globals", "locals", "vars", "breakpoint", "getattr", "setattr", "delattr", "help", "exit", "quit",
                    "copyright", "credits", "license", "memoryview", "__loader__", "__spec__"}
_FILE_ATTRS = {"load", "loadtxt", "genfromtxt", "fromfile", "memmap", "open_memmap", "fromregex", "imread", "VideoCapture", "FileStorage", "open", "save", "savez", "savez_compressed",
               "savetxt", "tofile", "imwrite", "dump", "DataSource"}          # + anything starting with "read" / "imread": a tool gets the image only through hx.image / hx.crop
TOOL_REJECT = {"open": "no file access", "eval": "no dynamic code", "exec": "no dynamic code", "compile": "no dynamic code", "input": "no input", "__import__": "imports are whitelisted",
               "globals": "no namespace access", "locals": "no namespace access", "vars": "no namespace access", "breakpoint": "no debugger", "getattr": "no dynamic attribute access",
               "setattr": "no dynamic attribute access", "delattr": "no dynamic attribute access"}


@functools.lru_cache(maxsize=1)
def scipy_available() -> bool:
    """whether scipy can be imported in this process (a find_spec, nothing is imported).  The training environment may lack it: then scipy is NOT
    on the import whitelist, so the static check says so at once instead of the tool failing at load time."""
    import importlib.util

    try:
        return importlib.util.find_spec("scipy") is not None
    except (ImportError, ValueError):
        return False


def _import_hint(name: str) -> str:
    return " -- scipy is not installed in this environment; use numpy / cv2" if name.split(".")[0] == "scipy" and not scipy_available() else ""


def _tool_import_ok(name: str, fromlist: Sequence[str] = ()) -> bool:
    """imports a generated tool may make: numpy, math, re, cv2, PIL (Image / ImageFilter / ImageOps), scipy.ndimage when scipy is installed (+ the hx shim)."""
    parts = name.split(".")
    root = parts[0]
    fl = [x for x in (fromlist or ()) if x]
    if root in ("numpy", "math", "re", "cv2") or name in ("hx_api", "hx"):
        return True
    if root == "PIL":
        ok = {"Image", "ImageFilter", "ImageOps"}
        return (bool(fl) and set(fl) <= ok) if len(parts) == 1 else parts[1] in ok
    if root == "scipy":
        if not scipy_available():
            return False
        return (len(parts) > 1 and parts[1] == "ndimage") or (len(parts) == 1 and bool(fl) and set(fl) <= {"ndimage"})
    return False


def _builtins_with(importer_ok: Callable[[str, Sequence[str]], bool], hx_shim: bool) -> Dict[str, Any]:
    """the builtins of generated code: no open / eval / exec / compile / input / globals / vars / breakpoint / getattr, and an importer that lets through the whitelist only."""
    b = {n: v for n, v in vars(builtins).items() if n not in _DENIED_BUILTINS}
    real = builtins.__import__

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or not importer_ok(name, fromlist or ()):
            raise ImportError(f"import of {name!r} is not allowed here")
        if hx_shim and name in ("hx_api", "hx"):            # tool code uses `hx.` with hx pre-imported; `import hx_api as hx` works too
            return hx
        return real(name, globals, locals, fromlist, 0)

    b["__import__"] = _import
    return b


def _tool_builtins() -> Dict[str, Any]:
    return _builtins_with(_tool_import_ok, True)


def static_module_check(tree: Any, import_ok: Callable[[str, Sequence[str]], bool], reject: Mapping[str, str]) -> Optional[str]:
    """what both kinds of generated code (tools and render overrides) share: imports come from the whitelist; no file reader attribute (np.load, cv2.imread, Image.open, .read( ...), no dunder
    access, none of the rejected names, no global / nonlocal, no async.  There is NO rule on what stands at the top level (code at module level, a
    non-literal default argument, a decorator are fine): the module executes under the load time limit (LOAD_LIMIT_S / RENDER_LIMIT_S) with the restricted builtins and the import
    whitelist, so a top-level loop ends in a clean timeout."""
    import ast

    for n in ast.walk(tree):
        if isinstance(n, (ast.Global, ast.Nonlocal)):
            return f"'global' / 'nonlocal' are not allowed (line {n.lineno})"
        if isinstance(n, (ast.AsyncFunctionDef, ast.Await)):
            return f"async code is not allowed (line {n.lineno})"
        if isinstance(n, ast.Import):
            for al in n.names:
                if not import_ok(al.name, ()):
                    return f"import of {al.name!r} is not allowed (line {n.lineno})" + _import_hint(al.name)
        elif isinstance(n, ast.ImportFrom):
            names = [al.name for al in n.names]
            if n.level or not n.module or "*" in names or not import_ok(n.module, names):
                return f"import from {'.' * n.level}{n.module} is not allowed (line {n.lineno})" + _import_hint(n.module or "")
            bad = [x for x in names if x in _FILE_ATTRS or x.startswith(("read", "imread"))]
            if bad:
                return f"importing {bad} is not allowed: no file readers (line {n.lineno})"
        elif isinstance(n, ast.Attribute):
            if n.attr.startswith("__"):
                return f"attribute {n.attr!r} is not allowed (line {n.lineno})"
            if n.attr in _FILE_ATTRS or n.attr.startswith(("read", "imread")):
                return f"attribute {n.attr!r} is not allowed: no file readers; the image comes only through hx.image / hx.crop (line {n.lineno})"
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id in reject:
                return f"'{n.id}' is not allowed: {reject[n.id]} (line {n.lineno})"
            if n.id.startswith("__"):
                return f"name {n.id!r} is not allowed (line {n.lineno})"
    return None


def _module_level_names(tree: Any) -> set:
    """names the module binds when it runs, outside function and class bodies (top-level code may be an if / for / try / with: it is not restricted, so a name bound there counts)."""
    import ast

    out: set = set()

    def targets(t: Any) -> None:
        if isinstance(t, ast.Name):
            out.add(t.id)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                targets(e)

    def walk(body: Sequence[Any]) -> None:
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                out.add(n.name)
                continue
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    targets(t)
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)):
                targets(n.target)
            elif isinstance(n, (ast.For, ast.AsyncFor)):
                targets(n.target)
            for fld in ("body", "orelse", "finalbody"):
                walk(getattr(n, fld, None) or [])
            for h in getattr(n, "handlers", None) or []:
                walk(h.body)

    walk(tree.body)
    return out


def validate_tool_static(code: str) -> Optional[str]:
    """None, or why this tool.py is not allowed (static part; library2.validate_tool_source adds the load check): it parses, defines DESCRIPTION and compute(qid), passes
    ``static_module_check`` with the tool whitelist, and names no label-access identifier."""
    import ast

    if not isinstance(code, str) or not code.strip():
        return "tool.py is empty"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"tool.py does not parse: {e.msg} (line {e.lineno})"
    bound = _module_level_names(tree)
    if "compute" not in bound:
        return "tool.py must define compute(qid)"
    if "DESCRIPTION" not in bound:
        return "tool.py must define DESCRIPTION = \"...\""
    bad = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in FORBIDDEN_NAMES} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in FORBIDDEN_NAMES})
    if bad:
        return f"tool.py references {bad}: a tool has no label access"
    return static_module_check(tree, _tool_import_ok, TOOL_REJECT)


def default_render(values: Mapping[str, Any]) -> str:
    return "; ".join(f"{k}={round(x, 3) if isinstance(x, float) else x}" for k, x in (values or {}).items())


_TRUNC: Dict[str, Dict[str, int]] = {}       # tool -> {"calls", "truncated", "max_chars"}: how often the run-time output limit cut a text (per process)
_TRUNC_LOCK = threading.Lock()


def clip_output(text: Any, limit: int, name: str = "?") -> Tuple[str, bool]:
    """-> (the text the model reads, whether it was cut): at most ``limit`` characters; a longer text is cut deterministically (the first ``limit - len(TRUNC_MARK)``
    characters + TRUNC_MARK, so the cut is visible) and counted under ``name`` (``truncation_stats``)."""
    text = str(text)
    cut = len(text) > limit
    with _TRUNC_LOCK:
        st = _TRUNC.setdefault(str(name), {"calls": 0, "truncated": 0, "max_chars": 0})
        st["calls"] += 1
        st["truncated"] += cut
        st["max_chars"] = max(st["max_chars"], len(text))
        n = st["truncated"]
    if cut:
        if n <= 5 or n % 100 == 0:
            log.warning("output of %s cut to %d characters (was %d; %d cut so far)", name, limit, len(text), n)
        return text[:max(0, limit - len(TRUNC_MARK))] + TRUNC_MARK, True
    return text, False


def truncation_stats(reset: bool = False) -> Dict[str, Dict[str, int]]:
    """{tool: {"calls", "truncated", "max_chars"}} of this process: how often a generated tool's render() or an atomic render override exceeded its output limit."""
    with _TRUNC_LOCK:
        out = {k: dict(v) for k, v in sorted(_TRUNC.items())}
        if reset:
            _TRUNC.clear()
    return out


def run_namespace(ns: Mapping[str, Any], qid: str, limit_s: Optional[float] = None, name: str = "?") -> Tuple[Any, str]:
    """compute + render of an executed tool namespace (``exec_tool_source``) under the time limit -> (values, text); raises on any failure (also ToolTimeout).  The text is at
    most OUTPUT_LIMIT characters (``clip_output``: cut and marked, counted under ``name``).
    The one place the environment, the gate and the tool optimizer's program checks run a tool, so all three see the same limits."""
    def go() -> Tuple[Any, str]:
        values = ns["compute"](qid)
        return values, clip_output(ns["render"](values), OUTPUT_LIMIT, name)[0]

    return call_limited(go, limit_s)


_NS: Dict[str, Dict[str, Any]] = {}          # sha256 -> executed tool.py namespace
_NS_FAIL: Dict[str, str] = {}
_NS_LOCK = threading.Lock()


@functools.lru_cache(maxsize=512)
def static_error_cached(source: str) -> Optional[str]:
    return validate_tool_static(source)


LOAD_LIMIT_S = 10.0         # executing a module is under the same limit as calling it


def exec_tool_source(source: str, filename: str = "<generated tool>") -> Dict[str, Any]:
    """execute a tool.py in the generated-tool namespace (``hx``, restricted builtins, whitelisted imports) under the time limit; -> its globals.  render defaults to
    'k=v; ...'.  Raises ToolTimeout when the module does not finish loading."""
    ns: Dict[str, Any] = {"__name__": "gen_tool", "__builtins__": _tool_builtins(), "hx": hx}
    code = compile(source, filename, "exec")
    call_limited(lambda: exec(code, ns), LOAD_LIMIT_S)
    ns["hx"] = hx
    ns.setdefault("render", default_render)
    return ns


class GeneratedTool:
    """one package <lib>/gen_tools/<name>/ ."""

    def __init__(self, pkg_dir: Any):
        self.dir = Path(pkg_dir)
        self.meta: Dict[str, Any] = json.loads((self.dir / META_FILE).read_text(encoding="utf-8"))
        self.source = (self.dir / TOOL_FILE).read_text(encoding="utf-8")
        self.name = str(self.meta.get("name") or "")
        if not NAME_RE.fullmatch(self.name) or self.name != self.dir.name:
            raise ValueError(f"{self.dir}: meta name {self.name!r} must be a plain identifier equal to the directory name")
        self.task = task_key(self.meta.get("task"))
        if self.task is None:
            raise ValueError(f"{self.dir}: meta task {self.meta.get('task')!r} is not 'T? CFP|OCT|UWF'")
        self.family, self.modality = self.task.split()
        self.created_step = self.meta.get("created_step")
        self._sha: Optional[str] = None

    # ---- the surface the environment uses
    def applies_to(self, modality: str, family: Optional[str]) -> bool:
        """ONLY the tool's own task type (family x modality)."""
        return str(modality).upper() == self.modality and family == self.family

    def sha256(self) -> str:
        """of the code and of everything the model can see of the tool besides it (name, task, description override): part of the environment's tool_shas()."""
        if self._sha is None:
            decl = json.dumps({"name": self.name, "task": self.task, "description": self.meta.get("description")}, sort_keys=True, ensure_ascii=False)
            self._sha = hashlib.sha256(self.source.encode("utf-8") + b"\0" + decl.encode("utf-8")).hexdigest()
        return self._sha

    def namespace(self) -> Dict[str, Any]:
        sha = self.sha256()
        with _NS_LOCK:
            if sha in _NS_FAIL:                                  # a tool that did not load is not retried on every call
                raise RuntimeError(f"{self.name} did not load: {_NS_FAIL[sha]}")
            if sha not in _NS:
                try:
                    err = static_error_cached(self.source)
                    if err:
                        raise ValueError(err)
                    ns = exec_tool_source(self.source, str(self.dir / TOOL_FILE))
                    if not callable(ns.get("compute")) or not isinstance(ns.get("DESCRIPTION"), str):
                        raise ValueError(f"{self.name}: tool.py must define DESCRIPTION (str) and compute(qid)")
                except Exception as e:      # noqa: BLE001
                    _NS_FAIL[sha] = f"{type(e).__name__}: {str(e)[:200]}"
                    log.warning("generated tool %s did not load: %s", self.name, _NS_FAIL[sha])
                    raise
                if len(_NS) > 512:
                    _NS.clear()
                _NS[sha] = ns
            return _NS[sha]

    @property
    def description(self) -> str:
        d = self.meta.get("description")
        return str(d) if isinstance(d, str) and d.strip() else str(self.namespace()["DESCRIPTION"])

    def schema(self) -> Dict[str, Any]:
        """name + description, no arguments."""
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": {"type": "object", "properties": {}, "required": []}}}

    # ---- running
    def text(self, qid: str, limit_s: Optional[float] = None) -> str:
        """render(compute(qid)) -- the raw text; raises on any failure."""
        return run_namespace(self.namespace(), qid, limit_s, self.name)[1]

    def warm(self) -> None:
        """what a call needs that is not the tool's own compute and must not count against its time limit: the RetSAM index and the CLIP when the code uses it."""
        _retsam_index()
        if "clip_scores" in self.source:
            _clip("flair")

    def execute(self, q: Mapping[str, Any], entry: Any = ...) -> Dict[str, Any]:
        """the environment's call: register the question, run, -> {"text": observation line, "raw": text or "error", "cost_s", "error": None | repr, "truncated": the output limit cut
        the text}."""
        t0 = time.time()
        err = None
        try:
            register_question(q, entry)
            self.warm()
            t0 = time.time()
            raw = self.text(str(q["qid"]))
        except BaseException as e:      # noqa: BLE001  (a tool never breaks an episode)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            raw, err = ERROR_TEXT, f"{type(e).__name__}: {str(e)[:200]}"
        return {"text": OBS_FORMAT.format(name=self.name, text=raw), "raw": raw, "cost_s": round(time.time() - t0, 3), "error": err,
                "truncated": err is None and raw.endswith(TRUNC_MARK)}


_LOADED: Dict[str, Tuple[Tuple, Dict[str, GeneratedTool]]] = {}
LOAD_ERRORS: List[str] = []
_LOAD_LOCK = threading.Lock()


def _signature(gdir: Path) -> Tuple:
    sig = []
    for d in sorted(p for p in gdir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        for f in (TOOL_FILE, META_FILE):
            try:
                st = (d / f).stat()
                sig.append((d.name, f, st.st_ino, st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append((d.name, f, None, None, None))
    return tuple(sig)


def has_generated(lib: Optional[str]) -> bool:
    return bool(lib) and str(lib).lower() != "none" and (Path(str(lib)) / GEN_DIR).is_dir()


def load_generated(lib: Optional[str]) -> Dict[str, GeneratedTool]:
    """{name: GeneratedTool} of a library version (empty without gen_tools/).  A package that does not load is skipped (logged, LOAD_ERRORS), never raised:
    a broken tool must not break the episodes of its task type."""
    if not has_generated(lib):
        return {}
    gdir = Path(os.path.realpath(str(lib))) / GEN_DIR
    sig = _signature(gdir)
    hit = _LOADED.get(str(gdir))
    if hit is not None and hit[0] == sig:
        return hit[1]
    out: Dict[str, GeneratedTool] = {}
    for d in sorted(p for p in gdir.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        try:
            t = GeneratedTool(d)
            t.namespace()
            out[t.name] = t
        except Exception as e:      # noqa: BLE001
            msg = f"{d}: {type(e).__name__}: {str(e)[:200]}"
            if msg not in LOAD_ERRORS:
                LOAD_ERRORS.append(msg)
                log.warning("generated tool not loaded: %s", msg)
    with _LOAD_LOCK:
        _LOADED[str(gdir)] = (sig, out)
    return out


# --------------------------------------------------------------------------- atomic render overrides
RENDER_DIR = "atomic_render"
RENDER_MAX_CHARS = 800                       # the longest observation an override may write
RENDER_LIMIT_S = 2.0                         # a render is string formatting: far below a tool's 10 s
RENDER_MODULES = ("math", "re")
_RENDER_BUILTINS = ("len", "str", "int", "float", "bool", "round", "abs", "min", "max", "sum", "sorted", "range", "enumerate", "zip", "list", "dict", "set", "tuple", "frozenset",
                    "isinstance", "any", "all", "reversed", "repr", "map", "filter", "divmod", "pow", "chr", "ord", "slice", "format", "Exception", "KeyError", "ValueError",
                    "TypeError", "IndexError", "ZeroDivisionError", "AttributeError", "ArithmeticError", "LookupError", "OverflowError", "StopIteration")
_RENDER_REJECT = {"open": "no file access", "exec": "no dynamic code", "eval": "no dynamic code", "compile": "no dynamic code", "__import__": "imports are limited to math and re",
                  "globals": "render reads only its record argument", "locals": "render reads only its record argument", "vars": "render reads only its record argument",
                  "getattr": "render reads only its record argument", "setattr": "render reads only its record argument", "delattr": "render reads only its record argument",
                  "input": "no input", "breakpoint": "no debugger", "hx": "hx primitives are not available: render reads only its record argument", "os": "no file access",
                  "sys": "no system access", "subprocess": "no processes", "socket": "no network access", "builtins": "no builtins access", "importlib": "imports are limited to math and re"}


def validate_render_source(code: str) -> Optional[str]:
    """None, or why this is not an allowed ``atomic_render/<tool>.py``: it must define ``render(record)`` (one positional parameter) and use only that record -- no file,
    network, process, hx or dunder access, imports limited to math and re, free names limited to the file's own definitions and a small builtin whitelist, no class (``static_module_check``;
    no rule on what stands at the top level: the module executes under the render time limit with the whitelisted builtins)."""
    import ast

    if not isinstance(code, str) or not code.strip():
        return "render code is empty"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"render code does not parse: {e.msg} (line {e.lineno})"
    err = static_module_check(tree, lambda name, fl: name in RENDER_MODULES, _RENDER_REJECT)
    if err:
        return err
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render"]
    if not fns:
        return "render code must define render(record) -> str"
    a = fns[0].args
    if len(a.args) != 1 or a.vararg or a.kwarg or a.kwonlyargs or a.defaults or getattr(a, "posonlyargs", None):
        return "render must take exactly one positional parameter: the tool's record"
    defined = {fns[0].name}
    for n in ast.walk(tree):
        if isinstance(n, (ast.ClassDef, ast.Yield, ast.YieldFrom)):
            return f"classes and generators are not allowed (line {n.lineno})"
        if isinstance(n, ast.Import):
            defined.update(al.asname or al.name for al in n.names)
        elif isinstance(n, ast.ImportFrom):
            defined.update(al.asname or al.name for al in n.names)
        elif isinstance(n, ast.FunctionDef):
            defined.add(n.name)
            allargs = n.args.args + n.args.kwonlyargs + ([n.args.vararg] if n.args.vararg else []) + ([n.args.kwarg] if n.args.kwarg else [])
            defined.update(x.arg for x in allargs)
        elif isinstance(n, ast.Lambda):
            defined.update(x.arg for x in n.args.args + n.args.kwonlyargs)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            defined.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            defined.add(n.id)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined and n.id not in _RENDER_BUILTINS:
            return f"name {n.id!r} is not available: render reads only its record argument (line {n.lineno})"
    try:
        exec_render_source(code)
    except Exception as e:      # noqa: BLE001
        return f"render code fails when loaded: {type(e).__name__}: {str(e)[:200]}"
    return None


def _render_builtins() -> Dict[str, Any]:
    b = {n: getattr(builtins, n) for n in _RENDER_BUILTINS if hasattr(builtins, n)}
    real = builtins.__import__

    def _imp(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name.split(".")[0] in RENDER_MODULES:
            return real(name, globals, locals, fromlist, 0)
        raise ImportError(f"import of {name!r} is not allowed")

    b["__import__"] = _imp
    return b


def exec_render_source(code: str, filename: str = "<atomic render>") -> Callable[[Any], str]:
    """the ``render`` function of an atomic_render/<tool>.py, executed under the time limit with the whitelisted builtins only (no open, no hx)."""
    ns: Dict[str, Any] = {"__name__": "atomic_render", "__builtins__": _render_builtins()}
    cobj = compile(code, filename, "exec")
    call_limited(lambda: exec(cobj, ns), RENDER_LIMIT_S)
    fn = ns.get("render")
    if not callable(fn):
        raise ValueError("render code does not define render(record)")
    return fn


_RENDER_WARNED: set = set()


class AtomicRender:
    """one ``atomic_render/<tool>.py`` + ``<tool>.json`` ."""

    def __init__(self, py_path: Any, json_path: Any):
        self.py, self.json = Path(py_path), Path(json_path)
        meta = json.loads(self.json.read_text(encoding="utf-8"))
        self.tool = str(meta.get("tool") or "")
        ok_name = lambda st: st == self.tool or (st.startswith(self.tool + "__") and st[len(self.tool) + 2:].isdigit())          # <tool> or <tool>__<k> (a per-type entry)
        if not self.tool or not ok_name(self.py.stem) or self.py.stem != self.json.stem:
            raise ValueError(f"{self.json}: tool {self.tool!r} must equal the file name")
        types = [task_key(t) for t in meta.get("types") or []]
        if not types or None in types:
            raise ValueError(f"{self.json}: types must be a non-empty list of 'T? CFP|OCT|UWF', got {meta.get('types')}")
        self.types = set(types)
        self.source = self.py.read_text(encoding="utf-8")
        self._sha: Optional[str] = None
        self._fn: Optional[Callable[[Any], str]] = None

    def sha256(self) -> str:
        """of the code only: a change of the listed types alone changes the fingerprint of the types gained or lost, not of the others."""
        if self._sha is None:
            self._sha = hashlib.sha256(self.source.encode("utf-8")).hexdigest()
        return self._sha

    def fn(self) -> Callable[[Any], str]:
        if self._fn is None:
            self._fn = exec_render_source(self.source, str(self.py))
        return self._fn

    def observation(self, record: Mapping[str, Any], fallback: Callable[[], str]) -> Tuple[str, Optional[str]]:
        """(the text the policy reads, None) -- or (the original rendering ``fallback()``, why the override failed) on an exception, a timeout, a non-string or an empty result."""
        import copy

        try:
            fn = self.fn()                                   # (exec_render_source runs the module under RENDER_LIMIT_S)
            raw = call_limited(lambda: fn(copy.deepcopy(record)), RENDER_LIMIT_S)
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"render returned {type(raw).__name__} {str(raw)[:20]!r}: a non-empty string is needed")
            text = raw.strip()
            if not text.startswith(f"- {self.tool}"):
                text = f"- {self.tool}: {text}"
            return clip_output(text, RENDER_MAX_CHARS, f"render:{self.tool}")[0], None
        except Exception as e:      # noqa: BLE001  (a broken render never breaks an episode)
            err = f"{type(e).__name__}: {str(e)[:200]}"
            if (self.tool, err) not in _RENDER_WARNED and len(_RENDER_WARNED) < 200:
                _RENDER_WARNED.add((self.tool, err))
                log.warning("atomic render of %s failed, original rendering used: %s", self.tool, err)
            return fallback(), err


_LOADED_RENDER: Dict[str, Tuple[Tuple, Dict[str, AtomicRender]]] = {}


class AtomicRenderGroup:
    """the per-type render entries of ONE atomic tool (``<tool>.py`` + ``<tool>__<k>.py``); the environment picks the entry of the question's type with ``for_type``."""

    def __init__(self, tool: str, entries: Sequence[AtomicRender]):
        self.tool, self.entries = tool, list(entries)
        self.types = set().union(*(e.types for e in self.entries))

    def for_type(self, task: str) -> Optional[AtomicRender]:
        return next((e for e in self.entries if task in e.types), None)

    def sha256(self) -> str:
        return hashlib.sha256("|".join(f"{e.sha256()}:{','.join(sorted(e.types))}" for e in sorted(self.entries, key=lambda e: sorted(e.types))).encode("utf-8")).hexdigest()


def has_atomic_render(lib: Optional[str]) -> bool:
    return bool(lib) and str(lib).lower() != "none" and (Path(str(lib)) / RENDER_DIR).is_dir()


def load_atomic_render(lib: Optional[str]) -> Dict[str, AtomicRender]:
    """{atomic tool: AtomicRender} of a library version (empty without atomic_render/).  A file pair that does not load, or whose code fails the static check, is skipped
    (logged, LOAD_ERRORS): a bad override must not break the episodes of its types."""
    if not has_atomic_render(lib):
        return {}
    rdir = Path(os.path.realpath(str(lib))) / RENDER_DIR
    sig = tuple((f.name, f.stat().st_ino, f.stat().st_mtime_ns, f.stat().st_size) for f in sorted(rdir.iterdir()) if f.is_file())
    hit = _LOADED_RENDER.get(str(rdir))
    if hit is not None and hit[0] == sig:
        return hit[1]
    out: Dict[str, Any] = {}
    many: Dict[str, List[AtomicRender]] = {}
    for jf in sorted(rdir.glob("*.json")):
        try:
            r = AtomicRender(jf.with_suffix(".py"), jf)
            err = validate_render_source(r.source)
            if err:
                raise ValueError(err)
            many.setdefault(r.tool, []).append(r)
        except Exception as e:      # noqa: BLE001
            msg = f"{jf}: {type(e).__name__}: {str(e)[:200]}"
            if msg not in LOAD_ERRORS:
                LOAD_ERRORS.append(msg)
                log.warning("atomic render not loaded: %s", msg)
    for t, rs in many.items():
        out[t] = rs[0] if len(rs) == 1 else AtomicRenderGroup(t, rs)          # one entry; several (per-type entries): a group the environment asks for the question's type
    with _LOAD_LOCK:
        _LOADED_RENDER[str(rdir)] = (sig, out)
    return out


__all__ = ["AtomicRender", "load_atomic_render", "has_atomic_render", "validate_render_source", "exec_render_source", "RENDER_DIR", "RENDER_MAX_CHARS", "RENDER_LIMIT_S",
           "register_question", "register_questions", "GeneratedTool", "load_generated", "has_generated", "call_limited", "ToolTimeout", "hx", "api_doc",
           "exec_tool_source", "validate_tool_static", "static_module_check", "run_namespace", "clip_output", "truncation_stats", "TRUNC_MARK", "scipy_available", "task_key", "GEN_DIR", "CALL_LIMIT_S", "OUTPUT_LIMIT", "OBS_FORMAT", "ERROR_TEXT", "API_NAMES", "FORBIDDEN_NAMES", "retsam_dir", *API_NAMES]

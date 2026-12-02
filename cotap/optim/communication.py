"""Communication between the tool optimizer and the policy optimizer: round 1 in parallel, round 2 sequential (tool side first), an optional third turn, a program merge and memory-card lines.

The module holds the system prompt, the reply validators, one conversation per optimizer (a resumed session), the merge, the conversion of the final operations into tool-optimizer actions and
pilot instructions, and the ``Communication`` object the training loop calls.  The language-model call is injected, so tests can replace it.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from cotap.optim import ledger as ledger_mod
from cotap.optim.ledger import typ

# The two sides are named "harness" (the tool optimizer) and "model" (the policy optimizer) in the protocol: the names appear in the prompts and in the JSON the optimizers exchange.
QUERY_CAP = 5                 # queries per side per round
TOOL_OP_CAP = 3               # tool operations per step

#: call(system, user, tag, resume) -> (reply text or None, {"session_id": ..., "row": usage row})
SessionCall = Callable[[str, str, str, Optional[str]], Tuple[Optional[str], Dict[str, Any]]]


def parse_json(text):
    """the first JSON object in ``text`` (fences allowed) -> (object, None), or (None, error)"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
            if isinstance(obj, dict):
                return obj, None
        except Exception:
            continue
    return None, "reply is not a JSON object"


# ------------------------------------------------------------------------------------------------ system prompts
#: the system prompt shared by both optimizers; the tokens (<SIDE>, <USE>, ...) are filled by ``system_prompt``
_PROMPT_TEMPLATE = "\n".join([
    'You are the <SIDE> OPTIMIZER in a co-evolution system that improves a small vision-language agent (the "4B") for ophthalmology multiple-choice questions. Reply with JSON only, one JSON object per turn, no text outside it.',
    '',
    'SETTING. The 4B answers multiple-choice questions about one retinal image (CFP = colour fundus photograph, OCT, UWF = ultra-widefield). It may call tools from a tool library (each prints text about the image), then it finalizes an answer. A question TYPE is its family plus modality, for example "T4 CFP". In every training step the 4B answers <BATCH> questions, <ROLLOUTS> sampled answers each, with the tool library of that step. After the answers are in, two optimizers work:',
    ' - the HARNESS optimizer maintains the tool library the 4B calls;',
    ' - the MODEL optimizer teaches the 4B.',
    'Your chosen operations are carried out by the program after this conversation (a harness change is built, checked and tried on validation questions, and adopted only if the 4B does better; <USE>). You read facts, communicate with the other optimizer, and choose operations. The chosen operations are the output. You are the <SIDE> optimizer.',
    '',
    'WHAT YOU SEE. A ledger of facts built by a program from this step\'s answers. The program never labels problems, assigns owners or suggests operations; finding the problems is your job. Ledger guide: it opens with step accuracy, counts of all-right / mixed / all-wrong questions, accuracy per type and a tool code legend. Each question that is not all-right prints Qn, type, question text (first 70 characters), options, the correct option(s), n/<ROLLOUTS> right, then one line per distinct chosen answer (letters; "none" = no valid answer; count x; RIGHT flag) followed by how many of those answers called each tool (codes in the legend; generated tools appear under their full name). On an answer line the tools are listed with the number of answers that called each, joined by " > " in order of the mean position of their first call; then "turns" (mean number of turns), "repeat N" (answers that called one tool 2+ times; only if N>0) and "skipped X" (mean calls named in a turn but not run; only if >0). Near the top, one line per type starting "<type> offered:" lists EVERY tool offered on that type this step with the share of that type\'s answers that called it (0% included), rarest first; a line follows the legend counting calls to names that are not tools. All-right questions are one line. Qn numbers are used in queries. The ledger ends with the memory cards and the card lines the optimizers wrote at the previous step (if any).',
    '',
    'QUERIES. At most 5 per round, one per turn. A query turn is exactly',
    '{"query": {"name": "<name>", "args": {...}, "why": "<one sentence>"}}',
    ' rollout {"q": n, "j": 1..<ROLLOUTS>}: the full trajectory of answer j of question Qn (tool calls, tool text, any free text, the final answer). j counts the <ROLLOUTS> answers in the order the ledger lists them: RIGHT groups first, then larger groups first, in ledger line order.',
    ' compare {"q": n}: one right and one wrong answer of Qn side by side (optional arg "wrong": letters of the wrong group wanted).',
    ' tool_output {"q": n, "tool": "<tool>"}: the text that tool showed on Qn, plus the evidence reader\'s opinion (an automatic reader, ~87% agreement with a reference reader): the option with the highest support and its value. It also works for a tool that no answer called on Qn: it then shows the stored output of that tool on Qn, which no answer saw.',
    ' tool_stats {"tool": "<tool>", "type": "<type>"}: for this step and earlier steps separately: share of answers that called the tool, accuracy when called vs not, and accuracy when called vs not within the same question.',
    ' type_errors {"type": "<type>"}: every wrong answer of the type, this step and earlier steps: "correct -> chosen" with counts.',
    ' uncalled {"type": "<type>"}: for the wrong questions of the type this step (at most 8, most wrong answers first), each offered tool that none of the <ROLLOUTS> answers, or only one of them, called on that question, with that tool\'s stored output text (truncated to 300 characters) and the evidence reader\'s opinion line as in tool_output.',
    ' card {"name": "<tool or type>"}: a memory card. Cards are built by the program from earlier steps only (facts), and may carry short lines earlier optimizers wrote.',
    'Tool args take the codes or full names used in the ledger; type args look like "T4 CFP".',
    '',
    "THE HARNESS OPTIMIZER'S LEVERS (op names). At most 3 harness operations per step: list your operations in rank order, best first; if more tasks are agreed, rank them and keep the top 3, the rest are dropped and recorded. Library changes are tried by the 4B on validation questions of the target type; a change is adopted only if the 4B does better with it there; an adopted change is live from the NEXT step.",
    ' generate: a new tool for ONE question type: code that computes measurements from the image. Inputs the code may use: CFP: the image, crops / enhancement, optic-disc and fovea boxes, RetSAM masks, fundus CLIP; OCT and UWF: the image, crops and enhancement. details: {"spec": "what it computes, from which inputs, and exactly what text it prints"}.',
    ' modify: change the code of an existing GENERATED tool (name starts with gen_). details: {"tool": "gen_...", "spec": "..."}.',
    ' render: change how an atomic tool\'s output text is written (layout, field names, tags; not what is measured). details: {"tool": "...", "spec": "..."}.',
    ' describe: change a tool\'s description, facts only. details: {"tool": "...", "text": "<new description>"}.',
    ' hide: hide a tool on one type (the op\'s "type"). details: {"tool": "..."}.',
    ' delete: delete a tool from the library (op "type" is "all"). details: {"tool": "..."}.',
    'THE MODEL OPTIMIZER\'S LEVERS. Each is a PILOT INSTRUCTION for ONE question of this step: a hint and a number k of extra answers (pilot answers) to that question (the program makes the 4B generate them with your hint in view; they are scored like all the others and join that question\'s answers in this step\'s training update, which is computed with the hint left out of the 4B\'s input, so the 4B is trained to produce those answers without the hint). details: {"q": n, "k": 1..4, "tools": ["<tool>", ...], "hint": "<text>"}, and for judge also "from_rollout": j. "q" is the number n of the question Qn in the ledger; the operation\'s "type" is that question\'s type. The k of all instructions on one question add up to at most <PER_Q>, and all k of a step to at most <PER_STEP>.<EXPAND>',
    ' explore: steer the 4B toward a suitable tool it rarely uses. The hint is inserted after the question, and the pilot answers are generated from the start (they may call tools). tools[0] is the tool to steer toward (name it).',
    ' route: change which tools the 4B calls, in what order, and when it stops and answers. The hint is inserted after the question, and the pilot answers are generated from the start (they may call tools).',
    ' judge: keep the tool calls and change the judgement made from their evidence. "from_rollout" is the j (as in the rollout query) of a WRONG answer of Qn that called at least one tool; the pilot answers continue that answer from right after its last tool output with the hint added there, make no further tool calls, and give their own judgement and final answer.',
    '',
    '<RULES>',
    'CONFLICT RULES (exactly two, enforced by the program).',
    '<CONFLICT>',
    'TASKS. Every operation must be executable exactly as written. "Check first, then maybe" is not a task: if you need evidence, query now, before you propose.',
    "OWNERSHIP. There is no default owner of any problem. Either side may propose operations on anything with its own levers, and may ask the other side to use the other side's levers (a request). Seek agreement in the communication. An unresolved disagreement does not block anything: both sides' operations run unless their own author withdraws them, <GATE>; the disagreement is only recorded.",
    '',
    'OBJECT FORMATS.',
    'Operation: {"id": "H1" (harness) or "M1" (model), "type": "T4 CFP", "op": "<op name>", "problem": "what problem it addresses", "evidence": "what you saw: question numbers, query results, numbers", "details": {...}}  (a final operation that carries out an accepted request also has "from_request": "<request id>").',
    'Request: {"id": "HR1" or "MR1", "to": "harness|model", "request": "an executable ask for the other side\'s lever", "relates_to": "<operation id>" or null}.',
    'ROUND-1 REPLY: {"analysis": "<=600 chars: what you concluded", "operations": [...], "requests": [...]}   (empty lists are allowed).',
    'ROUND-2 REPLY: {"responses": [{"to": "<id of an operation or request of the other side>", "answer": "agree|modify|reject", "detail": "reason / how"}, ...], "final_operations": [...], "open_disagreements": [{"with": "<id>", "why": "..."}], "dropped_for_cap": ["<ids of agreed tasks left out because of the 3-operation cap>"]} (dropped_for_cap is optional, harness only). The harness responds to every operation and request in the model side\'s round-1 plan; the model side responds to every FINAL operation of the harness and every request in its round-1 plan. Requests you accept must appear in your final_operations (with from_request).',
    'THIRD-TURN REPLY (harness only, response only): {"responses": [{"to": "<id of a FINAL operation of the model side>", "answer": "agree|reject", "detail": "..."}, ...], "withdraw": ["<id of one of your own final operations>", ...], "open_disagreements": [{"with": "<id>", "why": "..."}]}. It cannot add or change operations.',
    'MEMORY-LINE REPLY: {"card_lines": [{"card": "<tool or type>", "text": "<=220 chars, facts with numbers>"}]}  (1 or 2 lines).',
    '',
    "PROTOCOL. Round 1: both sides in parallel; each may query up to 5 times, then proposes operations (type, the problem with the evidence you saw, operation details) and may make requests of the other side. Round 2 is sequential. The harness side goes first: it sees the model side's round-1 plan, answers every proposal and request, may query up to 5 more times, and states its FINAL operations. Then the model side sees the harness's responses and FINAL operations, answers every harness final operation and request, may query up to 5 more times, and states its FINAL operations. If disagreements remain, the harness side gets one more turn, response only: it may agree or reject the model side's final operations and withdraw its own, but cannot add operations. The program merges the result into a joint plan: an operation runs unless its own author withdrew it (or a conflict rule applies); disagreements are recorded. Then each side writes 1-2 memory-card lines. Choose only operations you judge worth doing; each must be concrete and justified by what you saw.",
])

#: the lines that differ between the two optimizers
_SIDE_TEXT = {
    "harness": {
        "use": 'a note is tested on one question and, if it passes, used to teach the 4B',
        "rules": "NOTE RULES. A note is at most 400 characters. A note may not state the answer to any question (it gives a general conditional reading or procedure for the type, not an answer; do not cite question numbers in it).\nTIMING. A note may address only content that actually appears in this step's answers. The harness's changes this step take effect from the next step, so this step's answers do not contain them.",
        "conflict": ' (a) Every tool in a note\'s "tools" must appear in this step\'s answers (called by at least one answer this step). For explore, the target tool must at least be OFFERED on that type this step.\n (b) Deleting or hiding a tool that the model side teaches this step (a note lists it) is postponed one step.',
        "gate": 'and verification and the gate decide later',
    },
    "model": {
        "use": "a pilot instruction makes the 4B generate extra answers to its question with your hint in view, and those answers join the question's other answers in this step's training update",
        "rules": "HINT RULES. A hint is at most 400 characters. A hint may not state the answer to the question or cite question numbers (it gives a general conditional reading or procedure for the type, not an answer).\nTIMING. A hint may address only content that actually appears in this step's answers. The harness's changes this step take effect from the next step, so this step's answers do not contain them.",
        "conflict": ' (a) Every tool in an instruction\'s "tools" must appear in this step\'s answers (called by at least one answer this step). For explore, the target tool must at least be OFFERED on that type this step.\n (b) Deleting or hiding a tool that the model side\'s pilot instructions use this step (an instruction lists it) is postponed one step.',
        "gate": 'and the gate (harness changes) and the scores of the answers decide later',
    },
}

_EXPAND_SENTENCE = (" The program also applies each instruction's hint to more answers of the same type in this step (explore / route: one extra answer to each other question of that type; judge: one "
                    "continued answer per question of that type, from a wrong answer, not the cited one, that called one of the instruction's tools), within the same per-question and per-step limits.")


def system_prompt(side: str, batch: int, rollouts: int, pilot: Mapping[str, Any]) -> str:
    """the system prompt of one optimizer (``side``: "harness" or "model").  ``batch`` questions per step with ``rollouts`` answers each; ``pilot``: {"per_q", "per_step", "expand"} (the limits on pilot answers)."""
    t = _SIDE_TEXT[side]
    text = _PROMPT_TEMPLATE
    for token, value in (("<SIDE>", side.upper()), ("<USE>", t["use"]), ("<RULES>", t["rules"]), ("<CONFLICT>", t["conflict"]), ("<GATE>", t["gate"]),
                         ("<EXPAND>", _EXPAND_SENTENCE if pilot.get("expand") else ""), ("<BATCH>", str(batch)), ("<ROLLOUTS>", str(rollouts)),
                         ("<PER_Q>", str(int(pilot["per_q"]))), ("<PER_STEP>", str(int(pilot["per_step"])))):
        text = text.replace(token, value)
    return text


# ------------------------------------------------------------------------------------------------ operation checks
class Ctx:
    """what the checks of one step know: the step's types, the offered and called tools, the pilot limits and the library's generated tools"""

    def __init__(self, run, s, pilot: Optional[Mapping[str, Any]] = None, gen_tasks: Optional[Mapping[str, str]] = None):
        self.run, self.s = run, s
        self.types = set(run.types(s))
        self.lib = set(run.tools_offered(s))
        self.called = set(run.tools_called(s))
        self.off_type = {ty: set(run.tools_offered(s, ty)) for ty in self.types}
        self.gen = {t for t in self.lib if t.startswith("gen_")}
        self.pilot = {"per_q": int(pilot["per_q"]), "per_step": int(pilot["per_step"]), "expand": bool(pilot.get("expand"))} if pilot else None
        self.gen_tasks = dict(gen_tasks or {})

    def tool(self, x):
        try:
            return self.run.norm_tool(x)
        except ValueError as e:
            raise ValueError(str(e)[:120])


TOOL_OPS = {"generate", "modify", "render", "describe", "hide", "delete"}
POLICY_OPS = {"explore", "route", "judge"}
BAD_NOTE = re.compile(r"\bQ\d+\b|E_T\d|the (correct )?answer is|correct answer", re.I)


def _id_and_fields(side, op):
    """the checks both sides share: id format, required keys, details object, problem / evidence length -> (errors, id, fields)"""
    pre = "H" if side == "harness" else "M"
    i = str(op.get("id", ""))
    er = []
    if not re.fullmatch(pre + r"\d+", i):
        er.append(f"operation id {i!r} must look like {pre}1, {pre}2 ...")
    for k in ("type", "op", "problem", "evidence", "details"):
        if k not in op:
            er.append(f"{i}: missing {k}")
    if er:
        return er, i, None
    o, ty, d = op["op"], op["type"], op["details"]
    if not isinstance(d, dict):
        return er + [f"{i}: details must be an object"], i, None
    if len(str(op["problem"])) < 15 or len(str(op["evidence"])) < 15:
        er.append(f"{i}: problem and evidence must be concrete")
    return er, i, (o, ty, d)


def check_tool_op(c, op):
    er, i, f = _id_and_fields("harness", op)
    if f is None:
        return er
    o, ty, d = f
    if o == "delete":
        if ty != "all":
            er.append(f'{i}: delete has type "all"')
    elif ty not in c.types:
        er.append(f"{i}: type {ty!r} is not a type of this step: {sorted(c.types)}")
    if o not in TOOL_OPS:
        return er + [f"{i}: harness op must be one of {sorted(TOOL_OPS)}"]
    if o == "generate":
        if len(str(d.get("spec", ""))) < 40:
            er.append(f"{i}: generate needs details.spec (>=40 chars: inputs, computation, printed text)")
        return er
    try:
        t = c.tool(d.get("tool", ""))
    except ValueError as e:
        return er + [f"{i}: details.tool: {e}"]
    if t not in c.lib:
        er.append(f"{i}: tool {t} is not in the library of this step")
    if o == "modify" and t not in c.gen:
        er.append(f"{i}: modify applies to a generated tool (gen_...) only; use render or describe for atomic tools")
    if o == "render" and t in c.gen:
        er.append(f"{i}: render applies to an atomic tool; use modify for gen_ tools")
    if o in ("modify", "render") and len(str(d.get("spec", ""))) < 30:
        er.append(f"{i}: {o} needs details.spec (>=30 chars)")
    if o == "describe" and len(str(d.get("text", ""))) < 30:
        er.append(f"{i}: describe needs details.text (the new description)")
    if o == "hide" and ty in c.off_type and t not in c.off_type[ty]:
        er.append(f"{i}: tool {t} is not offered on {ty}")
    return er


def check_policy_op(c, op):
    if not isinstance(op, dict):
        return ["operation is not an object"]
    er, i, f = _id_and_fields("model", op)
    if f is None:
        return er
    o, ty, _d = f
    if ty not in c.types:
        er.append(f"{i}: type {ty!r} is not a type of this step: {sorted(c.types)}")
    if o not in POLICY_OPS:
        return er + [f"{i}: model op must be one of {sorted(POLICY_OPS)}"]
    return er + pilot_op_errors(c, op)


def check_op(c, side, op):
    if not isinstance(op, dict):
        return ["operation is not an object"]
    return check_tool_op(c, op) if side == "harness" else check_policy_op(c, op)


def check_requests(side, reqs, ops):
    er = []
    pre = "HR" if side == "harness" else "MR"
    other = "model" if side == "harness" else "harness"
    ids = {o.get("id") for o in ops if isinstance(o, dict)}
    for r in reqs:
        if not isinstance(r, dict) or not re.fullmatch(pre + r"\d+", str(r.get("id", ""))):
            er.append(f"request id must look like {pre}1")
            continue
        if r.get("to") != other:
            er.append(f'{r["id"]}: "to" must be "{other}"')
        if len(str(r.get("request", ""))) < 25:
            er.append(f'{r["id"]}: request must be a concrete executable ask')
        if r.get("relates_to") not in (None, *ids):
            er.append(f'{r["id"]}: relates_to must be null or one of your operation ids')
    return er


def _op_cap_error(side, ops, final):
    if side == "harness" and len(ops) > TOOL_OP_CAP:
        if final:
            return f"cap: at most 3 harness operations per step (you listed {len(ops)}); rank them, keep the top 3 best first, and name the dropped ids in dropped_for_cap"
        return f"cap: at most 3 harness operations per step (you listed {len(ops)}); rank them and keep the top 3, best first"
    return None


def validate_r1(c, side, o):
    if "operations" not in o or "requests" not in o:
        return ['round-1 reply needs "analysis", "operations" and "requests"']
    if not isinstance(o["operations"], list) or not isinstance(o["requests"], list):
        return ["operations and requests must be lists"]
    er = [e for op in o["operations"] for e in check_op(c, side, op)]
    cap = _op_cap_error(side, o["operations"], False)
    if cap:
        er.append(cap)
    ids = [op.get("id") for op in o["operations"] if isinstance(op, dict)]
    if len(ids) != len(set(ids)):
        er.append("duplicate operation ids")
    return er + check_requests(side, o["requests"], o["operations"])


def validate_r2(c, side, o, need, req_ids):
    if not all(k in o for k in ("responses", "final_operations", "open_disagreements")):
        return ['reply needs "responses", "final_operations", "open_disagreements"']
    if not all(isinstance(o[k], list) for k in ("responses", "final_operations", "open_disagreements")):
        return ["responses, final_operations, open_disagreements must be lists"]
    er = [e for op in o["final_operations"] for e in check_op(c, side, op)]
    cap = _op_cap_error(side, o["final_operations"], True)
    if cap:
        er.append(cap)
    ids = [op.get("id") for op in o["final_operations"] if isinstance(op, dict)]
    if len(ids) != len(set(ids)):
        er.append("duplicate operation ids")
    got = {}
    for r in o["responses"]:
        if not isinstance(r, dict) or r.get("answer") not in ("agree", "modify", "reject") or r.get("to") not in need:
            er.append(f"bad response {str(r)[:100]}: need to in {need} and answer agree|modify|reject")
            continue
        got[r["to"]] = r
    for n in need:
        if n not in got:
            er.append(f"no response to {n}")
    for n in {op.get("from_request") for op in o["final_operations"] if isinstance(op, dict) and op.get("from_request")}:
        if n not in req_ids:
            er.append(f"from_request {n} is not a request of the other side")
    return er


def validate_r3(o, need, own_ids):
    if not all(k in o for k in ("responses", "withdraw", "open_disagreements")):
        return ['reply needs "responses", "withdraw", "open_disagreements"']
    if "final_operations" in o and o["final_operations"]:
        return ["the third turn cannot add or change operations; use responses, withdraw, open_disagreements"]
    er = []
    got = set()
    for r in o["responses"] if isinstance(o["responses"], list) else []:
        if not isinstance(r, dict) or r.get("answer") not in ("agree", "reject") or r.get("to") not in need:
            er.append(f"bad response {str(r)[:100]}: need to in {need} and answer agree|reject")
            continue
        got.add(r["to"])
    for n in need:
        if n not in got:
            er.append(f"no response to {n}")
    if not isinstance(o["withdraw"], list) or any(w not in own_ids for w in o["withdraw"]):
        er.append(f"withdraw must list ids among your final operations {own_ids}")
    return er


def validate_lines(run, o):
    if not isinstance(o.get("card_lines"), list) or not 1 <= len(o["card_lines"]) <= 2:
        return ["card_lines must be a list of 1 or 2 lines"]
    er = []
    for line in o["card_lines"]:
        try:
            if not isinstance(line, dict):
                raise ValueError("line is not an object")
            _card_name(run, str(line.get("card", "")))
            text = str(line.get("text", ""))
            if not 20 <= len(text) <= 280:
                er.append(f"line text has {len(text)} characters; it must be 20..280 (shorten it, keep the numbers)")
            if not re.search(r"\d", text):
                er.append("line text must include numbers")
            if re.search(r"\bQ\d+\b", text):
                er.append("do not cite question numbers (Qn means something only inside one step)")
        except ValueError as e:
            er.append(str(e)[:150])
    return er


def _card_name(run, name: str) -> str:
    """the canonical name of a card: a type ("T4 CFP") or a tool"""
    return run.norm_type(name) if re.match(r"(?i)^t\d\s*(cfp|oct|uwf)$", name) else run.norm_tool(name)


# ------------------------------------------------------------------------------------------------ pilot instructions: the policy side's operations
def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def pilot_op_errors(c, op):
    """the checks of one policy operation: details {"q": n, "k": 1..per_q, "tools": [...], "hint": str} and, for judge, "from_rollout": j.  q is a question of this step with recorded answers and
    the operation's type is that question's type; judge cites a WRONG answer of that question that called at least one executed tool; explore / route take no from_rollout; the hint is 1..400
    characters without question numbers or an answer statement; the tools follow conflict rule (a)."""
    er = []
    i = str(op.get("id", ""))
    o, ty, d = op["op"], op["type"], op["details"]
    per_q = int(c.pilot["per_q"])
    hint = d.get("hint")
    if not isinstance(hint, str) or not 1 <= len(hint) <= 400:
        er.append(f"{i}: details.hint must be 1..400 characters (now {len(hint) if isinstance(hint, str) else 'missing'})")
    elif BAD_NOTE.search(hint):
        er.append(f"{i}: the hint must not cite question numbers or state an answer")
    k = d.get("k")
    if not _is_int(k) or not 1 <= k <= per_q:
        er.append(f"{i}: details.k must be an integer 1..{per_q} (the number of pilot answers), not {k!r}")
    qn = d.get("q")
    es = []
    if not _is_int(qn):
        er.append(f"{i}: details.q must be the integer n of a question Qn of this step, not {qn!r}")
    else:
        try:
            _n, qid = c.run.qid_of(c.s, qn)
        except ValueError as e:
            er.append(f"{i}: details.q: {e}")
        else:
            es = c.run.ordered(c.s, qid)
            if not es:
                er.append(f"{i}: Q{qn} has no recorded answers in this step")
            elif typ(es[0]) != ty:
                er.append(f"{i}: Q{qn} is a {typ(es[0])} question; the operation's type is {ty!r}")
    j = d.get("from_rollout")
    if o == "judge":
        if not _is_int(j) or es and not 1 <= j <= len(es):
            er.append(f"{i}: judge needs details.from_rollout = the integer j (1..{len(es) or 'the number of answers'}) of a wrong answer of Q{qn} that called a tool")
        elif es:
            e = es[j - 1]
            if e.get("strict_exact"):
                er.append(f"{i}: from_rollout j={j} of Q{qn} is a RIGHT answer; a judge instruction continues a WRONG answer")
            elif not any(obs_real_flags(e)):
                er.append(f"{i}: from_rollout j={j} of Q{qn} called no tool (no tool output to continue after)")
    elif j is not None:
        er.append(f"{i}: only judge takes details.from_rollout")
    tools = d.get("tools")
    if not isinstance(tools, list) or not tools:
        er.append(f"{i}: details.tools must be a non-empty list")
        return er
    for pos, t in enumerate(tools):
        try:
            t = c.tool(t)
        except ValueError as e:
            er.append(f"{i}: details.tools: {e}")
            continue
        if o == "explore" and pos == 0:
            if ty in c.off_type and t not in c.off_type[ty]:
                er.append(f"{i}: rule (a): explore target {t} is not offered on {ty} this step")
        elif t not in c.called:
            er.append(f"{i}: rule (a): tool {t} did not appear in any answer this step")
    return er


def obs_real_flags(e):
    """per observation of a trajectory record: does it hold the output of an executed tool?  (The import is local so that this module loads without the rollout stack.)"""
    from cotap.train.rollout_access import NOT_REAL_TOOL, obs_real_from_record

    if e.get("gen_tokens"):                       # a training record: an observation follows every generated turn but the last
        return obs_real_from_record(e)
    return [any(t.get("name") and t.get("kind") not in NOT_REAL_TOOL and int(t.get("turn") or 0) > 0 for t in e.get("turns") or [])]


PILOT_CAP_PREFIXES = ("cap: the k of the instructions on Q", "cap: all k of the step")


def pilot_budget_errors(c, ops):
    """the budgets over a policy reply's operations: the k of the instructions on one question add up to <= per_question, all k of the step to <= per_step.  The messages start with "cap:" (``Agent.ask``
    keeps a reply whose only errors are cap errors after the retry; ``pilot_trim`` then cuts the surplus)."""
    per_q, per_step = int(c.pilot["per_q"]), int(c.pilot["per_step"])
    by_q: Dict[Any, int] = collections.Counter()
    total = 0
    for op in ops:
        d = op.get("details") if isinstance(op, dict) else None
        if isinstance(d, dict) and _is_int(d.get("k")) and _is_int(d.get("q")):
            by_q[d["q"]] += d["k"]
            total += d["k"]
    er = [f"cap: the k of the instructions on Q{q} add up to {n}; at most {per_q} pilot answers per question (lower a k or drop an instruction)" for q, n in sorted(by_q.items()) if n > per_q]
    if total > per_step:
        er.append(f"cap: all k of the step add up to {total}; at most {per_step} pilot answers per step (lower some k or drop instructions)")
    return er


def pilot_trim(ops, per_q: int, per_step: int):
    """-> (kept operations, log): the budgets enforced on the instructions of a reply that still exceeded them after the retry.  In the listed order every instruction gets
    k' = min(k, what is left on its question, what is left in the step); k' < k is written into a copy of the operation, k' = 0 drops it.  The log names every change."""
    left_q: Dict[Any, int] = collections.defaultdict(lambda: per_q)
    left = per_step
    kept, log = [], []
    for op in ops:
        d = dict(op.get("details") or {})
        q, k = d.get("q"), d.get("k")
        if not (_is_int(q) and _is_int(k)):
            kept.append(op)
            continue
        k2 = max(0, min(k, left_q[q], left))
        if k2 != k:
            log.append({"id": op.get("id"), "q": q, "k_asked": k, "k_kept": k2})
        if k2 <= 0:
            continue
        left_q[q] -= k2
        left -= k2
        kept.append(op if k2 == k else dict(op, details=dict(d, k=k2)))
    return kept, log


def model_pilots(run, s, ops) -> List[Dict[str, Any]]:
    """the final policy operations -> the pilot instructions of the generation stage: {id, op, type, q, qid, k, hint, tools, from_rollout (judge: the j of the cited answer; None otherwise),
    source ({"uid", "session_id"} of that answer; None otherwise), problem, evidence}.  ``from_rollout`` counts in the order of ``Ledger.ordered``."""
    out = []
    for op in ops:
        d = op.get("details") or {}
        _n, qid = run.qid_of(s, d["q"])
        j = d.get("from_rollout") if op["op"] == "judge" else None
        src = None
        if j is not None:
            e = run.ordered(s, qid)[int(j) - 1]
            src = {"uid": str(e["uid"]), "session_id": int(e["session_id"])}
        out.append({"id": op["id"], "op": op["op"], "type": op["type"], "q": int(d["q"]), "qid": qid, "k": int(d["k"]), "hint": str(d["hint"]), "tools": [run.norm_tool(t) for t in d.get("tools") or []],
                    "from_rollout": None if j is None else int(j), "source": src, "problem": str(op.get("problem") or ""), "evidence": str(op.get("evidence") or "")})
    return out


# ------------------------------------------------------------------------------------------------ round instructions
R1_INTRO = "ROUND 1 of 2."
R2_TOOL_INTRO = "ROUND 2 of 2 (you go first). Answer every operation and request in the model side's round-1 plan, optionally query, then give your FINAL operations."
R2_POLICY_INTRO = "ROUND 2 of 2 (you go second). Answer every FINAL operation of the harness and every request in its round-1 plan, optionally query, then give your FINAL operations."
MEM_PROMPT = ("STEP DONE. The program merged both final plans. Joint plan (id, op, type, status):\n{summary}\nWrite 1 or 2 short lines for future memory cards: facts a future optimizer should know about a tool or a type, with numbers, from this step "
              "(what you saw or decided and why). Do not cite question numbers (Qn has meaning only inside this step): use counts, rates, tool names, type names and what was decided. Reply with the MEMORY-LINE REPLY JSON.")


def third_turn_prompt(open_before: Sequence[str], need3: Sequence[str], own3: Sequence[str]) -> str:
    return ("THIRD TURN (harness only; no queries; response only). Open items detected by the program:\n- " + "\n- ".join(open_before)
            + f"\nReply with the THIRD-TURN REPLY JSON: agree or reject EVERY final operation of the model side ({list(need3)}), optionally withdraw some of your own final operations ({list(own3)}), and list the disagreements that remain open. You cannot add or change operations.")


# ------------------------------------------------------------------------------------------------ shape checks and the validators the protocol uses
_GEN_NAME = re.compile(r"^gen_(T\d)_(CFP|OCT|UWF)_s\d+")
_MODALITY_PREFIX = {"cfp_": "CFP", "oct_": "OCT", "uwf_": "UWF"}


def _is_str(x):
    return isinstance(x, str)


def shape_ops(ops, who):
    """type-check an operation list before the validators use its fields in membership or hash operations (a list-valued type or id would raise there) -> error strings"""
    if not isinstance(ops, list):
        return [f"{who} must be a list"]
    er = []
    for k, op in enumerate(ops):
        if not isinstance(op, dict):
            er.append(f"{who}[{k}] is not an object")
            continue
        for key in ("id", "type", "op", "problem", "evidence"):
            if key in op and not _is_str(op[key]):
                er.append(f"{who}[{k}].{key} must be a string")
        if op.get("from_request") is not None and not _is_str(op.get("from_request")):
            er.append(f"{who}[{k}].from_request must be a string")
        if "details" in op:
            d = op["details"]
            if not isinstance(d, dict):
                er.append(f"{who}[{k}].details must be an object")
                continue
            for key in ("tool", "text", "spec", "note"):
                if key in d and not _is_str(d[key]):
                    er.append(f"{who}[{k}].details.{key} must be a string")
            if "tools" in d and not (isinstance(d["tools"], list) and all(_is_str(t) for t in d["tools"])):
                er.append(f"{who}[{k}].details.tools must be a list of strings")
    return er


def _shape_list_of_objects(o, key, strs, nullable=()):
    """a list of objects whose fields in ``strs`` must be strings when present (null only for ``nullable`` ones): the fields the protocol later slices, joins or compares"""
    if key not in o:
        return []
    v = o[key]
    if not isinstance(v, list):
        return [f"{key} must be a list"]
    er = []
    for k, x in enumerate(v):
        if not isinstance(x, dict):
            er.append(f"{key}[{k}] is not an object")
            continue
        for f in strs:
            if f in x and not _is_str(x[f]) and not (f in nullable and x[f] is None):
                er.append(f"{key}[{k}].{f} must be a string")
    return er


def shape_reply(o, kind):
    """kind: r1 | r2 | r3 | lines"""
    if not isinstance(o, dict):
        return ["reply is not a JSON object"]
    er = []
    if kind == "r1":
        er += shape_ops(o["operations"], "operations") if "operations" in o else []
        er += _shape_list_of_objects(o, "requests", ("id", "to", "request", "relates_to"), nullable=("relates_to",))
    if kind == "r2":
        er += shape_ops(o["final_operations"], "final_operations") if "final_operations" in o else []
    if kind in ("r2", "r3"):
        er += _shape_list_of_objects(o, "responses", ("to", "answer", "detail")) + _shape_list_of_objects(o, "open_disagreements", ("with", "why"))
    if kind == "r3" and "withdraw" in o and not (isinstance(o["withdraw"], list) and all(_is_str(x) for x in o["withdraw"])):
        er.append("withdraw must be a list of strings")
    if kind == "r2" and "dropped_for_cap" in o and not (isinstance(o["dropped_for_cap"], list) and all(_is_str(x) for x in o["dropped_for_cap"])):
        er.append("dropped_for_cap must be a list of strings")
    if kind == "lines":
        if "card_lines" in o and not isinstance(o["card_lines"], list):
            er.append("card_lines must be a list")
        er += _shape_list_of_objects(o, "card_lines", ("card", "text"))
    return er


def gen_task(c, tool):
    """the question type a generated tool serves: the library state if the loop gave it, else the type in its name (gen_T4_CFP_s2)"""
    t = c.gen_tasks.get(tool)
    if t:
        return t
    m = _GEN_NAME.match(tool)
    return f"{m.group(1)} {m.group(2)}" if m else None


def tool_modality(c, tool):
    g = gen_task(c, tool)
    if g:
        return g.split()[1]
    return next((m for p, m in _MODALITY_PREFIX.items() if tool.startswith(p)), None)


def harness_target_errors(c, ops):
    """a tool operation keeps the type it names: modify -> the generated tool serves ONE type, which must be the operation's type; render / hide -> the tool's modality must be the type's"""
    er = []
    for op in ops:
        if not (isinstance(op, dict) and _is_str(op.get("op")) and _is_str(op.get("type")) and isinstance(op.get("details"), dict) and _is_str(op["details"].get("tool"))):
            continue
        try:
            tool = c.tool(op["details"]["tool"])
        except ValueError:
            continue
        i, ty = op.get("id"), op["type"]
        if op["op"] == "modify":
            g = gen_task(c, tool)
            if g and g != ty:
                er.append(f"{i}: {tool} is a generated tool for {g} (a generated tool serves ONE question type); modify it with type {g!r}, not {ty!r}")
        if op["op"] in ("render", "hide") and ty != "all":
            m = tool_modality(c, tool)
            if m and ty.split()[-1] != m:
                er.append(f"{i}: {tool} is a {m} tool; {op['op']} cannot apply to type {ty!r}")
    return er


def _safe(f, *a):
    try:
        return f(*a)
    except Exception as e:      # noqa: BLE001  (a malformed reply is a validation error that goes through the retry, never an exception out of the communication step)
        return [f"malformed reply ({type(e).__name__}: {str(e)[:100]})"]


def v_r1(c, side, o):
    er = shape_reply(o, "r1")
    if er:
        return er
    er = _safe(validate_r1, c, side, o)
    if side == "harness" and not er:
        er = _safe(harness_target_errors, c, o.get("operations") or [])
    if side == "model" and not er:
        er = _safe(pilot_budget_errors, c, o.get("operations") or [])
    return er


def v_r2(c, side, o, need, req_ids):
    er = shape_reply(o, "r2")
    if er:
        return er
    er = _safe(validate_r2, c, side, o, need, req_ids)
    if side == "harness" and not er:
        er = _safe(harness_target_errors, c, o.get("final_operations") or [])
    if side == "model" and not er:
        er = _safe(pilot_budget_errors, c, o.get("final_operations") or [])
    return er


def v_r3(o, need, own_ids):
    return shape_reply(o, "r3") or _safe(validate_r3, o, need, own_ids)


def v_lines(run, o):
    return shape_reply(o, "lines") or _safe(validate_lines, run, o)


# ------------------------------------------------------------------------------------------------ one optimizer's conversation
class Agent:
    """One optimizer's conversation: one session per side per step.  The first user message is the shared overview plus the round instruction; every later call resumes the session and sends only what
    is new, so earlier turns are never re-rendered and the prefix stays cache-stable.  ``call`` is a ``SessionCall``."""

    def __init__(self, side, run, s, ctx, head, outdir, counter, system, call, qcap=QUERY_CAP):
        self.side, self.run, self.s, self.ctx, self.head, self.outdir, self.counter = side, run, s, ctx, head, outdir, counter
        self.system, self.call, self.qcap = system, call, qcap
        self.pending: List[str] = []
        self.queries: List[Dict[str, Any]] = []
        self.failures: List[Dict[str, Any]] = []
        self.exceeded = 0
        self.session = None
        self.history: List[Dict[str, str]] = []
        self.usage: List[Any] = []
        self.retries = 0
        self.empty_streak = 0
        self.dead = False               # the LLM returned nothing twice in a row: stop asking this step
        if outdir is not None:
            Path(f"{outdir}/transcripts").mkdir(parents=True, exist_ok=True)
            open(f"{outdir}/transcripts/system_{side}.txt", "w").write(self.system)

    def _save(self, tag, msg, reply, info, errs):
        with self.counter["lock"]:
            self.counter["n"] += 1
            n = self.counter["n"]
        if self.outdir is None:
            return
        json.dump({"n": n, "tag": tag, "side": self.side, "system": f"see system_{self.side}.txt", "session_id": self.session, "user_message_sent": msg, "reply": reply,
                   "usage": (info or {}).get("row"), "errors": errs},
                  open(f"{self.outdir}/transcripts/{n:03d}_{self.side}_{tag}.json", "w"), indent=1, ensure_ascii=False)
        json.dump(self.history, open(f"{self.outdir}/transcripts/conversation_{self.side}.json", "w"), indent=1, ensure_ascii=False)

    def _send(self, msg, tag):
        text, info = self.call(self.system, msg, f"s{self.s}_{self.side}_{tag}", self.session)
        text = text or ""
        self.empty_streak = 0 if text else self.empty_streak + 1
        if self.empty_streak >= 2:
            self.dead = True
        if (info or {}).get("row") is not None:
            self.usage.append(info["row"])
        if text:
            self.session = (info or {}).get("session_id") or self.session
            self.history += [{"role": "user", "text": msg}, {"role": "assistant", "text": text}]
        return text, info

    def ask(self, now, validate, tag):
        """one turn with a single retry on a malformed reply (a second retry when only the pilot budgets are exceeded) -> (object or None, errors)"""
        errs = []
        first = self.session is None
        msg = (self.head + "\n\n" if first else "") + "".join(x + "\n\n" for x in self.pending) + now
        o = None
        if self.dead:
            self.failures.append({"tag": tag, "errors": ["the LLM returned no reply twice in a row: no more calls this step"]})
            return None, ["no reply"]
        max_attempts, attempt = 2, -1
        while attempt + 1 < max_attempts:
            attempt += 1
            t = tag + ("" if attempt == 0 else "_retry" if attempt == 1 else f"_retry{attempt}")
            self.retries += attempt
            text, rec = self._send(msg, t)
            if text:
                self.pending = []       # the pending messages are delivered as soon as the message that carries them gets any reply, a retry included
            o, e = parse_json(text)
            if e:
                errs = [e]
            else:
                try:
                    errs = validate(o)
                except Exception as ex:     # noqa: BLE001
                    errs = [f"malformed reply ({type(ex).__name__}: {str(ex)[:100]})"]
            self._save(t, msg, text, rec, errs)
            if not errs:
                return o, []
            if self.dead:
                break
            if attempt == 1 and max_attempts == 2 and o is not None and self.side == "model" and getattr(self.ctx, "pilot", None) and all(e.startswith(PILOT_CAP_PREFIXES) for e in errs):
                max_attempts = 3        # still over the pilot budgets after the retry: one more correction request, then the program trims
            if text:                    # a call that returned nothing re-sends the same message
                msg = "YOUR PREVIOUS REPLY WAS INVALID. ERRORS: " + "; ".join(errs[:8]) + "\nReply again with ONE corrected JSON object."
        if o is not None and errs and all(e.startswith("cap:") for e in errs):
            self.failures.append({"tag": tag, "errors": errs, "note": "cap still exceeded after retry; the program keeps the first 3 operations"})
            return o, errs
        self.failures.append({"tag": tag, "errors": errs})
        return None, errs

    def run_round(self, rnd, plan_validator, plan_label, intro):
        used, n_asks, plan = 0, 0, None
        cap = self.qcap

        def val(o, can_query):
            if "query" in o:
                if not can_query:
                    self.exceeded += 1
                    return [f"query budget ({cap}) is used up; reply with your plan now"]
                q = o["query"]
                try:
                    if not isinstance(q, dict):
                        raise ValueError("query must be an object")
                    o["_result"] = self.run.query(self.s, q.get("name"), q.get("args"))
                except ValueError as e:
                    return [f"query error: {e}"]
                except Exception as e:      # noqa: BLE001
                    return [f"query error: {type(e).__name__}: {e}"]
                return []
            return plan_validator(o)

        while plan is None and n_asks < cap + 3 and not self.dead:
            can = used < cap
            n_asks += 1
            now = f"{intro}\nQueries used this round: {used} of {cap}. " + (f"Reply with ONE query or with your {plan_label}." if can else f"The query budget is used up. Reply with your {plan_label} now.")
            o, errs = self.ask(now, lambda x: val(x, can), f"r{rnd}_t{n_asks}")
            if o is None:
                if can:
                    used = cap          # forced to answer with the plan after a failed query turn
                    continue
                break
            if "query" in o:
                used += 1
                q = o["query"]
                self.queries.append({"round": rnd, "n": used, "name": q.get("name"), "args": q.get("args"), "why": q.get("why", ""), "result": o["_result"]})
                self.pending.append(f"QUERY RESULT {used}/{cap}:\n{o['_result']}")
            else:
                plan = o
        return plan


# ------------------------------------------------------------------------------------------------ the merge
def merge(c, p1, p2, p3):
    """the program's joint plan.  An operation runs unless its own author withdrew it, or conflict rule (a) / (b) applies; the other side's stance and all disagreements are recorded."""
    withdrawn = set((p3 or {}).get("withdraw") or [])
    all_tool_ops = p2["harness"].get("final_operations", [])
    finals = {"harness": [op for op in all_tool_ops if op["id"] not in withdrawn], "model": p2["model"].get("final_operations", [])}
    resp = {s: {} for s in ("harness", "model")}
    for s, p in (("harness", p2["harness"]), ("model", p2["model"]), ("harness", p3)):
        for r in ((p or {}).get("responses") or []):
            resp[s][r["to"]] = r
    declared = []
    for s, p in (("harness", p2["harness"]), ("harness", p3), ("model", p2["model"])):
        for d in ((p or {}).get("open_disagreements") or []):
            declared.append({"by": s, **d})
    joint = {"harness": [], "model": []}
    other = {"harness": "model", "model": "harness"}
    model_tools_by_type = collections.defaultdict(set)
    for op in finals["model"]:
        for t in op.get("details", {}).get("tools", []):
            try:
                model_tools_by_type[op["type"]].add(c.tool(t))
            except ValueError:
                pass
    for side in ("harness", "model"):
        for op in finals[side]:
            st = resp[other[side]].get(op["id"])
            notes = []
            blocked = postponed = False
            er = check_op(c, side, op)
            if er:
                blocked = True
                notes += ["blocked by rule (a) or format: " + "; ".join(er)]
            if side == "harness" and op["op"] in ("hide", "delete") and not blocked:
                t = c.tool(op["details"]["tool"])
                mt = set().union(*model_tools_by_type.values()) if op["op"] == "delete" else model_tools_by_type.get(op["type"], set())
                if t in mt:
                    postponed = True
                    notes.append(f"rule (b): the model side teaches {t} this step; {op['op']} postponed one step")
            contested = bool(st and st["answer"] == "reject")
            modified = bool(st and st["answer"] == "modify")
            status = ("BLOCKED (rule a/format)" if blocked else "POSTPONED one step (rule b)" if postponed
                      else "runs" + (f"; other side: {st['answer']}" if st and st["answer"] != "agree" else "; other side: agree" if st else "; other side: no stance"))
            joint[side].append({**op, "other_side_stance": st, "contested": contested, "modification_requested": modified, "rule_notes": notes, "status": status, "executes_this_step": not (blocked or postponed)})
    reqs = []
    for side in ("harness", "model"):
        for r in ((p1[side] or {}).get("requests") or []):
            a = resp[other[side]].get(r["id"])
            ful = [op["id"] for op in finals[other[side]] if op.get("from_request") == r["id"]]
            reqs.append({**r, "from": side, "answer": a, "fulfilled_by": ful,
                         "state": "rejected" if a and a["answer"] == "reject" else (("modified and carried out by " if a and a["answer"] == "modify" else "agreed and carried out by ") + ",".join(ful)) if ful
                         else "agreed/modified but no operation carries it out" if a else "no response"})
    open_items = list(declared)
    for r in reqs:
        if r["state"] != "agreed and carried out by " + ",".join(r["fulfilled_by"]):
            open_items.append({"by": r["to"], "with": r["id"], "why": r["state"] + (": " + r["answer"]["detail"][:200] if r["answer"] else "")})
    for side in ("harness", "model"):
        for op in joint[side]:
            if op["contested"] or op["modification_requested"]:
                open_items.append({"by": other[side], "with": op["id"], "why": f"{op['other_side_stance']['answer']}: {op['other_side_stance']['detail']}"})
    for op in all_tool_ops:
        if op["id"] in withdrawn:
            open_items.append({"by": "harness", "with": op["id"], "why": "withdrawn by the harness in the third turn"})
    return joint, reqs, open_items, resp


def open_items_for_r3(p1, p2m):
    """the open items the tool side can still respond to in the third turn"""
    items = []
    for r in (p2m.get("responses") or []):
        if r["answer"] != "agree":
            items.append(f"model {r['answer']}s {r['to']}: {r.get('detail', '')[:200]}")
    for d in (p2m.get("open_disagreements") or []):
        items.append(f"model declares open: {d.get('with')}: {d.get('why', '')[:200]}")
    r1 = {o["id"]: o for o in (p1["model"].get("operations") or [])}
    ful = {op.get("from_request") for op in (p2m.get("final_operations") or [])}
    for op in (p2m.get("final_operations") or []):
        if op["id"] not in r1 or r1[op["id"]].get("details") != op.get("details") or r1[op["id"]].get("type") != op.get("type") or op.get("from_request"):
            items.append(f"model final operation {op['id']} is new or changed since the model's round-1 plan" + (f" (from request {op['from_request']})" if op.get("from_request") else ""))
    for r in (p1["harness"].get("requests") or []):
        a = [x for x in (p2m.get("responses") or []) if x["to"] == r["id"]]
        if a and a[0]["answer"] == "agree" and r["id"] not in ful:
            items.append(f"model agreed to request {r['id']} but no final operation carries it out")
    return items


def make_plan(st, qused):
    """the step's plan record (``plan.json``) from the protocol state"""
    joint, reqs = st["joint"], st["requests"]
    return {"step": st["step"], "library_before": st["library"], "harness": {"final_operations": joint["harness"]}, "model": {"final_operations": joint["model"]}, "requests": reqs,
            "agreements": [{"id": op["id"], "side": sd, "stance": op["other_side_stance"]} for sd in joint for op in joint[sd] if op["other_side_stance"] and op["other_side_stance"]["answer"] == "agree"],
            "rejections": [{"id": op["id"], "side": sd, "stance": op["other_side_stance"]} for sd in joint for op in joint[sd] if op["contested"]]
            + [{"id": r["id"], "side": r["from"], "stance": r["answer"]} for r in reqs if r["answer"] and r["answer"]["answer"] == "reject"],
            "modifications_requested": [{"id": op["id"], "side": sd, "stance": op["other_side_stance"]} for sd in joint for op in joint[sd] if op["modification_requested"]]
            + [{"id": r["id"], "side": r["from"], "stance": r["answer"]} for r in reqs if r["answer"] and r["answer"]["answer"] == "modify"],
            "dropped_harness_operations": st["dropped_harness"], "withdrawn_in_third_turn": (st["round3"] or {}).get("withdraw", []),
            "open_disagreements": st["open_final"], "third_turn_used": st["round3"] is not None, "queries_used": qused, "retries": st["retries"], "failures": st["failures"], "card_lines": st["card_lines"]}


# ------------------------------------------------------------------------------------------------ the protocol
def card_lines_step(run, s, agents, summary_text, executor=None):
    """each side writes 1-2 memory-card lines -> [{"step", "side", "card", "text"}]"""
    def lines(side):
        now = MEM_PROMPT.format(summary=summary_text)
        o, _ = agents[side].ask(now, lambda x: v_lines(run, x), "memlines")
        return o

    ex = executor or cf.ThreadPoolExecutor(max(1, len(agents)))
    try:
        futures = {side: ex.submit(lines, side) for side in agents}
        results = {side: f.result() for side, f in futures.items()}
    finally:
        if executor is None:
            ex.shutdown(wait=False)
    new_lines = []
    for side, o in results.items():
        for line in ((o or {}).get("card_lines") or []):
            new_lines.append({"step": s, "side": side, "card": _card_name(run, line["card"]), "text": line["text"]})
    return new_lines


def run_joint(run, s, library_before, outdir, call, batch, rollouts, pilot, gen_tasks=None):
    """the full protocol for step ``s`` -> the state dict.  ``gen_tasks``: {generated tool: its question type} of the library; ``pilot``: the pilot limits ({"per_q", "per_step", "expand"})."""
    t_start = time.time()
    c = Ctx(run, s, pilot, gen_tasks)
    head = run.head(s, library_before)
    if outdir is not None:
        Path(outdir).mkdir(parents=True, exist_ok=True)
        open(f"{outdir}/ledger.txt", "w").write(head)
    counter = {"n": 0, "lock": threading.Lock()}
    agents = {side: Agent(side, run, s, c, head, outdir, counter, system_prompt(side, batch, rollouts, pilot), call) for side in ("harness", "model")}
    ex = cf.ThreadPoolExecutor(2)
    try:
        return _run_joint(run, s, library_before, outdir, agents, c, counter, ex, t_start)
    finally:
        ex.shutdown(wait=False)


def _keep_tool_ops(plan_ops, stage, dropped):
    """keep the first ``TOOL_OP_CAP`` tool operations and record the others"""
    for op in plan_ops[TOOL_OP_CAP:]:
        dropped.append({"stage": stage, "id": op["id"], "op": op["op"], "type": op["type"], "why": "over the 3-operation cap after retry; program kept the first 3"})
    return plan_ops[:TOOL_OP_CAP]


def _run_joint(run, s, library_before, outdir, ag, c, counter, ex, t_start):
    empty = {"responses": [], "final_operations": [], "open_disagreements": []}
    # ---- round 1: both sides in parallel
    r1 = {side: ex.submit(ag[side].run_round, 1, (lambda o, side=side: v_r1(c, side, o)), "round-1 plan", R1_INTRO) for side in ag}
    p1 = {side: f.result() for side, f in r1.items()}
    for side in p1:
        if p1[side] is None:
            p1[side] = {"analysis": "(failed: no valid round-1 plan)", "operations": [], "requests": []}
    dropped: List[Dict[str, Any]] = []
    if len(p1["harness"].get("operations", [])) > TOOL_OP_CAP:
        p1["harness"]["operations"] = _keep_tool_ops(p1["harness"]["operations"], "round 1", dropped)
    # ---- round 2, sequential: the tool side answers and finalizes first, then the policy side sees its final operations
    ag["harness"].pending.append("THE OTHER OPTIMIZER'S ROUND-1 PLAN (model):\n" + json.dumps(p1["model"], ensure_ascii=False))
    need_h = [x["id"] for x in p1["model"].get("operations", [])] + [x["id"] for x in p1["model"].get("requests", [])]
    p2h = ag["harness"].run_round(2, (lambda x: v_r2(c, "harness", x, need_h, {x_["id"] for x_ in p1["model"].get("requests", [])})), "round-2 reply", R2_TOOL_INTRO)
    if p2h and len(p2h.get("final_operations", [])) > TOOL_OP_CAP:
        p2h["final_operations"] = _keep_tool_ops(p2h["final_operations"], "round 2", dropped)
    p2hm = p2h or empty
    ag["model"].pending.append("THE OTHER OPTIMIZER'S ROUND-1 PLAN (harness):\n" + json.dumps(p1["harness"], ensure_ascii=False))
    ag["model"].pending.append("THE HARNESS OPTIMIZER'S ROUND-2 REPLY (its responses to your plan, its FINAL operations):\n" + json.dumps(p2hm, ensure_ascii=False))
    need_m = [x["id"] for x in p2hm.get("final_operations", [])] + [x["id"] for x in p1["harness"].get("requests", [])]
    p2m_ = ag["model"].run_round(2, (lambda x: v_r2(c, "model", x, need_m, {x_["id"] for x_ in p1["harness"].get("requests", [])})), "round-2 reply", R2_POLICY_INTRO)
    p2 = {"harness": p2h, "model": p2m_}
    open_before = open_items_for_r3(p1, p2m_) if p2m_ else ["the model's round-2 reply failed"]
    # ---- optional third turn (tool side only, response only)
    p3 = None
    if open_before and p2h is not None and p2m_ is not None:
        ag["harness"].pending.append("THE MODEL OPTIMIZER'S ROUND-2 REPLY (its responses, its FINAL operations):\n" + json.dumps(p2m_, ensure_ascii=False))
        need3 = [x["id"] for x in p2m_.get("final_operations", [])]
        own3 = [x["id"] for x in p2h.get("final_operations", [])]
        p3, _ = ag["harness"].ask(third_turn_prompt(open_before, need3, own3), lambda x: v_r3(x, need3, own3), "r3")
    p2m = {k: (v or empty) for k, v in p2.items()}
    joint, reqs, open_final, _resp = merge(c, p1, p2m, p3)
    kept = {op["id"] for op in (p2h or {}).get("final_operations", [])}
    for op in p1["harness"].get("operations", []):
        if op["id"] not in kept:
            dropped.append({"stage": "not in the harness final operations", "id": op["id"], "op": op["op"], "type": op["type"],
                            "why": "harness dropped it in round 2 (declared dropped_for_cap: %s)" % ((p2h or {}).get("dropped_for_cap") or "none")})
    for rid in ((p2h or {}).get("dropped_for_cap") or []):
        if not any(d["id"] == rid for d in dropped):
            dropped.append({"stage": "declared by the harness", "id": rid, "op": "?", "type": "?", "why": "dropped for the cap"})
    # ---- memory-card lines (best effort: they never discard a valid plan)
    summary = json.dumps({"harness": [(o["id"], o["op"], o["type"], o["status"]) for o in joint["harness"]], "model": [(o["id"], o["op"], o["type"], o["status"]) for o in joint["model"]]}, ensure_ascii=False)
    try:
        new_lines = card_lines_step(run, s, ag, summary, ex)
    except Exception as e:      # noqa: BLE001
        new_lines = []
        for sd in ag:
            ag[sd].failures.append({"tag": "memlines", "errors": [f"{type(e).__name__}: {str(e)[:100]}"]})
    qs = {sd: ag[sd].queries for sd in ag}
    qused = {sd: {f"round{r}": sum(1 for q in qs[sd] if q["round"] == r) for r in (1, 2)} for sd in ag}
    failures = ([f"{sd}: malformed twice at {f['tag']}: {f['errors']}" for sd in ag for f in ag[sd].failures]
                + [f"{sd}: tried to exceed the query cap {ag[sd].exceeded} time(s)" for sd in ag if ag[sd].exceeded])
    st = {"step": s, "library": library_before, "retries": sum(ag[sd].retries for sd in ag), "queries_used": qused, "queries": qs, "round1": p1, "round2": p2m, "round2_ok": {k: v is not None for k, v in p2.items()},
          "round3": p3, "open_before_r3": open_before, "joint": joint, "dropped_harness": dropped, "requests": reqs, "open_final": open_final, "card_lines": new_lines, "failures": failures,
          "calls": counter["n"], "usage": {sd: ag[sd].usage for sd in ag}, "wall_minutes": round((time.time() - t_start) / 60, 2), "sessions": {sd: ag[sd].session for sd in ag}}
    if outdir is not None:
        json.dump(st, open(f"{outdir}/state.json", "w"), indent=1, ensure_ascii=False, default=str)
        json.dump(make_plan(st, qused), open(f"{outdir}/plan.json", "w"), indent=1, ensure_ascii=False, default=str)
    return st


# ------------------------------------------------------------------------------------------------ from the final operations to the pipelines
def tools_by_type(c, model_ops) -> Dict[str, List[str]]:
    """conflict rule (b) input: the tools the policy side uses this step, {full tool name: sorted types}"""
    out: Dict[str, set] = collections.defaultdict(set)
    for op in model_ops:
        for t in (op.get("details") or {}).get("tools", []):
            try:
                out[c.tool(t)].add(op["type"])
            except ValueError:
                pass
    return {t: sorted(v) for t, v in sorted(out.items())}


def delete_target(run, s, tool) -> Tuple[Optional[str], Dict[str, Any]]:
    """the gate needs ONE target type for a delete (the operation's type is "all"): the type whose answers called the tool most this step (ties: type name); a tool nobody called: the first
    type that was offered it.  -> (target or None, the rule's inputs for the log: {"rule", "calls_by_type", "offered_on"})"""
    cnt: collections.Counter = collections.Counter()
    off = set()
    for e in run.steps[s].all():
        if tool in e["tools_shown"]:
            off.add(typ(e))
        if tool in ledger_mod.calls(e):
            cnt[typ(e)] += 1
    rule = {"rule": "gate target = the type whose answers called the tool most this step (ties: type name; uncalled: the first offered type)", "calls_by_type": dict(sorted(cnt.items())), "offered_on": sorted(off)}
    if cnt:
        return sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], rule
    return (sorted(off)[0] if off else None), rule


def harness_actions(run, s, ops) -> List[Dict[str, Any]]:
    """the final tool operations -> the actions of ``ToolOptimizer`` (generate / modify code / modify render / modify description / modify scope / delete).  ``details.spec`` becomes the ``idea``; the
    problem carries the operation's evidence."""
    out = []
    for op in ops:
        t, d, k = op["type"], op.get("details") or {}, op["op"]
        # shown verbatim to the LLM in the description retry prompt: its keys (including "v4") are part of the prompt text
        base = {"item": op["id"], "problem": f"{op.get('problem')} Evidence: {op.get('evidence')}", "v4": True}
        if k == "generate":
            fam, mod = t.split()
            a = {**base, "op": "generate", "family": fam, "modality": mod, "idea": d.get("spec")}
        else:
            tool = run.norm_tool(d["tool"])
            if k == "modify":
                a = {**base, "op": "modify", "change": "code", "tool": tool, "target": t, "idea": d.get("spec")}
            elif k == "render":
                a = {**base, "op": "modify", "change": "render", "tool": tool, "target": t, "types": [t], "idea": d.get("spec")}
            elif k == "describe":
                a = {**base, "op": "modify", "change": "description", "tool": tool, "target": t, "text": d.get("text")}
            elif k == "hide":
                a = {**base, "op": "modify", "change": "scope", "tool": tool, "target": t, "remove": [t]}
            else:
                dt, rule = delete_target(run, s, tool)
                a = {**base, "op": "delete", "tool": tool, "target": dt or t, "delete_target_rule": rule}
        out.append(a)
    return out


def sessions_from_call(llm_call: Callable[[str, str, str], Optional[str]]) -> SessionCall:
    """a ``SessionCall`` on top of a plain ``llm_call(system, user, tag)``: the conversation so far is re-sent as one flattened prompt"""
    from cotap.optim import llm as LLM

    store: Dict[str, List[Dict[str, str]]] = {}
    lock = threading.Lock()
    counter = [0]

    def call(system: str, user: str, tag: str, resume: Optional[str]):
        with lock:
            prior = list(store.get(resume, [])) if resume else []
            counter[0] += 1
            sid = f"stateless-{counter[0]}"
        msgs = prior + [{"role": "user", "content": user}]
        text = llm_call(system, LLM.flatten(msgs) if prior else user, tag)
        if text is not None:
            with lock:
                store[sid] = msgs + [{"role": "assistant", "content": text}]
        return text, {"session_id": sid if text is not None else None, "row": {"tag": tag, "ok": text is not None}}
    return call


def query_log(st_queries: Mapping[str, Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    """the queries of a step for the step log (the result texts stay in the transcripts)"""
    return [{"side": sd, "round": q["round"], "n": q["n"], "name": q["name"], "args": q["args"], "why": q["why"], "result_chars": len(q["result"])} for sd, qs in st_queries.items() for q in qs]


class Communication:
    """What the training loop calls.  ``ledger``: the ``Ledger`` (the step's answers are added by the loop before); ``call``: a ``SessionCall`` or, with ``limits``, a function that also takes
    ``timeout_s`` / ``attempts`` / ``deadline`` (``llm.call_session``); ``root``: the directory with one subdirectory per step (ledger text, transcripts, state, plan); ``pilot``: the pilot limits
    ({"per_q", "per_step", "expand"}).

    Every call runs under ``call_timeout_s`` (per attempt, at most ``call_attempts`` attempts) and under the protocol's own ``deadline`` (an absolute time.time(); a running attempt is cut short when it passes); a
    ``cancel`` event stops all further calls at once.  Work that was cancelled or ran into its deadline commits nothing: no card lines are stored."""

    def __init__(self, ledger: ledger_mod.Ledger, root: Any, call: Any, batch: int, rollouts: int, pilot: Mapping[str, Any], limits: bool = False, call_timeout_s: float = 600.0, call_attempts: int = 2):
        self.ledger, self.root, self.call, self.batch, self.rollouts = ledger, Path(root), call, batch, rollouts
        self.pilot = dict(pilot)
        self.pilot_trim_log: List[Dict[str, Any]] = []   # the k values the program cut because a reply still exceeded the budgets after the retry
        self.limits, self.call_timeout_s, self.call_attempts = limits, call_timeout_s, call_attempts
        self.gen_tasks: Dict[str, str] = {}              # the library's generated tools -> their question type (set by the loop each step)

    def step_dir(self, step: int) -> Path:
        return self.root / f"step_{step:04d}"

    def overview(self, step: int) -> str:
        return self.ledger.overview(step)

    def guarded(self, deadline: Optional[float] = None, cancel: Optional[threading.Event] = None) -> SessionCall:
        """``self.call`` under a deadline and a cancel token"""
        def call(system: str, user: str, tag: str, resume: Optional[str]):
            if cancel is not None and cancel.is_set():
                return None, {"row": {"tag": tag, "ok": False, "error": "cancelled"}}
            if deadline is not None and deadline - time.time() <= 1:
                return None, {"row": {"tag": tag, "ok": False, "error": "deadline reached"}}
            if self.limits:
                return self.call(system, user, tag, resume, timeout_s=self.call_timeout_s, attempts=self.call_attempts, deadline=deadline)
            return self.call(system, user, tag, resume)
        return call

    def joint(self, step: int, library_before: str, deadline: Optional[float] = None, cancel: Optional[threading.Event] = None) -> Dict[str, Any]:
        st = run_joint(self.ledger, step, library_before, self.step_dir(step), self.guarded(deadline, cancel), self.batch, self.rollouts, self.pilot, gen_tasks=self.gen_tasks)
        if cancel is not None and cancel.is_set():                  # abandoned: nothing is delivered
            st["joint"] = {"harness": [], "model": []}
            st["card_lines"], st["expired"] = [], True
        elif not (deadline is not None and time.time() >= deadline):
            self.ledger.cards.add(st["card_lines"])
        else:                                                       # the deadline passed: the merged plan (completed work) is kept, only the card lines are skipped
            st["card_lines"], st["expired"] = [], True
        return st

    def model_ops(self, st: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """the policy operations that run (not blocked), with the pilot budgets enforced for a reply that still exceeded them after the retry"""
        new = [op for op in st["joint"]["model"] if op.get("executes_this_step", not str(op.get("status", "")).startswith(("BLOCKED", "POSTPONED")))]
        new, self.pilot_trim_log = pilot_trim(new, int(self.pilot["per_q"]), int(self.pilot["per_step"]))
        return new

    def harness_ops(self, st: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """the tool operations handed to the executor: not blocked by rule (a) or format.  A rule-(b) postponement is not removed here; ``ToolOptimizer`` postpones and carries them."""
        return [op for op in st["joint"]["harness"] if not str(op.get("status", "")).startswith("BLOCKED")]

    def taught(self, model_ops: Sequence[Mapping[str, Any]], step: int) -> Dict[str, List[str]]:
        return tools_by_type(Ctx(self.ledger, step), model_ops)

    def harness_decision(self, st: Mapping[str, Any], step: int) -> Dict[str, Any]:
        """the tool side's decision in the shape ``ToolOptimizer`` reads: actions, analysis, dropped, queries, turns, the card lines"""
        ops = self.harness_ops(st)
        r1 = (st.get("round1") or {}).get("harness") or {}
        dropped = [{"action": d, "why": d.get("why")} for d in st.get("dropped_harness") or []]
        return {"actions": harness_actions(self.ledger, step, ops), "analysis": r1.get("analysis"), "dropped": dropped, "queries": query_log({"harness": st["queries"].get("harness", [])}),
                "turns": st.get("calls"), "card_lines": [l for l in st.get("card_lines") or [] if l.get("side") == "harness"], "ops": ops, "failures": st.get("failures")}

    def pilots(self, st: Mapping[str, Any], step: int) -> List[Dict[str, Any]]:
        """the final policy operations as pilot instructions, the budgets enforced"""
        return model_pilots(self.ledger, step, self.model_ops(st))

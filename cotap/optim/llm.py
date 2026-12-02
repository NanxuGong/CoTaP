"""Claude API wrapper used by both optimizers (tool optimizer and policy optimizer): one call is one streamed Messages API request made with the official ``anthropic`` SDK,
optionally continuing an earlier conversation (a client-side session).

    call(system, user, tag) -> Optional[str]                   the reply text, or None after all attempts failed (the caller skips that optimizer this step)
    call_session(system, user, tag, resume) -> (text, info)    the same, continuing the session ``resume``; ``info`` carries the session id to resume next

Credentials come from the SDK's normal resolution (``ANTHROPIC_API_KEY``); the key is never read into a variable, logged or printed.  The SDK client is created lazily with
``max_retries=0``: the loop in ``_call`` is the only retry layer (3 attempts, sleeps 20 / 60 / 180 s, a hard timeout per attempt, an absolute deadline).

Request: model and effort from the config, ``max_tokens`` 64000, no ``thinking`` field (the model runs adaptive thinking), top-level automatic prompt caching, streaming; with
``refusal_fallback`` the server-side fallback (``fallbacks: "default"``, beta ``server-side-fallback-2026-07-01``).

Sessions: a session is the stored message history keyed by an id made here (uuid4 hex).  Every successful call stores a new, immutable snapshot ``history + user turn + the assistant's FULL
content blocks`` (thinking blocks included, verbatim) under a new id and returns that id; earlier turns are never edited.  With a ``run_dir`` the snapshots live in
``<run>/coevolution/llm_sessions/<id>.json`` (a training resume in another process finds them); without one they stay in memory.

Every call appends one row to ``<run>/coevolution/llm_calls.jsonl`` (tag, model, effort, answering model, seconds, prompt chars, input / output tokens, ok / failed).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

MODEL = "claude-sonnet-5-5"
EFFORT = "high"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_TOKENS = 64000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
RETRY_SLEEPS = (20, 60, 180)                 # seconds after the 1st, 2nd (, 3rd) failed attempt; 3 attempts
TIMEOUT_S = 1800
CHAT_SYSTEM = "You answer directly in plain text as the next ASSISTANT turn of the conversation you are given."
LOG_NAME = "llm_calls.jsonl"
SESSION_DIR = "llm_sessions"
OK_STOPS = ("end_turn", "stop_sequence")

log = logging.getLogger("cotap.llm")
_sleep = time.sleep                          # replaced in tests


@dataclass(frozen=True)
class LLMConfig:
    model: str = MODEL
    effort: str = EFFORT
    max_tokens: int = MAX_TOKENS
    refusal_fallback: bool = True
    retry_sleeps: Tuple[float, ...] = RETRY_SLEEPS
    timeout_s: int = TIMEOUT_S
    run_dir: Optional[Path] = None           # <run>/coevolution/llm_calls.jsonl and llm_sessions/; None: no usage file, sessions in memory
    client: Any = field(default=None, repr=False, compare=False)     # an SDK-like client (tests); None: the process-wide ``anthropic.Anthropic``

    def __post_init__(self) -> None:
        if self.effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}, got {self.effort!r}")
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive integer, got {self.max_tokens!r}")

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any], run_dir: Optional[Any] = None) -> "LLMConfig":
        """the run yaml keys: llm_model, llm_effort, llm_max_tokens, llm_refusal_fallback."""
        kw: Dict[str, Any] = {}
        for key, name in (("llm_model", "model"), ("llm_effort", "effort")):
            if d.get(key):
                kw[name] = str(d[key])
        if d.get("llm_max_tokens") is not None:
            kw["max_tokens"] = d["llm_max_tokens"]
        if d.get("llm_refusal_fallback") is not None:
            kw["refusal_fallback"] = bool(d["llm_refusal_fallback"])
        return cls(run_dir=Path(run_dir) if run_dir else None, **kw)

    @classmethod
    def from_env(cls, run_dir: Optional[Any] = None) -> "LLMConfig":
        return cls.from_mapping({}, run_dir)


def flatten(msgs: Sequence[Mapping[str, str]]) -> str:
    """a multi-turn conversation as one prompt: ``[ROLE]\\ncontent`` blocks, then ``[ASSISTANT]\\n``."""
    return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in msgs) + "\n\n[ASSISTANT]\n"


# --------------------------------------------------------------------------- module state: the default config, the client, the usage log, the sessions
_cfg: Optional[LLMConfig] = None
_lock = threading.Lock()
_client: Any = None                          # the process-wide SDK client, created on first use
_sessions: Dict[str, Dict[str, Any]] = {}    # id -> the stored session: the in-memory sessions (and a cache of the stored ones)
_local = threading.local()


def configure(cfg: Optional[LLMConfig] = None, **kw: Any) -> LLMConfig:
    """set the process-wide default config (the training loop does it once with the run's yaml); keywords override fields of ``cfg`` / of the default."""
    global _cfg
    base = cfg if cfg is not None else (_cfg or LLMConfig.from_env())
    _cfg = replace(base, **kw) if kw else base
    return _cfg


def get_config() -> LLMConfig:
    global _cfg
    if _cfg is None:
        _cfg = LLMConfig.from_env()
    return _cfg


def set_client(client: Any) -> None:
    """inject the process-wide SDK client (tests); None: create ``anthropic.Anthropic`` again on the next call."""
    global _client
    with _lock:
        _client = client


def _get_client(cfg: LLMConfig) -> Any:
    """the client of this call: ``cfg.client``, the injected / cached process-wide one, or a new ``anthropic.Anthropic(max_retries=0)`` (the SDK is imported here, not at module import)."""
    if cfg.client is not None:
        return cfg.client
    global _client
    with _lock:
        if _client is None:
            import anthropic

            _client = anthropic.Anthropic(max_retries=0, timeout=cfg.timeout_s)
        return _client


def reset_state() -> None:
    """forget the client and the in-memory sessions (a fresh process, for tests)"""
    global _client
    with _lock:
        _client = None
        _sessions.clear()


@contextlib.contextmanager
def capture() -> Iterator[List[Dict[str, Any]]]:
    """collects the usage rows of the calls made by THIS thread inside the block (the step log's per-part usage)."""
    rows: List[Dict[str, Any]] = []
    prev = getattr(_local, "rows", None)
    _local.rows = rows
    try:
        yield rows
    finally:
        _local.rows = prev


def _redact(s: Any, n: int = 300) -> str:
    return re.sub(r"sk-ant-[A-Za-z0-9_\-]+", "[key]", str(s))[:n]


def _log(cfg: LLMConfig, row: Dict[str, Any]) -> None:
    rows = getattr(_local, "rows", None)
    if rows is not None:
        rows.append(row)
    if cfg.run_dir is None:
        return
    path = Path(cfg.run_dir) / "coevolution" / LOG_NAME
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- sessions
def _session_path(cfg: LLMConfig, sid: str) -> Optional[Path]:
    if cfg.run_dir is None or not re.fullmatch(r"[0-9a-zA-Z_\-]{1,64}", sid):
        return None
    return Path(cfg.run_dir) / "coevolution" / SESSION_DIR / f"{sid}.json"


def _load_session(cfg: LLMConfig, sid: str) -> Optional[Dict[str, Any]]:
    with _lock:
        s = _sessions.get(sid)
    if s is not None:
        return s
    p = _session_path(cfg, sid)
    if p is None or not p.is_file():
        return None
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(s.get("messages"), list):
        return None
    with _lock:
        _sessions[sid] = s
    return s


def _store_session(cfg: LLMConfig, sid: str, session: Dict[str, Any]) -> None:
    with _lock:
        _sessions[sid] = session
    p = _session_path(cfg, sid)
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(session, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)                       # atomic: a crash leaves no half-written snapshot


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _dump(block: Any) -> Dict[str, Any]:
    """one content block as the plain dict the API returned (unset fields stay out); thinking blocks keep their signature"""
    if isinstance(block, Mapping):
        return json.loads(json.dumps(block))
    for name, kw in (("to_dict", {}), ("model_dump", {"mode": "json", "exclude_none": True})):
        fn = getattr(block, name, None)
        if fn is not None:
            return fn(**kw)
    raise TypeError(f"cannot serialize content block {type(block).__name__}")


def _btype(block: Any) -> str:
    return str(block.get("type") if isinstance(block, Mapping) else getattr(block, "type", ""))


def _echo_blocks(content: Sequence[Any]) -> List[Dict[str, Any]]:
    """the assistant turn to store: ``response.content`` unchanged, except after a mid-output server-side fallback: thinking / redacted_thinking / tool_use blocks that come BEFORE the last
    ``fallback`` block are left out (the API's rule for echoing such a turn); everything else, the fallback marker included, stays in place."""
    blocks = [_dump(b) for b in content]
    last = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    if last < 0:
        return blocks
    return [b for i, b in enumerate(blocks) if i > last or b.get("type") not in ("thinking", "redacted_thinking", "tool_use")]


# --------------------------------------------------------------------------- one attempt
class _Failure(Exception):
    """one failed attempt: ``retry`` False = no further attempt can succeed (a 4xx other than 429, a missing package or credential)"""

    def __init__(self, msg: str, retry: bool = True, usage: Optional[Mapping[str, int]] = None):
        super().__init__(msg)
        self.retry, self.usage = retry, usage


def _classify(e: BaseException) -> _Failure:
    """an SDK (or transport) exception -> a failure; most specific class first.  Rate limits, 5xx (incl. an error event inside a stream), 408 / 409, timeouts and connection errors are retryable."""
    try:
        import anthropic as A
    except ImportError:
        return _Failure("the anthropic package is not installed (pip install anthropic==0.116.0)", retry=False)
    name = type(e).__name__

    def why() -> str:
        return _redact(getattr(e, "message", e), 250)
    if isinstance(e, (A.BadRequestError, A.AuthenticationError, A.PermissionDeniedError, A.NotFoundError, A.UnprocessableEntityError)):
        return _Failure(f"HTTP {e.status_code} {name}: {why()}", retry=False)
    if isinstance(e, A.RateLimitError):
        return _Failure(f"rate limited (HTTP 429): {why()}")
    if isinstance(e, A.InternalServerError):
        return _Failure(f"server error (HTTP {e.status_code}): {why()}")
    if isinstance(e, A.APIStatusError):
        code = int(getattr(e, "status_code", 0) or 0)
        return _Failure(f"HTTP {code} {name}: {why()}", retry=not (400 <= code < 500 and code not in (408, 409, 429)))
    if isinstance(e, A.APITimeoutError):
        return _Failure(f"request timed out: {_redact(e, 200)}")
    if isinstance(e, A.APIConnectionError):
        return _Failure(f"connection error: {_redact(e, 200)}")
    if isinstance(e, (OSError, TimeoutError)) or type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "anyio"):
        return _Failure(f"transport error {name}: {_redact(e, 200)}")           # raised while reading the stream, not wrapped by the SDK
    return _Failure(f"unexpected {name}: {_redact(e, 250)}", retry=False)


def _usage(msg: Any) -> Dict[str, int]:
    u = getattr(msg, "usage", None)

    def g(k: str) -> int:
        v = u.get(k) if isinstance(u, Mapping) else getattr(u, k, 0)
        return int(v or 0)
    return {"input": g("input_tokens"), "cache_creation": g("cache_creation_input_tokens"), "cache_read": g("cache_read_input_tokens"), "output": g("output_tokens")}


def _request(cfg: LLMConfig, system: str, messages: List[Dict[str, Any]], timeout: float) -> Dict[str, Any]:
    """the keyword arguments of ``messages.stream`` (``beta.messages.stream`` with the fallback switch on)"""
    kw: Dict[str, Any] = {"model": cfg.model, "max_tokens": cfg.max_tokens, "system": system, "messages": messages, "output_config": {"effort": cfg.effort},
                          "cache_control": {"type": "ephemeral"}, "timeout": timeout}
    if cfg.refusal_fallback:
        kw["betas"] = [FALLBACK_BETA]
        kw["extra_body"] = {"fallbacks": "default"}
    return kw


def _attempt(cfg: LLMConfig, system: str, messages: List[Dict[str, Any]], timeout: float) -> Tuple[Any, str]:
    """one streamed request -> (the final message, its text).  Raises _Failure.  The wall-clock limit ``timeout`` is checked on every stream event (pings included)."""
    msg = None
    try:
        client = _get_client(cfg)
        kw = _request(cfg, system, messages, timeout)
        api = client.beta.messages if cfg.refusal_fallback else client.messages
        t_end = time.time() + timeout
        with api.stream(**kw) as stream:
            for _ in stream:
                if time.time() > t_end:
                    raise _Failure(f"timeout after {timeout:.0f} s")
            msg = stream.get_final_message()
    except _Failure:
        raise
    except Exception as e:      # noqa: BLE001
        raise _classify(e) from None
    reason = getattr(msg, "stop_reason", None)
    usage = _usage(msg)
    if reason == "refusal":
        d = getattr(msg, "stop_details", None)
        cat = d.get("category") if isinstance(d, Mapping) else getattr(d, "category", None)
        raise _Failure(f"refusal{f' ({cat})' if cat else ''}: the model declined the request" + ("" if cfg.refusal_fallback else " (no refusal fallback)"), usage=usage)
    if reason == "max_tokens":
        raise _Failure(f"truncated: stop_reason max_tokens at {cfg.max_tokens} output tokens", usage=usage)
    if reason not in OK_STOPS:
        raise _Failure(f"unexpected stop_reason {reason!r}", usage=usage)
    text = "".join(str(b.get("text") if isinstance(b, Mapping) else getattr(b, "text", "")) for b in (msg.content or []) if _btype(b) == "text")
    if not text.strip():
        raise _Failure("empty result", usage=usage)
    return msg, text


# --------------------------------------------------------------------------- one call
def call(system: str, user: str, tag: str, cfg: Optional[LLMConfig] = None, *, timeout_s: Optional[float] = None, attempts: Optional[int] = None, deadline: Optional[float] = None) -> Optional[str]:
    """one optimizer call: ``user`` is the one user turn; up to three attempts with the configured sleeps in between; None when all fail (logged as failed).  The keyword-only limits are those of
    ``call_session``: a hard timeout per attempt, the number of attempts, an absolute deadline."""
    return _call(system, user, tag, None, cfg, False, timeout_s, attempts, deadline)[0]


def call_session(system: str, user: str, tag: str, resume: Optional[str] = None, cfg: Optional[LLMConfig] = None, *, timeout_s: Optional[float] = None,
                 attempts: Optional[int] = None, deadline: Optional[float] = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """``call`` that can continue a session: -> (reply text or None, {"session_id": the id to resume next, "row": the usage row, "ok": bool}).  Same request, retries and usage log as ``call``;
    with ``resume`` the request carries the system prompt, the stored messages of that session and the new user turn, and the usage row says ``resumed`` and carries the session ids.
    Limits: ``timeout_s`` = the hard limit of ONE attempt (default: the config's), ``attempts`` = how many attempts (default: len(retry_sleeps)), ``deadline`` = an absolute time.time()
    after which no attempt starts and a running one is cut short.  A failed call stores nothing: the session ``resume`` stays as it was."""
    return _call(system, user, tag, resume, cfg, True, timeout_s, attempts, deadline)


def _call(system: str, user: str, tag: str, resume: Optional[str], cfg: Optional[LLMConfig], track: bool, timeout_s: Optional[float] = None, attempts: Optional[int] = None,
          deadline: Optional[float] = None) -> Tuple[Optional[str], Dict[str, Any]]:
    cfg = cfg or get_config()
    t0 = time.time()
    err, msg, text = "", None, None
    tot = {"input": 0, "cache_creation": 0, "cache_read": 0, "output": 0}
    n_attempts = max(1, len(cfg.retry_sleeps)) if attempts is None else max(1, int(attempts))
    prior: List[Dict[str, Any]] = []
    if resume:
        sess = _load_session(cfg, resume)
        if sess is None:
            err, n_attempts = f"unknown session id {_redact(resume, 80)}", 0         # nothing to continue: no request (a new conversation would silently lose the context)
        else:
            prior = list(sess["messages"])
            if sess.get("system_sha256") and sess["system_sha256"] != _sha(system):
                log.warning("the system prompt of session %s differs from the one it was started with", resume)
    messages = prior + [{"role": "user", "content": user}]
    done = 0
    for attempt in range(n_attempts):
        t_attempt = float(cfg.timeout_s if timeout_s is None else timeout_s)
        if deadline is not None:
            left = deadline - time.time()
            if left <= 1:
                msg, text, err = None, None, "deadline reached before the call"
                break
            t_attempt = min(t_attempt, left)
        done, retry = attempt + 1, True
        try:
            msg, text = _attempt(cfg, system, messages, t_attempt)
            err = ""
            for k, v in _usage(msg).items():
                tot[k] += v
            break
        except _Failure as e:
            msg, text, err, retry = None, None, str(e), e.retry
            for k, v in (e.usage or {}).items():
                tot[k] += v
        if not retry:
            break
        if attempt < n_attempts - 1:
            wait = cfg.retry_sleeps[min(attempt, len(cfg.retry_sleeps) - 1)] if cfg.retry_sleeps else 0
            if deadline is not None:
                wait = min(wait, max(0.0, deadline - time.time() - 1))
            _sleep(wait)
    sid = None
    if text is not None and track:                   # only ``call_session`` makes a session; a plain ``call`` stores nothing
        sid = uuid.uuid4().hex
        try:
            _store_session(cfg, sid, {"id": sid, "resume_from": resume, "model": cfg.model, "system_sha256": _sha(system),
                                      "messages": messages + [{"role": "assistant", "content": _echo_blocks(msg.content)}]})
        except OSError as e:
            log.warning("cannot store session %s: %s", sid, _redact(e, 200))
    answered = str(getattr(msg, "model", "") or "") if msg is not None else ""
    row: Dict[str, Any] = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": tag, "model": cfg.model, "answered_by": answered or None, "effort": cfg.effort,
                           "seconds": round(time.time() - t0, 1), "prompt_chars": len(system) + len(user),
                           "input_tokens": tot["input"] + tot["cache_creation"] + tot["cache_read"], "output_tokens": tot["output"], "ok": text is not None, "attempts": done}
    if track:
        row["resumed"] = bool(resume)
        row["cache_read_tokens"] = tot["cache_read"]
        if sid:
            row["session_id"] = sid
        if resume:
            row["resume_from"] = resume
    if text is None:
        row["error"] = err
    _log(cfg, row)
    return text, {"session_id": sid, "row": row, "ok": text is not None}

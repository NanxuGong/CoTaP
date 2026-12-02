"""Tests of cotap/optim/llm.py against a fake SDK client (``messages.stream(...)`` / ``beta.messages.stream(...)`` returning a stream with ``get_final_message()``) and, once, against the real
SDK client on a mock HTTP transport: request kwargs, retries and sleeps, deadline, error classes, refusal / max_tokens, client-side sessions (thinking blocks verbatim, persistence across
a fresh module state), usage rows, no key in any output.  No network, no credentials."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

anthropic = pytest.importorskip("anthropic")
httpx = pytest.importorskip("httpx")

from cotap.optim import llm as LLM  # noqa: E402

KEY = "sk-ant-TEST-NOT-A-REAL-KEY-0123456789"


# --------------------------------------------------------------------------- fakes
class Block:
    """a content block of a response: attribute access plus ``to_dict`` (what the SDK's pydantic blocks offer)"""

    def __init__(self, type, **fields):
        self.type, self.fields = type, fields
        for k, v in fields.items():
            setattr(self, k, v)

    def to_dict(self):
        return {"type": self.type, **self.fields}


def text(t):
    return Block("text", text=t)


def thinking(t="", sig="SIG"):
    return Block("thinking", thinking=t, signature=sig)


def message(blocks=None, stop="end_turn", model="claude-sonnet-5-5", i=10, o=5, cc=0, cr=0, details=None):
    blocks = [text("ok")] if blocks is None else blocks
    return SimpleNamespace(content=blocks, stop_reason=stop, model=model, stop_details=details,
                           usage=SimpleNamespace(input_tokens=i, output_tokens=o, cache_creation_input_tokens=cc, cache_read_input_tokens=cr))


def http_error(cls, code, msg="boom"):
    return cls(msg, response=httpx.Response(code, request=httpx.Request("POST", "http://x")), body=None)


class FakeStream:
    def __init__(self, outcome, events=1, event_delay=0.0):
        self.outcome, self.events, self.delay = outcome, events, event_delay

    def __enter__(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for _ in range(self.events):
            if self.delay:
                time.sleep(self.delay)
            yield SimpleNamespace(type="ping")

    def get_final_message(self):
        return self.outcome


class FakeAPI:
    def __init__(self, owner, name):
        self.owner, self.name = owner, name

    def stream(self, **kw):
        self.owner.requests.append((self.name, kw))
        out = self.owner.script.pop(0) if self.owner.script else message()
        return FakeStream(out, *self.owner.stream_args)


class FakeClient:
    def __init__(self, script=None, stream_args=()):
        self.script, self.requests, self.stream_args = list(script or []), [], stream_args
        self.messages, self.beta = FakeAPI(self, "stable"), SimpleNamespace(messages=FakeAPI(self, "beta"))

    @property
    def kwargs(self):
        return [kw for _, kw in self.requests]


@pytest.fixture
def sleeps(monkeypatch):
    got = []
    monkeypatch.setattr(LLM, "_sleep", got.append)
    return got


def cfg_for(client, tmp_path=None, **kw):
    return LLM.LLMConfig(client=client, run_dir=(tmp_path / "run") if tmp_path else None, **kw)


def rows(tmp_path):
    p = tmp_path / "run" / "coevolution" / "llm_calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()]


# --------------------------------------------------------------------------- config and request
def test_defaults_and_config_keys():
    d = LLM.LLMConfig.from_mapping({})
    assert (d.model, d.effort, d.max_tokens, d.refusal_fallback, d.retry_sleeps, d.timeout_s) == ("claude-sonnet-5-5", "high", 64000, True, (20, 60, 180), 1800)
    c = LLM.LLMConfig.from_mapping({"llm_model": "m2", "llm_effort": "low", "llm_max_tokens": 1000, "llm_refusal_fallback": False}, "/r")
    assert (c.model, c.effort, c.max_tokens, c.refusal_fallback, c.run_dir) == ("m2", "low", 1000, False, Path("/r"))
    with pytest.raises(ValueError):
        LLM.LLMConfig(effort="extreme")
    with pytest.raises(ValueError):
        LLM.LLMConfig(max_tokens=0)


def test_the_prompt_helpers_are_unchanged():
    assert LLM.CHAT_SYSTEM == "You answer directly in plain text as the next ASSISTANT turn of the conversation you are given."
    assert LLM.flatten([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]) == "[USER]\na\n\n[ASSISTANT]\nb\n\n[ASSISTANT]\n"


def test_the_request_with_the_fallback_switch_on():
    cl = FakeClient()
    assert LLM.call("SYS", "USER", "t", cfg_for(cl), timeout_s=77) == "ok"
    (api, kw), = cl.requests
    assert api == "beta"
    assert kw == {"model": "claude-sonnet-5-5", "max_tokens": 64000, "system": "SYS", "messages": [{"role": "user", "content": "USER"}], "output_config": {"effort": "high"},
                  "cache_control": {"type": "ephemeral"}, "timeout": 77.0, "betas": ["server-side-fallback-2026-07-01"], "extra_body": {"fallbacks": "default"}}
    assert "thinking" not in kw


def test_the_request_with_the_fallback_switch_off_and_other_settings():
    cl = FakeClient()
    LLM.call("S", "U", "t", cfg_for(cl, model="m", effort="xhigh", max_tokens=123, refusal_fallback=False))
    (api, kw), = cl.requests
    assert api == "stable" and kw["model"] == "m" and kw["max_tokens"] == 123 and kw["output_config"] == {"effort": "xhigh"} and kw["cache_control"] == {"type": "ephemeral"}
    assert "betas" not in kw and "extra_body" not in kw and "thinking" not in kw


def test_the_reply_is_the_text_blocks_and_the_row_has_the_usage_fields(tmp_path):
    cl = FakeClient([message([thinking("hm"), text("a"), text("b")], model="claude-sonnet-5", i=10, o=7, cc=5, cr=3)])
    assert LLM.call("S", "UU", "t1", cfg_for(cl, tmp_path)) == "ab"
    r, = rows(tmp_path)
    assert {k: r[k] for k in ("tag", "model", "answered_by", "effort", "prompt_chars", "input_tokens", "output_tokens", "ok", "attempts")} == {
        "tag": "t1", "model": "claude-sonnet-5-5", "answered_by": "claude-sonnet-5", "effort": "high", "prompt_chars": 3, "input_tokens": 18, "output_tokens": 7, "ok": True, "attempts": 1}
    assert "ts" in r and "seconds" in r and "error" not in r
    for key in ("resumed", "session_id"):
        assert key not in r                                                       # a plain call carries no session fields


def test_a_plain_call_stores_no_session(tmp_path):
    LLM.call("S", "U", "t", cfg_for(FakeClient(), tmp_path))
    assert not (tmp_path / "run" / "coevolution" / "llm_sessions").exists() and LLM._sessions == {}


# --------------------------------------------------------------------------- retries, deadline, errors
def test_retries_use_the_sleeps_20_and_60_and_succeed_on_the_third_attempt(sleeps, tmp_path):
    cl = FakeClient([http_error(anthropic.InternalServerError, 500), http_error(anthropic.RateLimitError, 429), message([text("late")])])
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path)) == "late"
    assert sleeps == [20, 60] and len(cl.requests) == 3
    r, = rows(tmp_path)
    assert r["ok"] is True and r["attempts"] == 3


def test_all_attempts_failing_returns_none_and_logs_the_error(sleeps, tmp_path):
    cl = FakeClient([http_error(anthropic.InternalServerError, 503, "overloaded")] * 3)
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path)) is None
    assert sleeps == [20, 60] and len(cl.requests) == 3
    r, = rows(tmp_path)
    assert r["ok"] is False and r["attempts"] == 3 and "503" in r["error"] and "overloaded" in r["error"]


def test_the_attempts_limit(sleeps):
    cl = FakeClient([http_error(anthropic.InternalServerError, 500)] * 3)
    assert LLM.call("S", "U", "t", cfg_for(cl), attempts=2) is None and len(cl.requests) == 2 and sleeps == [20]


def test_the_fourth_sleep_is_180_with_four_attempts(sleeps):
    cl = FakeClient([http_error(anthropic.InternalServerError, 500)] * 4)
    LLM.call("S", "U", "t", cfg_for(cl, retry_sleeps=(20, 60, 180)), attempts=4)
    assert sleeps == [20, 60, 180]


@pytest.mark.parametrize("cls,code", [(anthropic.BadRequestError, 400), (anthropic.AuthenticationError, 401), (anthropic.PermissionDeniedError, 403), (anthropic.NotFoundError, 404),
                                      (anthropic.UnprocessableEntityError, 422)])
def test_a_4xx_other_than_429_fails_at_once(cls, code, sleeps, tmp_path):
    cl = FakeClient([http_error(cls, code, "bad thing"), message()])
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path)) is None
    assert len(cl.requests) == 1 and sleeps == []
    r, = rows(tmp_path)
    assert r["ok"] is False and r["attempts"] == 1 and f"HTTP {code}" in r["error"] and "bad thing" in r["error"]


def test_connection_timeout_and_mid_stream_errors_are_retried(sleeps):
    req = httpx.Request("POST", "http://x")
    errs = [anthropic.APIConnectionError(request=req), anthropic.APITimeoutError(request=req), http_error(anthropic.APIStatusError, 200, "overloaded_error")]
    cl = FakeClient(errs + [message()])
    assert LLM.call("S", "U", "t", cfg_for(cl), attempts=4) == "ok" and len(cl.requests) == 4 and sleeps == [20, 60, 180]


def test_a_transport_error_raised_while_reading_the_stream_is_retried(sleeps):
    cl = FakeClient([httpx.ReadError("reset"), message()])
    assert LLM.call("S", "U", "t", cfg_for(cl)) == "ok" and len(cl.requests) == 2


def test_an_unexpected_exception_is_not_retried(sleeps, tmp_path):
    cl = FakeClient([TypeError('Could not resolve authentication method. Expected either api_key or auth_token to be set')])
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path)) is None and len(cl.requests) == 1 and sleeps == []
    assert "TypeError" in rows(tmp_path)[0]["error"]


def test_the_deadline_stops_everything_and_cuts_the_sleep(sleeps, tmp_path):
    cl = FakeClient()
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path), deadline=time.time() - 5) is None and cl.requests == []
    assert "deadline" in rows(tmp_path)[0]["error"]
    cl = FakeClient([http_error(anthropic.InternalServerError, 500)] * 3)
    LLM.call("S", "U", "t", cfg_for(cl), deadline=time.time() + 8)
    assert sleeps and all(s <= 8 for s in sleeps)
    cl = FakeClient()
    LLM.call("S", "U", "t", cfg_for(cl), deadline=time.time() + 30, timeout_s=1000)
    assert cl.kwargs[0]["timeout"] <= 30                                           # an attempt never outlives the deadline


def test_the_per_attempt_timeout_cuts_a_slow_stream(sleeps, tmp_path):
    cl = FakeClient([message()], stream_args=(50, 0.02))
    t = time.time()
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path), timeout_s=0.1, attempts=1) is None
    assert time.time() - t < 5 and "timeout after" in rows(tmp_path)[0]["error"]


# --------------------------------------------------------------------------- stop reasons
def test_a_refusal_is_a_failed_attempt_with_a_clear_error(sleeps, tmp_path):
    ref = message([], stop="refusal", details=SimpleNamespace(category="cyber", explanation="x"), i=4, o=0)
    assert LLM.call("S", "U", "t", cfg_for(FakeClient([ref]), tmp_path, refusal_fallback=False), attempts=1) is None
    r, = rows(tmp_path)
    assert r["ok"] is False and "refusal (cyber)" in r["error"] and "no refusal fallback" in r["error"] and r["input_tokens"] == 4
    assert LLM.call("S", "U", "t", cfg_for(FakeClient([ref, message([text("fine")])]))) == "fine"      # a refusal is retried like any failed attempt


def test_max_tokens_truncation_fails_even_with_text(sleeps, tmp_path):
    cl = FakeClient([message([text("cut off")], stop="max_tokens", o=64000)] * 3)
    assert LLM.call("S", "U", "t", cfg_for(cl, tmp_path)) is None
    r, = rows(tmp_path)
    assert "max_tokens" in r["error"] and r["output_tokens"] == 192000 and r["attempts"] == 3         # every attempt was billed


@pytest.mark.parametrize("blocks", [[], [thinking("only thought")], [text("   \n")]])
def test_an_empty_text_is_a_failure(blocks, sleeps, tmp_path):
    assert LLM.call("S", "U", "t", cfg_for(FakeClient([message(blocks)] * 3), tmp_path)) is None
    assert rows(tmp_path)[0]["error"] == "empty result"


def test_an_unexpected_stop_reason_is_a_failure(sleeps):
    assert LLM.call("S", "U", "t", cfg_for(FakeClient([message(stop="pause_turn")] * 3))) is None


# --------------------------------------------------------------------------- sessions
def test_a_session_is_created_and_resumed_with_the_full_history(tmp_path):
    first = [thinking("", "SIG-A"), text("one")]
    second = [thinking("", "SIG-B"), text("two")]
    cl = FakeClient([message(first), message(second)])
    cfg = cfg_for(cl, tmp_path)
    t1, i1 = LLM.call_session("SYS", "q1", "a", None, cfg)
    assert t1 == "one" and i1["ok"] and len(i1["session_id"]) == 32 and i1["row"]["resumed"] is False and "resume_from" not in i1["row"]
    t2, i2 = LLM.call_session("SYS", "q2", "b", i1["session_id"], cfg)
    assert t2 == "two" and i2["session_id"] != i1["session_id"] and i2["row"]["resumed"] is True and i2["row"]["resume_from"] == i1["session_id"]
    sent = cl.kwargs[1]
    assert sent["system"] == "SYS"
    assert sent["messages"] == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "SIG-A"}, {"type": "text", "text": "one"}]},
                                {"role": "user", "content": "q2"}]
    t3, i3 = LLM.call_session("SYS", "q3", "c", i2["session_id"], cfg)
    m3 = cl.kwargs[2]["messages"]
    assert [m["role"] for m in m3] == ["user", "assistant", "user", "assistant", "user"] and m3[:3] == sent["messages"] and m3[3]["content"][0]["signature"] == "SIG-B"


def test_sessions_are_append_only_snapshots_on_disk_and_survive_a_fresh_module_state(tmp_path):
    cl = FakeClient([message([thinking("", "S1"), text("one")]), message([text("two")]), message([text("three")])])
    cfg = cfg_for(cl, tmp_path)
    _, i1 = LLM.call_session("SYS", "q1", "a", None, cfg)
    _, i2 = LLM.call_session("SYS", "q2", "b", i1["session_id"], cfg)
    d = tmp_path / "run" / "coevolution" / "llm_sessions"
    assert sorted(p.name for p in d.iterdir()) == sorted(f"{i['session_id']}.json" for i in (i1, i2))
    s1 = json.loads((d / f"{i1['session_id']}.json").read_text())
    assert len(s1["messages"]) == 2 and s1["resume_from"] is None                   # the earlier snapshot was not touched by the second turn
    assert len(json.loads((d / f"{i2['session_id']}.json").read_text())["messages"]) == 4
    LLM.reset_state()                                                               # a new process: nothing in memory
    t3, i3 = LLM.call_session("SYS", "q3", "c", i2["session_id"], cfg)
    assert t3 == "three" and i3["row"]["resumed"] is True
    m = cl.kwargs[2]["messages"]
    assert [x["role"] for x in m] == ["user", "assistant", "user", "assistant", "user"] and m[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "S1"}


def test_without_a_run_directory_sessions_stay_in_memory():
    cl = FakeClient([message([text("one")]), message([text("two")])])
    cfg = cfg_for(cl)
    _, i1 = LLM.call_session("S", "q1", "a", None, cfg)
    assert i1["session_id"] in LLM._sessions
    t, _ = LLM.call_session("S", "q2", "b", i1["session_id"], cfg)
    assert t == "two" and len(cl.kwargs[1]["messages"]) == 3
    LLM.reset_state()
    t, i = LLM.call_session("S", "q3", "c", i1["session_id"], cfg)
    assert t is None and i["session_id"] is None and "unknown session" in i["row"]["error"] and len(cl.requests) == 2      # no request, no silent new conversation


def test_a_failed_call_stores_nothing_and_leaves_the_session_as_it_was(sleeps, tmp_path):
    cl = FakeClient([message([text("one")]), http_error(anthropic.BadRequestError, 400)])
    cfg = cfg_for(cl, tmp_path)
    _, i1 = LLM.call_session("S", "q1", "a", None, cfg)
    t, i2 = LLM.call_session("S", "q2", "b", i1["session_id"], cfg)
    assert t is None and i2["session_id"] is None and i2["ok"] is False and i2["row"]["resume_from"] == i1["session_id"]
    assert len(list((tmp_path / "run" / "coevolution" / "llm_sessions").iterdir())) == 1
    t, i3 = LLM.call_session("S", "q2 again", "b", i1["session_id"], cfg)             # the caller resumes the same session: the failed turn is not in it
    assert t == "ok" and cl.kwargs[2]["messages"] == [{"role": "user", "content": "q1"}, {"role": "assistant", "content": [{"type": "text", "text": "one"}]},
                                                      {"role": "user", "content": "q2 again"}]


def test_a_retried_turn_is_sent_with_the_same_history(sleeps):
    cl = FakeClient([message([text("one")]), http_error(anthropic.InternalServerError, 500), message([text("two")])])
    cfg = cfg_for(cl)
    _, i1 = LLM.call_session("S", "q1", "a", None, cfg)
    LLM.call_session("S", "q2", "b", i1["session_id"], cfg)
    assert cl.kwargs[1]["messages"] == cl.kwargs[2]["messages"]
    assert len(cl.kwargs[1]["messages"]) == 3


def test_the_caller_contract_session_id_row_ok(tmp_path):
    cl = FakeClient([message([text("one")], cr=40, i=3)])
    t, info = LLM.call_session("S", "q", "tag", None, cfg_for(cl, tmp_path))
    assert set(info) == {"session_id", "row", "ok"} and info["row"]["cache_read_tokens"] == 40 and info["row"]["input_tokens"] == 43 and info["row"]["session_id"] == info["session_id"]
    assert rows(tmp_path)[0] == info["row"]


def test_a_mid_output_fallback_leaves_out_the_thinking_before_the_fallback_block():
    blocks = [thinking("", "OLD"), text("partial "), Block("fallback", **{"from": {"model": "a"}, "to": {"model": "b"}}), thinking("", "NEW"), text("rest")]
    cl = FakeClient([message(blocks, model="claude-sonnet-5"), message([text("next")])])
    cfg = cfg_for(cl)
    t, i1 = LLM.call_session("S", "q1", "a", None, cfg)
    assert t == "partial rest" and i1["row"]["answered_by"] == "claude-sonnet-5"
    LLM.call_session("S", "q2", "b", i1["session_id"], cfg)
    assert [b["type"] for b in cl.kwargs[1]["messages"][1]["content"]] == ["text", "fallback", "thinking", "text"]
    assert cl.kwargs[1]["messages"][1]["content"][2]["signature"] == "NEW"


# --------------------------------------------------------------------------- usage log, capture, key
def test_usage_rows_for_sessions_and_capture(tmp_path):
    cl = FakeClient([message([text("one")], i=10, cr=0, cc=100), message([text("two")], i=2, cr=100, cc=20)])
    cfg = cfg_for(cl, tmp_path)
    with LLM.capture() as got:
        _, i1 = LLM.call_session("S", "q1", "a", None, cfg)
        _, i2 = LLM.call_session("S", "q2", "b", i1["session_id"], cfg)
    assert got == [i1["row"], i2["row"]] == rows(tmp_path)
    assert (i2["row"]["resumed"], i2["row"]["cache_read_tokens"], i2["row"]["input_tokens"], i2["row"]["resume_from"]) == (True, 100, 122, i1["session_id"])
    with LLM.capture() as other:
        pass
    assert other == []


def test_the_key_never_reaches_a_log_a_row_or_a_session_file(monkeypatch, tmp_path, caplog, capsys, sleeps):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    caplog.set_level("DEBUG")
    cl = FakeClient([http_error(anthropic.InternalServerError, 500, f"upstream said {KEY}"), message([text("fine")]), http_error(anthropic.BadRequestError, 400, f"invalid x-api-key {KEY}")])
    cfg = cfg_for(cl, tmp_path)
    _, i1 = LLM.call_session("S", "q", "a", None, cfg)
    _, i2 = LLM.call_session("S", "q", "b", i1["session_id"], cfg)
    assert i2["row"]["ok"] is False and "[key]" in i2["row"]["error"]
    out = capsys.readouterr()
    blob = "".join(p.read_text() for p in (tmp_path / "run").rglob("*") if p.is_file()) + caplog.text + out.out + out.err + json.dumps([i1["row"], i2["row"]])
    assert KEY not in blob and "SECRETKEY" not in blob
    assert all(KEY not in json.dumps(kw) for kw in cl.kwargs)                      # and it is never put into a request


# --------------------------------------------------------------------------- the client
def test_importing_the_module_does_not_import_the_sdk():
    root = str(Path(__file__).resolve().parents[1])
    code = f"import sys; sys.path.insert(0, {root!r}); import cotap.optim.llm; assert 'anthropic' not in sys.modules"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root)
    assert p.returncode == 0, p.stderr


def test_the_default_client_is_the_sdk_client_without_its_own_retries(monkeypatch):
    made = []

    class Fake(FakeClient):
        def __init__(self, **kw):
            super().__init__()
            made.append(kw)
    monkeypatch.setattr(anthropic, "Anthropic", Fake)
    LLM.set_client(None)
    assert LLM.call("S", "U", "t", LLM.LLMConfig(timeout_s=99)) == "ok"
    assert LLM.call("S", "U", "t", LLM.LLMConfig(timeout_s=99)) == "ok"
    assert made == [{"max_retries": 0, "timeout": 99}]                              # one client per process, the SDK's retries off, no key passed in


def test_the_injected_client_wins_and_the_blocked_default_fails_the_call(sleeps, tmp_path):
    LLM._client.expect = True
    t = LLM.call("S", "U", "t", LLM.LLMConfig(run_dir=tmp_path / "run"))             # the conftest's guard client: the API is not reachable from a test
    assert t is None and "AssertionError" in rows(tmp_path)[0]["error"]
    cl = FakeClient()
    LLM.set_client(cl)
    assert LLM.call("S", "U", "t") == "ok" and len(cl.requests) == 1


def test_the_configure_default_is_used_without_an_explicit_config(tmp_path):
    cl = FakeClient()
    LLM.configure(LLM.LLMConfig(client=cl, run_dir=tmp_path / "run", model="zz"))
    assert LLM.call("S", "U", "t") == "ok" and cl.kwargs[0]["model"] == "zz" and LLM.get_config().model == "zz"
    LLM.configure(effort="low")
    assert LLM.get_config().effort == "low" and LLM.get_config().model == "zz"


# --------------------------------------------------------------------------- the real SDK on a mock transport
def _sse(ev, d):
    return f"event: {ev}\ndata: {json.dumps(d)}\n\n"


def _wire_client(seen, stop="end_turn", hit=0):
    def handler(req):
        seen.append((dict(req.headers), json.loads(req.content)))
        usage = {"input_tokens": 10, "output_tokens": 1, "cache_creation_input_tokens": 5, "cache_read_input_tokens": hit}
        body = "".join([
            _sse("message_start", {"type": "message_start", "message": {"id": "m1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "content": [], "stop_reason": None,
                                                                         "stop_sequence": None, "usage": usage}}),
            _sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            _sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG123"}}),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
            _sse("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "hello"}}),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 1}),
            _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 7}}),
            _sse("message_stop", {"type": "message_stop"})])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
    return anthropic.Anthropic(api_key="sk-ant-TEST-NOT-A-KEY", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.mark.parametrize("fallback", [True, False])
def test_the_real_sdk_puts_the_request_on_the_wire_and_parses_the_stream(fallback, tmp_path):
    seen = []
    cfg = LLM.LLMConfig(client=_wire_client(seen), run_dir=tmp_path / "run", refusal_fallback=fallback)
    t, i1 = LLM.call_session("SYS", "hi", "t", None, cfg)
    assert t == "hello" and i1["row"]["input_tokens"] == 15 and i1["row"]["output_tokens"] == 7 and i1["row"]["answered_by"] == "claude-sonnet-5-5"
    t, i2 = LLM.call_session("SYS", "again", "t", i1["session_id"], cfg)
    headers, body = seen[1]
    assert {k: v for k, v in body.items() if k != "messages"} == {"model": "claude-sonnet-5-5", "max_tokens": 64000, "system": "SYS", "stream": True, "output_config": {"effort": "high"},
                                                                  "cache_control": {"type": "ephemeral"}, **({"fallbacks": "default"} if fallback else {})}
    assert "thinking" not in body
    assert ("server-side-fallback-2026-07-01" in headers.get("anthropic-beta", "")) is fallback
    assert body["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "SIG123"}      # the thinking block goes back as it came
    assert body["messages"][1]["content"][1]["text"] == "hello" and body["messages"][2] == {"role": "user", "content": "again"}


def test_the_real_sdk_truncated_stream_is_a_failed_attempt(sleeps, tmp_path):
    seen = []
    cfg = LLM.LLMConfig(client=_wire_client(seen, stop="max_tokens"), run_dir=tmp_path / "run")
    assert LLM.call("S", "U", "t", cfg, attempts=1) is None and "max_tokens" in rows(tmp_path)[0]["error"]

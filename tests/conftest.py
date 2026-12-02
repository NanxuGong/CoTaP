"""Tests never reach the Anthropic API: every test starts with a process-wide LLM client that fails loudly, no API key in the environment and a socket guard that refuses any
connection to a non-local address; every LLM call of a test goes through a fake."""
import socket

import pytest

from cotap.optim import llm as LLM


class _Blocked:
    """stands in for ``anthropic.Anthropic``: any request fails the test that made it"""

    def __init__(self):
        self.messages = self.beta = self
        self.hits, self.expect = 0, False       # a test that provokes the guard on purpose sets ``expect``

    def stream(self, **kw):
        self.hits += 1
        raise AssertionError("a test reached the Anthropic API (inject a fake client with cotap.optim.llm.set_client or LLMConfig(client=...))")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    LLM.reset_state()
    guard = _Blocked()
    LLM.set_client(guard)
    monkeypatch.setattr(LLM, "_cfg", None)
    real = socket.socket.connect

    def guarded(self, addr, *a, **k):
        host = addr[0] if isinstance(addr, tuple) and addr else None
        if self.family in (socket.AF_INET, socket.AF_INET6) and host not in ("127.0.0.1", "::1", "localhost", "0.0.0.0", None):
            raise AssertionError(f"a test tried to connect to {addr!r}")
        return real(self, addr, *a, **k)
    monkeypatch.setattr(socket.socket, "connect", guarded)
    yield
    assert guard.hits == 0 or guard.expect, "a test reached the Anthropic API through the process-wide client"
    LLM.reset_state()

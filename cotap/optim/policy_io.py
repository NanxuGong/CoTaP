"""Generation adapters and prompt helpers of the policy optimizer: how the pilot rollouts talk to the policy.

The pilot stage (cotap/optim/pilot.py) generates extra answers of the policy with a hint in view.  The generation call is INJECTED (``generate(prompt_token_ids, image, sampling)``), so the
logic is testable without a model; the adapters that build it from verl's trainer (``make_adapters``, ``make_generate``, ``make_generate_lp``, ``limits_from_trainer``) are in the last
section of this file.  The prompt helpers here put a hint into the context the policy sees:

    question_prompt_ids   the prompt of a rollout with "Guidance: <hint>" appended to the question (hint after the question)
    with_hint             the observation of a tool call with the hint appended (hint after the last tool output)
    last_tool_obs_index   the observation segment that holds the output of the last executed tool
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from cotap.train.rollout_access import ReplayKit, Rollout


# =========================================================================== configuration
@dataclass(frozen=True)
class Limits:
    """the generation limits of a continuation (the training agent loop's: response 6144, context 16384, 2048 tokens per turn)."""
    response_length: int = 6144
    max_model_len: int = 16384
    max_tokens_per_turn: int = 2048


# =========================================================================== hints in the context
def with_hint(obs: Sequence[str], role: str, hint: str) -> List[str]:
    """the observation with the hint appended: tool role -> one more tool message "Guidance: <hint>"; user role (the reminder) -> the hint appended to the reminder text."""
    obs = list(obs)
    return obs + ["Guidance: " + hint] if role == "tool" else [obs[0] + "\n\nGuidance: " + hint]


class NoRoom(RuntimeError):
    """the response / context budget is used up before a turn's generation request: no request is issued and the continuation counts as failed."""


def last_tool_obs_index(r: Rollout) -> Optional[int]:
    """index of the last observation segment that holds the output of an EXECUTED tool (the record's turns: ``Rollout.obs_real``; an observation that only answers an invalid or rejected
    call does not count -- the environment's error message is not tool output), or None.  Without ``obs_real`` (token-less tests): the record's tool names of that observation are not
    empty; without those too: role "tool", an unfilled role counts as tool."""
    obss = r.obs_segs()
    for k in range(len(obss) - 1, -1, -1):
        if r.obs_real is not None and k < len(r.obs_real):
            ok = r.obs_real[k]
        else:
            ok = bool(r.obs_names[k]) if k < len(r.obs_names) else obss[k].role in (None, "tool")
        if ok:
            return k
    return None


def question_prompt_ids(kit: ReplayKit, r: Rollout, hint: Optional[str], env: Any = None) -> List[int]:
    """The prompt of rollout ``r`` with ``"\\n\\nGuidance: <hint>"`` appended to the user's question text (no hint: the prompt itself), re-encoded by the token stream (one image placeholder)
    and the placeholder expanded to the number of placeholders of the stored prompt.  The same encoding WITHOUT the hint must reproduce the stored prompt exactly, else ValueError
    (``prompt_mismatch``)."""
    import copy

    env = env or kit.start_env(r)
    msgs = copy.deepcopy(env.messages)
    if hint:
        user = msgs[-1]
        if isinstance(user.get("content"), list):
            txt = next((c for c in reversed(user["content"]) if c.get("type") == "text"), None)
            if txt is None:
                raise ValueError("the user message has no text part")
            txt["text"] = txt["text"] + "\n\nGuidance: " + hint
        else:
            user["content"] = str(user["content"]) + "\n\nGuidance: " + hint
    pad = kit.stream.image_pad_id
    n_pad = r.prompt_ids.count(pad)

    def expand(ids: List[int]) -> List[int]:
        if pad not in ids:
            return list(ids)
        k = ids.index(pad)
        return ids[:k] + [pad] * max(1, n_pad) + ids[k + 1:]

    if expand(kit.stream.initial(env.messages, env.tools)) != list(r.prompt_ids):
        raise ValueError("prompt_mismatch: the re-encoded prompt differs from the stored one")
    return expand(kit.stream.initial(msgs, env.tools))


# =========================================================================== adapters: verl's trainer -> the injected functions
class AsyncRunner:
    """one asyncio event loop in a daemon thread; ``run(coro)`` blocks the calling thread until the coroutine is done, so thread pools can issue many requests through
    the (async) LLM client at once."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._main, name="cotap-async", daemon=True)
        self.thread.start()

    def _main(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro: Any, timeout: Optional[float] = None) -> Any:
        """block until the coroutine is done; ``timeout`` (seconds, None = wait forever): on expiry the coroutine's task is CANCELLED and TimeoutError raised."""
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return fut.result(timeout)
        except (cf.TimeoutError, TimeoutError):
            fut.cancel()
            raise TimeoutError(f"the request exceeded {timeout} s and was cancelled")


def limits_from_trainer(trainer: Any, max_tokens_per_turn: int = 2048) -> Limits:
    """response_length = data.max_response_length; max_model_len = rollout.max_model_len (prompt length + response length of the launch script)."""
    cfg = trainer.config
    return Limits(response_length=int(cfg.data.max_response_length), max_model_len=int(cfg.actor_rollout_ref.rollout.max_model_len),
                  max_tokens_per_turn=max_tokens_per_turn)


def _mm_kwargs(trainer: Any) -> Optional[Dict[str, Any]]:
    """data.mm_processor_kwargs, the same value the agent loop passes."""
    kw = trainer.config.data.get("mm_processor_kwargs", {}) or {}
    return dict(kw) or None


def make_adapters(trainer: Any) -> Tuple[Callable[..., List[int]], Limits]:
    """(generate, limits) sharing one LLM client and one event-loop thread; ``generate`` takes its deadline per call (the sampling dict's ``_timeout_s``)."""
    runner = AsyncRunner()
    return make_generate(trainer, runner), limits_from_trainer(trainer)


def abort_remote(client: Any, runner: Any, request_id: str, wait_s: float = 10.0) -> bool:
    """best-effort abort of a timed-out generation request on the server, ONLY when the client offers a way to (``abort_request`` / ``abort_generation``); verl 0.9.1's LLMServerClient has none (it
    re-labels each turn with a fresh vLLM request id), so there the cancelled task is all that can be done.  -> whether an abort was sent.  Never raises."""
    for name in ("abort_request", "abort_generation"):
        fn = getattr(client, name, None)
        if callable(fn):
            try:
                r = fn(request_id)
                if asyncio.iscoroutine(r):
                    runner.run(r, wait_s)
                return True
            except Exception:                                           # noqa: BLE001
                return False
    return False


def make_generate(trainer: Any, runner: Optional[AsyncRunner] = None) -> Callable[[List[int], Any, Dict[str, Any]], List[int]]:
    """``generate(prompt_token_ids, image, sampling) -> token_ids`` through ``trainer.get_llm_client()`` (LLMServerClient.generate, which
    de-duplicates the image placeholders and attaches ``image_data`` exactly like a training rollout).  The replicas must be awake (Replicas.wake).  Thread safe."""
    from uuid import uuid4

    client = trainer.get_llm_client()
    runner = runner or AsyncRunner()
    mm = _mm_kwargs(trainer)

    def generate(prompt_token_ids: Sequence[int], image: Any, sampling: Mapping[str, Any]) -> List[int]:
        sp = dict(sampling)
        timeout = sp.pop("_timeout_s", None)                    # this request's deadline (seconds); without it the call waits
        rid = uuid4().hex
        try:
            out = runner.run(client.generate(rid, prompt_ids=list(prompt_token_ids), sampling_params=sp,
                                             image_data=[image] if image is not None else None, mm_processor_kwargs=mm), timeout)
        except TimeoutError as exc:
            raise TimeoutError(f"{exc}; remote abort sent: {abort_remote(client, runner, rid)}") from None
        return [int(t) for t in out.token_ids]

    return generate


def make_generate_lp(trainer: Any, runner: Optional[AsyncRunner] = None) -> Callable[[List[int], Any, Dict[str, Any]], Tuple[List[int], List[float]]]:
    """pilot rollouts: ``generate(prompt_token_ids, image, sampling) -> (token_ids, their log-probs)``, ``make_generate`` plus the per-token log-probs of the sampled tokens.  The caller puts
    ``"logprobs": True`` in ``sampling`` (verl's vLLM server turns that into ``logprobs=0`` and returns the sampled token's log-prob; the training rollouts get theirs the
    same way, so the pilot log-probs are the numbers the training rows carry).  A reply without one log-prob per token raises.  Same deadline convention (``_timeout_s``) and thread safety."""
    from uuid import uuid4

    client = trainer.get_llm_client()
    runner = runner or AsyncRunner()
    mm = _mm_kwargs(trainer)

    def generate(prompt_token_ids: Sequence[int], image: Any, sampling: Mapping[str, Any]) -> Tuple[List[int], List[float]]:
        sp = dict(sampling)
        timeout = sp.pop("_timeout_s", None)
        sp["logprobs"] = True
        rid = uuid4().hex
        try:
            out = runner.run(client.generate(rid, prompt_ids=list(prompt_token_ids), sampling_params=sp,
                                             image_data=[image] if image is not None else None, mm_processor_kwargs=mm), timeout)
        except TimeoutError as exc:
            raise TimeoutError(f"{exc}; remote abort sent: {abort_remote(client, runner, rid)}") from None
        ids = [int(t) for t in out.token_ids]
        lp = getattr(out, "log_probs", None)
        if lp is None or len(lp) != len(ids):
            raise RuntimeError(f"generate: {len(ids)} tokens but {None if lp is None else len(lp)} log-probs (is logprobs on in the sampling params?)")
        return ids, [float(x) for x in lp]

    return generate

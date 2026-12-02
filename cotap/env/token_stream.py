"""Token stream of an image-seeing episode, compatible with verl's continuous token builder for Qwen vision-language models, so that training sees exactly the tokens the evaluation sees.

    initial     the chat template (tools listed, thinking off) of [system, user(image, text)], tokenised: ONE <|image_pad|> between <|vision_start|> and <|vision_end|>
                (vLLM expands it from the image; verl keeps the expanded ids and de-duplicates them before calling vLLM, so both agree after de-duplication)
    generated   the generated tokens as generated (+ "\\n" after <|im_end|>)
    tool delta  one tool message per executed call, as one tool group (suffix diff over synthetic messages, as verl does):
                "<|im_start|>user\\n<tool_response>\\n{o1}\\n</tool_response>\\n<tool_response>\\n{o2}\\n</tool_response><|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
    user delta  one user message (the reminder after a turn without tool call), rendered as verl renders a single non-tool message:
                "<|im_start|>user\\n{reminder}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

_SYN_SYSTEM = {"role": "system", "content": "continuous token synthetic system"}
_SYN_USER = {"role": "user", "content": "continuous token synthetic user"}


def _syn_assistant(n: int) -> Dict[str, Any]:
    """Assistant turn with n tool calls, as verl's ``_synthetic_assistant_for_tools`` builds it."""
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"continuous_token_call_{i}", "type": "function", "function": {"name": "dummy_tool", "arguments": {}}}
        for i in range(n)]}


def _ids(x: Any) -> List[int]:
    if isinstance(x, Mapping) or hasattr(x, "keys"):
        x = x["input_ids"]
    if x and isinstance(x[0], list):
        x = x[0]
    return [int(t) for t in x]


class MMTokenStream:
    def __init__(self, processor: Any, enable_thinking: bool = False):
        self.proc = processor
        self.tok = processor.tokenizer
        self.kw: Dict[str, Any] = {"enable_thinking": bool(enable_thinking)}
        nl = self.tok.encode("\n", add_special_tokens=False)
        assert len(nl) == 1, nl
        self.newline_id = nl[0]
        self.im_end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.image_pad_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self._delta: Dict[tuple, List[int]] = {}

    def render_text(self, messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Mapping[str, Any]]],
                    add_generation_prompt: bool) -> str:
        return self.proc.apply_chat_template(list(messages), tools=list(tools) if tools else None, tokenize=False,
                                             add_generation_prompt=add_generation_prompt, **self.kw)

    def encode(self, text: str) -> List[int]:
        return _ids(self.tok(text, add_special_tokens=False))

    def initial(self, messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Mapping[str, Any]]]) -> List[int]:
        ids = self.encode(self.render_text(messages, tools, True))
        assert ids.count(self.image_pad_id) <= 1, "expected at most one (collapsed) image placeholder"
        return ids

    def tool_delta(self, observations: Union[str, Sequence[str]],
                   tools: Optional[Sequence[Mapping[str, Any]]] = None) -> List[int]:
        obs = (observations,) if isinstance(observations, str) else tuple(observations)
        if obs not in self._delta:
            syn = _syn_assistant(len(obs))
            prefix = self.encode(self.render_text([_SYN_SYSTEM, _SYN_USER, syn], tools, False))
            full = self.encode(self.render_text([_SYN_SYSTEM, _SYN_USER, syn] +
                                                [{"role": "tool", "content": o} for o in obs], tools, True))
            if full[: len(prefix)] != prefix:
                raise ValueError("tool-response suffix diff failed")
            if len(self._delta) > 50000:
                self._delta.clear()
            self._delta[obs] = full[len(prefix):]
        return list(self._delta[obs])

    def append_tool(self, stream: List[int], observations: Union[str, Sequence[str]],
                    tools: Optional[Sequence[Mapping[str, Any]]] = None) -> List[int]:
        add = [self.newline_id] if stream and stream[-1] == self.im_end_id else []
        return add + self.tool_delta(observations, tools)

    def user_delta(self, text: str, tools: Optional[Sequence[Mapping[str, Any]]] = None) -> List[int]:
        key = ("<user>", text)
        if key not in self._delta:
            prefix = self.encode(self.render_text([_SYN_SYSTEM, _SYN_USER], tools, False))
            full = self.encode(self.render_text([_SYN_SYSTEM, _SYN_USER, {"role": "user", "content": text}], tools,
                                                True))
            if full[: len(prefix)] != prefix:
                raise ValueError("user-message suffix diff failed")
            self._delta[key] = full[len(prefix):]
        return list(self._delta[key])

    def append_user(self, stream: List[int], text: str,
                    tools: Optional[Sequence[Mapping[str, Any]]] = None) -> List[int]:
        add = [self.newline_id] if stream and stream[-1] == self.im_end_id else []
        return add + self.user_delta(text, tools)

    def append_obs(self, stream: List[int], observations: Sequence[str], role: str,
                   tools: Optional[Sequence[Mapping[str, Any]]] = None) -> List[int]:
        """Tokens to append after an env step: ``role`` = env.obs_role ("tool": one tool group, "user": one message)."""
        if role == "user":
            assert len(observations) == 1, observations
            return self.append_user(stream, observations[0], tools)
        return self.append_tool(stream, observations, tools)

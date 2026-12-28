"""Test an agent without calling a model.

`ScriptedModel` is a model that plays the turns it is given, in order, and
records what the agent sent it. It is a real `ChatBase`: the agent runs its
whole loop (tools, `prepare_tools`, output validators, streaming) on it, with
no network and no API key.

```python
from gwenflow import Agent
from gwenflow.testing import ScriptedModel, tool_call

model = ScriptedModel([tool_call("total", prefixes=["70"]), "Sales are 1 250 €."])
agent = Agent(llm=model, tools=[total])

response = agent.run("What are the sales?")

assert response.content == "Sales are 1 250 €."
assert model.tools_offered[0] == ["total"]
assert model.requests[1][-1].role == "tool"  # the second request carries the tool result
```
"""

import itertools
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field, fields
from typing import Any, Callable, Iterator, List, Optional, Sequence, Union

from gwenflow.llms.base import ChatBase
from gwenflow.types import Message, ModelResponse, RequestUsage, TextContent, ToolCall

Turn = Union[str, ToolCall, Sequence[ToolCall], ModelResponse, Callable[[List[Message]], Any]]

__all__ = ["ScriptExhaustedError", "ScriptedModel", "tool_call"]

_CALL_IDS = itertools.count(1)


class ScriptExhaustedError(AssertionError):
    """The agent asked the model for more turns than the script holds."""


def tool_call(name: str, /, **arguments: Any) -> ToolCall:
    """A call the scripted model makes to the tool `name`, with these arguments."""
    return ToolCall(id=f"call_{next(_CALL_IDS)}", name=name, arguments=json.dumps(arguments))


@dataclass
class _Script:
    """What the copies of a model share: a handoff runs on a copy and plays the same script."""

    turns: List[Any]
    played: int = 0
    requests: List[List[Message]] = field(default_factory=list)
    tools_offered: List[List[str]] = field(default_factory=list)
    system_prompts: List[Optional[str]] = field(default_factory=list)


@dataclass(kw_only=True, init=False)
class ScriptedModel(ChatBase):
    """A model that answers with the turns of a script instead of calling a provider.

    A turn is a text (a final answer), a `tool_call(...)` or a list of them, a
    `ModelResponse` for anything else (a finish reason, a usage), or a function
    `(messages) -> turn` that decides from what the agent sent.

    `requests` holds the messages of each request, `tools_offered` the names of
    the tools offered with it and `system_prompts` its system prompt, in order.
    A request beyond the end of the script raises `ScriptExhaustedError`.

    The settings of a real client (`temperature`, `max_tokens`, `reasoning_effort`...)
    are accepted and kept, and change nothing in what is played. A harness applies its
    `model_settings` to a copy of the model: read them on `agent.llm`.
    """

    chunk_size: int = 8
    """Characters per chunk when the agent streams: an answer arrives in several pieces."""

    # The settings of the provider clients. They change nothing in what the script plays:
    # they are kept so that a harness with `model_settings` loads on a scripted model as it
    # does on a real one, and so that a test can read what the agent's model was given.
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    n: Optional[int] = None
    stop: Any = None
    stop_sequences: Any = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Any = None
    seed: Optional[int] = None
    random_seed: Optional[int] = None
    logprobs: Any = None
    top_logprobs: Optional[int] = None
    prompt_cache_key: Optional[str] = None
    reasoning_effort: Optional[str] = None
    thinking: Any = None
    cache_system_prompt: Any = None
    timeout: Any = None
    max_retries: Optional[int] = None
    response_format: Any = None

    def __init__(
        self,
        turns: Sequence[Turn],
        *,
        model: str = "scripted",
        context_window: int = 128_000,
        chunk_size: int = 8,
        usage: Optional[RequestUsage] = None,
        **settings: Any,
    ):
        super().__init__(model=model, context_window=context_window)
        known = {f.name for f in fields(self)}
        unknown = sorted(set(settings) - known)
        if unknown:
            raise TypeError(f"ScriptedModel has no setting {unknown}.")
        for name, value in settings.items():
            setattr(self, name, value)
        self.chunk_size = chunk_size
        self.usage = usage or RequestUsage(input_tokens=10, output_tokens=5)
        self._script = _Script(turns=list(turns))

    # -- what the test reads ---------------------------------------------------

    @property
    def requests(self) -> List[List[Message]]:
        return self._script.requests

    @property
    def tools_offered(self) -> List[List[str]]:
        return self._script.tools_offered

    @property
    def system_prompts(self) -> List[Optional[str]]:
        return self._script.system_prompts

    @property
    def remaining(self) -> int:
        """Turns of the script the agent has not asked for yet."""
        return len(self._script.turns) - self._script.played

    # -- the model ---------------------------------------------------------------

    def _next(self, input: Any) -> ModelResponse:
        script = self._script
        messages = list(self.input_to_message_list(input)) if input is not None else []
        script.requests.append(messages)
        script.tools_offered.append([tool.name for tool in self.tools or []])
        script.system_prompts.append(
            next((m.content for m in messages if getattr(m, "role", None) == "system"), self.system_prompt)
        )
        if script.played >= len(script.turns):
            raise ScriptExhaustedError(
                f"The script holds {len(script.turns)} turn(s) and the agent asked for one more "
                f"(request {len(script.requests)})."
            )
        turn = script.turns[script.played]
        script.played += 1
        if callable(turn) and not isinstance(turn, (str, ToolCall, ModelResponse)):
            turn = turn(messages)
        return self._response(turn)

    def _response(self, turn: Any) -> ModelResponse:
        if isinstance(turn, ModelResponse):
            return turn
        if isinstance(turn, str):
            return ModelResponse(parts=[TextContent(content=turn)], finish_reason="stop", usage=self.usage)
        calls = [turn] if isinstance(turn, ToolCall) else list(turn) if isinstance(turn, (list, tuple)) else []
        if not calls or not all(isinstance(call, ToolCall) for call in calls):
            raise TypeError(
                "A turn of a ScriptedModel is a text, a `tool_call(...)`, a list of them, a ModelResponse "
                f"or a function that returns one of these, got {turn!r}."
            )
        return ModelResponse(parts=calls, finish_reason="tool_calls", usage=self.usage)

    def invoke(self, input: Any = None, **kwargs: Any) -> ModelResponse:
        return self._next(input)

    async def ainvoke(self, input: Any = None, **kwargs: Any) -> ModelResponse:
        return self._next(input)

    def stream(self, input: Any = None, **kwargs: Any) -> Iterator[ModelResponse]:
        turn = self._next(input)
        text = turn.content or ""
        for start in range(0, len(text), max(self.chunk_size, 1)):
            yield ModelResponse(parts=[TextContent(content=text[start : start + self.chunk_size])])
        yield ModelResponse(parts=list(turn.tool_calls or []), finish_reason=turn.finish_reason, usage=turn.usage)

    async def astream(self, input: Any = None, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        for chunk in self.stream(input):
            yield chunk

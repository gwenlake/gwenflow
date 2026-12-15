import json
import os
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple, Type, Union
from urllib.parse import urlparse

from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from pydantic import BaseModel

from gwenflow.llms.base import ChatBase, normalize_finish_reason, normalize_model_name
from gwenflow.logger import logger
from gwenflow.telemetry import tracer
from gwenflow.tools import BaseTool
from gwenflow.types import (
    AudioContent,
    Message,
    ModelResponse,
    RequestUsage,
    TextContent,
    ThinkingContent,
    ToolCall,
)
from gwenflow.utils import extract_json_str, make_pydantic_schema_strict_json

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def _split_think_tags(content: str) -> Tuple[Optional[str], str]:
    """Pull <think>...</think> blocks out of a full string.

    Returns (thinking_or_None, remaining_text). Used as a fallback for local
    models (Gemma 3, Qwen3, DeepSeek-R1 distills) whose servers emit reasoning
    inline rather than in a dedicated `reasoning_content` field.
    """
    blocks = _THINK_BLOCK_RE.findall(content)
    if not blocks:
        return None, content
    remaining = _THINK_BLOCK_RE.sub("", content).strip()
    thinking = "\n\n".join(b.strip() for b in blocks)
    return thinking, remaining


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL)
_TOOL_CALL_NAME_RE = re.compile(r"^(?:<function=)?\s*([A-Za-z0-9_.-]+)\s*>?")
_TOOL_CALL_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _recover_tool_calls(content: str, tool_names: set) -> Tuple[List[ToolCall], str]:
    """Pull tool calls the model wrote as text out of a full string.

    Returns (calls, remaining_text). Used as a fallback for local models (Qwen3
    in particular) that write their calls as ``<tool_call>`` markup the server
    does not always parse, so they come back in `content` instead of
    `tool_calls`. Handles ``<tool_call><function=NAME><parameter=KEY>VALUE
    </parameter></function></tool_call>``, the same with the ``<function=`` tag
    dropped, and ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.
    Only names in `tool_names` are recovered; anything else stays text.
    """
    if not content or "<tool_call>" not in content:
        return [], content
    calls: List[ToolCall] = []
    for match in _TOOL_CALL_BLOCK_RE.finditer(content):
        body = match.group(1).strip()
        if body.startswith("{"):
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                continue
            name = data.get("name")
            arguments = data.get("arguments", data.get("parameters", {}))
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
        else:
            found = _TOOL_CALL_NAME_RE.match(body)
            if not found:
                continue
            name = found.group(1)
            arguments = dict(_TOOL_CALL_PARAM_RE.findall(body))
        if name in tool_names and isinstance(arguments, dict):
            calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:24]}", name=name, arguments=json.dumps(arguments)))
    if not calls:
        return [], content
    return calls, _TOOL_CALL_BLOCK_RE.sub("", content).strip()


class _ThinkTagStreamExtractor:
    """Streaming state machine that splits <think>...</think> from text chunks.

    Tags can straddle chunk boundaries, so we keep a small tail buffer
    (len(tag) - 1 chars) before emitting, to avoid mis-classifying a partial tag.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, text: str) -> List[Tuple[str, str]]:
        self._buf += text
        out: List[Tuple[str, str]] = []
        while self._buf:
            if self._in_think:
                idx = self._buf.find(_THINK_CLOSE)
                if idx == -1:
                    safe = len(self._buf) - (len(_THINK_CLOSE) - 1)
                    if safe > 0:
                        out.append(("thinking", self._buf[:safe]))
                        self._buf = self._buf[safe:]
                    break
                if idx > 0:
                    out.append(("thinking", self._buf[:idx]))
                self._buf = self._buf[idx + len(_THINK_CLOSE) :]
                self._in_think = False
            else:
                idx = self._buf.find(_THINK_OPEN)
                if idx == -1:
                    safe = len(self._buf) - (len(_THINK_OPEN) - 1)
                    if safe > 0:
                        out.append(("text", self._buf[:safe]))
                        self._buf = self._buf[safe:]
                    break
                if idx > 0:
                    out.append(("text", self._buf[:idx]))
                self._buf = self._buf[idx + len(_THINK_OPEN) :]
                self._in_think = True
        return out

    def flush(self) -> List[Tuple[str, str]]:
        if not self._buf:
            return []
        kind = "thinking" if self._in_think else "text"
        out = [(kind, self._buf)]
        self._buf = ""
        return out


def _audio_delta_to_part(audio: Any) -> Optional[AudioContent]:
    """Build an AudioContent from a streaming `delta.audio` chunk (gpt-4o-audio).

    Returns None when the delta carries no payload. The chunk shape is roughly
    {id?, data?, transcript?, expires_at?}; we surface the base64 data and/or
    transcript fragment and stash id/expires_at in `extra` so downstream
    consumers can correlate chunks belonging to the same audio response.
    """
    if audio is None:
        return None
    data = getattr(audio, "data", None) or ""
    transcript = getattr(audio, "transcript", None)
    if not data and not transcript:
        return None
    extra: Dict[str, Any] = {}
    for attr in ("id", "expires_at"):
        val = getattr(audio, attr, None)
        if val is not None:
            extra[attr] = val
    return AudioContent(data=data, transcript=transcript, extra=extra)


def _give_tool_calls_their_own_ids(tool_calls: List[ToolCall], messages: List[Message]) -> None:
    """Give every tool call an id of its own in the conversation it answers, in place.

    A tool result is matched to its call by id, by the API and by the
    compaction (`DeduplicateReads` takes two results with one id for one
    call's), yet some OpenAI-compatible servers send no id, or the same one on
    every call (`call_1`, turn after turn). A call keeps the id the server gave
    it unless that id is empty, already used in `messages` (by a call or a
    result) or by an earlier call of the same response; it then gets a new one.
    Stateless: the conversation sent to the model is what the id must be unique
    in, so a reloaded history needs nothing more.
    """
    used: set = set()
    for message in messages:
        if getattr(message, "tool_call_id", None):
            used.add(str(message.tool_call_id))
        for call in getattr(message, "tool_calls", None) or []:
            call_id = call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
            if call_id:
                used.add(str(call_id))
    for call in tool_calls:
        if not call.id or call.id in used:
            call.id = f"call_{uuid.uuid4().hex[:24]}"
        used.add(call.id)


def _accumulate_tool_call_deltas(
    deltas: Any,
    tool_calls: List[ToolCall],
    by_index: Dict[int, ToolCall],
) -> None:
    """Merge a chunk's `delta.tool_calls` fragments into `tool_calls`, in place.

    Fragments are keyed by `index`, which is what the streaming protocol uses to
    tell parallel tool calls apart: `id` only rides on the opening fragment, and
    some OpenAI-compatible servers never send one at all. `by_index` carries that
    mapping across chunks; `tool_calls` keeps them in arrival order.

    Servers disagree on what an opening fragment contains, so nothing is assumed:
    `function` and its fields are all Optional in the SDK, and vLLM opens a call
    with `arguments` unset before streaming the JSON.
    """
    for tc in deltas or []:
        fn = getattr(tc, "function", None)
        delta_name = (getattr(fn, "name", None) or "") if fn else ""
        delta_arguments = (getattr(fn, "arguments", None) or "") if fn else ""

        index = getattr(tc, "index", None)
        key = 0 if index is None else index
        current = by_index.get(key)

        # A different id on a known index means the server reused that index for
        # another call rather than continuing the previous one.
        if current is not None and tc.id and current.id and tc.id != current.id:
            current = None

        if current is None:
            current = ToolCall(id=tc.id, name="", arguments="")
            tool_calls.append(current)
            by_index[key] = current
        elif tc.id and not current.id:
            current.id = tc.id

        # Most servers send the name once, some repeat it on every fragment.
        # Only concatenate a fragment that actually adds something.
        if delta_name and delta_name != current.name:
            current.name += delta_name
        current.arguments += delta_arguments


def response_to_openai_dict(response: ModelResponse) -> Dict[str, Any]:
    """Serialize a ModelResponse to an OpenAI ChatCompletion-shaped dict.

    Thinking goes into `message.reasoning` (the field used by gpt-5 / o-series
    via Chat Completions). For the DeepSeek `reasoning_content` variant, use
    `response_to_deepseek_dict` from `gwenflow.llms.deepseek`.
    """
    message: Dict[str, Any] = {"role": "assistant", "content": response.text}

    if response.thinking is not None:
        message["reasoning"] = response.thinking

    if response.tool_calls:
        message["tool_calls"] = [tc.to_message_dict() for tc in response.tool_calls]

    completion: Dict[str, Any] = {
        "id": response.id,
        "object": "chat.completion",
        "created": int(response.created_at.timestamp()),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": response.finish_reason,
            }
        ],
    }

    if response.usage is not None:
        usage_dict: Dict[str, Any] = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        if response.usage.details:
            usage_dict["completion_tokens_details"] = response.usage.details
        completion["usage"] = usage_dict

    return completion


# Models that take function tools on OpenAI's Chat Completions only with `reasoning_effort="none"`
# (400 otherwise, their default being "medium"). The ones that refuse "none" as well (gpt-6-astra,
# gpt-6.1-sol, gpt-6.2-*, gpt-6.3-astra) take tools on the Responses API only: `ResponseOpenAI`.
_TOOLS_WITHOUT_REASONING = re.compile(
    r"(gpt-5\.6(-sol|-terra|-luna)?|gpt-6-sol|gpt-6-luna|gpt-6\.1-terra)(-\d{4}-\d{2}-\d{2})?"
)


@dataclass(kw_only=True)
class ChatOpenAI(ChatBase):
    model: str = "gpt-6-luna"

    # model parameters
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    max_completion_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[Dict[int, float]] = None
    response_format: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None
    seed: Optional[int] = None
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None
    prompt_cache_key: Optional[str] = None

    # reasoning / thinking
    reasoning_effort: Optional[str] = None
    """For reasoning models: 'none' | 'low' | 'medium' | 'high'... (the levels depend on the model).
    Left to None with tools, it is sent as 'none' to the models OpenAI's Chat Completions only serves
    tools with that way (gpt-6-luna, gpt-5.6...); use `ResponseOpenAI` to have both."""

    extract_think_tags: bool = False
    """If True, extract inline <think>...</think> blocks from content into thinking parts.
    Use for local models served via OpenAI-compatible APIs (Gemma 3, Qwen3,
    DeepSeek-R1 distills) when the server doesn't expose a `reasoning_content` field."""

    # clients
    client: Optional[OpenAI] = None
    async_client: Optional[AsyncOpenAI] = None

    # client parameters
    api_key: Optional[str] = None
    organization: Optional[str] = None
    base_url: Optional[str] = None
    timeout: Optional[Union[float, int]] = None
    max_retries: Optional[int] = None
    default_headers: Optional[Dict[str, str]] = None

    def _get_client_params(self) -> Dict[str, Any]:
        api_key = self.api_key
        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY")
        if api_key is None:
            raise ValueError(
                "The api_key client option must be set either by passing api_key to the client or by setting the OPENAI_API_KEY environment variable"
            )

        organization = self.organization
        if organization is None:
            organization = os.environ.get("OPENAI_ORG_ID")

        client_params = {
            "api_key": api_key,
            "organization": organization,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "default_headers": self.default_headers,
        }

        client_params = {k: v for k, v in client_params.items() if v is not None}

        return client_params

    def _calls_openai_api(self) -> bool:
        """Whether requests go to OpenAI itself, not to a compatible server, a router or a gateway."""
        client = self.client or self.async_client
        url = client.base_url if client is not None else self.base_url or os.environ.get("OPENAI_BASE_URL")
        return not url or (urlparse(str(url)).hostname or "").endswith("api.openai.com")

    @property
    def _model_params(self) -> Dict[str, Any]:
        model_params = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "n": self.n,
            "stop": self.stop,
            "max_tokens": self.max_tokens or self.max_completion_tokens,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
            "logit_bias": self.logit_bias,
            "seed": self.seed,
            "logprobs": self.logprobs,
            "top_logprobs": self.top_logprobs,
            "reasoning_effort": self.reasoning_effort,
            "prompt_cache_key": self.prompt_cache_key,
        }

        if self.tools and self.tool_type == "fncall":
            model_params["tools"] = [self._tool_to_openai(tool) for tool in self.tools]
            model_params["tool_choice"] = self.tool_choice or "auto"
            if (
                self.reasoning_effort is None
                and _TOOLS_WITHOUT_REASONING.fullmatch(normalize_model_name(self.model))
                and self._calls_openai_api()
            ):
                model_params["reasoning_effort"] = "none"

        if model_params["max_tokens"] and self.get_reasoning_model() and self._calls_openai_api():
            # OpenAI's reasoning models refuse `max_tokens`
            model_params["max_completion_tokens"] = model_params.pop("max_tokens")

        if self.response_format:
            if isinstance(self.response_format, type) and issubclass(self.response_format, BaseModel):
                raw_schema = self.response_format.model_json_schema()
                strict_schema = make_pydantic_schema_strict_json(raw_schema)

                model_params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": self.response_format.__name__, "strict": True, "schema": strict_schema},
                }
            else:
                model_params["response_format"] = self.response_format

        model_params = {k: v for k, v in model_params.items() if v is not None}

        return model_params

    def _tool_to_openai(self, tool: BaseTool) -> dict:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.parameters,
            },
        }

    def get_client(self) -> OpenAI:
        if self.client:
            return self.client
        client_params = self._get_client_params()
        self.client = OpenAI(**client_params)
        return self.client

    def get_async_client(self) -> AsyncOpenAI:
        if self.async_client:
            return self.async_client
        client_params = self._get_client_params()
        self.async_client = AsyncOpenAI(**client_params)
        return self.async_client

    _CONTEXT_WINDOW_KEYS = ("max_model_len", "context_length", "context_window", "max_context_length")

    def discover_context_window(self) -> Optional[int]:
        """Read the model's context window from the server's `/models` listing.

        OpenAI itself does not publish it, but OpenAI-compatible servers do:
        vLLM as `max_model_len` (the value actually enforced, which can be
        lower than the model's nominal window), others as `context_length` or
        `context_window`. Returns None when the server says nothing.
        """
        try:
            for model in self.get_client().models.list():
                if model.id != self.model:
                    continue
                extra = getattr(model, "model_extra", None) or {}
                for key in self._CONTEXT_WINDOW_KEYS:
                    value = extra.get(key)
                    if isinstance(value, int) and value > 0:
                        return value
                return None
        except Exception as e:  # noqa: BLE001 — discovery is best-effort
            logger.warning(f"Could not read the context window of '{self.model}' from the server: {e}")
        return None

    def _format_response(self, response: str, response_format: Any = None) -> Any:
        if response is None:
            return None
        json_dict = isinstance(response_format, dict) and response_format.get("type") == "json_object"
        pydantic = isinstance(response_format, type) and issubclass(response_format, BaseModel)
        if json_dict or pydantic:
            try:
                return json.loads(extract_json_str(response))
            except (json.JSONDecodeError, TypeError, ValueError):
                return response
        return response

    def _format_message(self, message: Message) -> Dict[str, Any]:
        """Format a message into the format expected by OpenAI."""
        return message.to_openai()

    def _get_usage(self, completion: Union[ChatCompletion, ChatCompletionChunk]) -> RequestUsage:
        if not hasattr(completion, "usage"):
            return None
        if not completion.usage:
            return None
        details = {}
        if hasattr(completion.usage, "completion_tokens_details"):
            if completion.usage.completion_tokens_details:
                details = completion.usage.completion_tokens_details.model_dump()
        input_tokens = completion.usage.prompt_tokens or 0
        cache_read_tokens = 0
        cache_write_tokens = 0
        prompt_details = getattr(completion.usage, "prompt_tokens_details", None)
        if prompt_details is not None:
            cache_read_tokens = getattr(prompt_details, "cached_tokens", 0) or 0
            cache_write_tokens = getattr(prompt_details, "cache_write_tokens", 0) or 0
        return RequestUsage(
            input_tokens=input_tokens,
            output_tokens=completion.usage.completion_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=min(cache_write_tokens, max(input_tokens - cache_read_tokens, 0)),
            details=details,
        )

    def _parse_response(self, completion: ChatCompletion) -> ModelResponse:
        parts = []
        for block in completion.choices:
            msg = block.message

            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)

            content = msg.content

            if self.extract_think_tags and content:
                tag_thinking, content = _split_think_tags(content)
                if tag_thinking and not reasoning:
                    reasoning = tag_thinking

            if reasoning:
                parts.append(ThinkingContent(content=reasoning))
            if content:
                parts.append(TextContent(content=content))

            audio = getattr(msg, "audio", None)
            if audio is not None and getattr(audio, "data", None):
                extra: Dict[str, Any] = {}
                for attr in ("id", "expires_at"):
                    val = getattr(audio, attr, None)
                    if val is not None:
                        extra[attr] = val
                parts.append(
                    AudioContent(
                        data=audio.data,
                        format=getattr(audio, "format", "wav") or "wav",
                        transcript=getattr(audio, "transcript", None),
                        extra=extra,
                    )
                )

            tool_calls = msg.tool_calls
            if tool_calls is not None and len(tool_calls) > 0:
                try:
                    tool_calls = [
                        ToolCall(id=t.id, name=t.function.name, arguments=t.function.arguments) for t in tool_calls
                    ]
                    parts.extend(tool_calls)
                except Exception as e:
                    logger.warning(f"Error processing tool calls: {e}")

        if self.tools and not any(isinstance(p, ToolCall) for p in parts):
            # Any BaseTool carries its name (Tool, but also ReadFileTool & co. from
            # the coding bundle); only raw OpenAI-shaped dicts need unpacking.
            names = {t.name if isinstance(t, BaseTool) else t.get("function", {}).get("name") for t in self.tools}
            recovered: list = []
            for part in parts:
                calls, rest = _recover_tool_calls(part.content, names) if isinstance(part, TextContent) else ([], "")
                if not calls:
                    recovered.append(part)
                    continue
                logger.info(f"Recovered {len(calls)} tool call(s) the model wrote as text: {[c.name for c in calls]}")
                if rest:
                    recovered.append(TextContent(content=rest))
                recovered.extend(calls)
            parts = recovered

        cut_short = next(
            filter(None, (normalize_finish_reason(getattr(c, "finish_reason", None)) for c in completion.choices)), None
        )
        model_response = ModelResponse(
            parts=parts,
            finish_reason=cut_short or "stop",
            usage=self._get_usage(completion),
        )

        if self.response_format:
            model_response.parsed = self._format_response(model_response.text, response_format=self.response_format)

        return model_response

    @tracer.llm(name="LLM Invoke")
    def invoke(self, input: Union[str, List[Message], List[Dict[str, str]]]) -> ModelResponse:
        try:
            messages_for_model = self.input_to_message_list(input)
            response: ChatCompletion = self.get_client().chat.completions.create(
                model=self.model,
                messages=[self._format_message(m) for m in messages_for_model],
                **self._model_params,
            )
        except Exception as e:
            raise RuntimeError(f"Error in calling openai API: {e}") from e

        model_response = self._parse_response(response)
        _give_tool_calls_their_own_ids(model_response.tool_calls, messages_for_model)
        return model_response

    @tracer.llm(name="LLM Async Invoke")
    async def ainvoke(self, input: Union[str, List[Message], List[Dict[str, str]]]) -> ModelResponse:
        try:
            messages_for_model = self.input_to_message_list(input)
            response: ChatCompletion = await self.get_async_client().chat.completions.create(
                model=self.model,
                messages=[self._format_message(m) for m in messages_for_model],
                **self._model_params,
            )
        except Exception as e:
            raise RuntimeError(f"Error in calling openai API: {e}") from e

        model_response = self._parse_response(response)
        _give_tool_calls_their_own_ids(model_response.tool_calls, messages_for_model)
        return model_response

    @tracer.llm(name="LLM Stream")
    def stream(self, input: Union[str, List[Message], List[Dict[str, str]]]) -> Iterator[ModelResponse]:
        try:
            messages_for_model = self.input_to_message_list(input)
            completion = self.get_client().chat.completions.create(
                model=self.model,
                messages=[self._format_message(m) for m in messages_for_model],
                stream=True,
                stream_options={"include_usage": True},
                **self._model_params,
            )

            _full_tool_calls: List[ToolCall] = []
            _tool_calls_by_index: Dict[int, ToolCall] = {}
            tool_calls_sent = False
            cut_short = None
            cut_short_sent = False
            think_extractor = _ThinkTagStreamExtractor() if self.extract_think_tags else None

            for chunk in completion:
                response = ModelResponse()

                if chunk.choices:
                    delta: ChoiceDelta = chunk.choices[0].delta

                    reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if reasoning_delta:
                        response.parts.append(ThinkingContent(content=reasoning_delta))

                    content_delta = getattr(delta, "content", None)
                    if content_delta:
                        if think_extractor is not None:
                            for kind, segment in think_extractor.feed(content_delta):
                                if not segment:
                                    continue
                                if kind == "thinking":
                                    response.parts.append(ThinkingContent(content=segment))
                                else:
                                    response.parts.append(TextContent(content=segment))
                        else:
                            response.parts.append(TextContent(content=content_delta))

                    audio_part = _audio_delta_to_part(getattr(delta, "audio", None))
                    if audio_part is not None:
                        response.parts.append(audio_part)

                    if hasattr(delta, "tool_calls") and delta.tool_calls:
                        _accumulate_tool_call_deltas(delta.tool_calls, _full_tool_calls, _tool_calls_by_index)

                    if _full_tool_calls:
                        response.parts.extend(_full_tool_calls)

                    finish_reason = chunk.choices[0].finish_reason
                    cut_short = normalize_finish_reason(finish_reason) or cut_short
                    if finish_reason == "tool_calls" and _full_tool_calls:
                        _give_tool_calls_their_own_ids(_full_tool_calls, messages_for_model)
                        tool_calls_sent = True

                    has_streamable = (
                        response.content
                        or response.thinking
                        or any(isinstance(p, AudioContent) for p in response.parts)
                    )
                    if has_streamable:
                        yield response
                    elif len(response.tool_calls) > 0 and finish_reason == "tool_calls":
                        yield response

                else:
                    if hasattr(response, "usage"):
                        response.usage = self._get_usage(chunk)
                        if cut_short:
                            # The answer was cut short (`length`, `content_filter`): the usage
                            # chunk, last of the stream, says so and hands over the calls.
                            if _full_tool_calls and not tool_calls_sent:
                                _give_tool_calls_their_own_ids(_full_tool_calls, messages_for_model)
                                response.parts.extend(_full_tool_calls)
                                tool_calls_sent = True
                            response.finish_reason = cut_short
                            cut_short_sent = True
                        yield response

            # A server that ends the stream otherwise than on `finish_reason:
            # "tool_calls"` (`stop`, or no reason at all, as some local engines
            # do) still asked for these calls: they must not be lost.
            if _full_tool_calls and not tool_calls_sent:
                _give_tool_calls_their_own_ids(_full_tool_calls, messages_for_model)
                yield ModelResponse(parts=list(_full_tool_calls), finish_reason=cut_short)
            elif cut_short and not cut_short_sent:
                # No usage chunk carried the reason: say so last.
                yield ModelResponse(finish_reason=cut_short)

        except Exception as e:
            raise RuntimeError(f"Error in calling openai API: {e}") from e

    @tracer.llm(name="LLM Async Astream")
    async def astream(self, input: Union[str, List[Message], List[Dict[str, str]]]) -> AsyncIterator[ModelResponse]:
        try:
            messages_for_model = self.input_to_message_list(input)
            completion = await self.get_async_client().chat.completions.create(
                model=self.model,
                messages=[self._format_message(m) for m in messages_for_model],
                stream=True,
                stream_options={"include_usage": True},
                **self._model_params,
            )

            _full_tool_calls: List[ToolCall] = []
            _tool_calls_by_index: Dict[int, ToolCall] = {}
            tool_calls_sent = False
            cut_short = None
            cut_short_sent = False
            think_extractor = _ThinkTagStreamExtractor() if self.extract_think_tags else None

            async for chunk in completion:
                response = ModelResponse()

                if chunk.choices:
                    delta: ChoiceDelta = chunk.choices[0].delta

                    reasoning_delta = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if reasoning_delta:
                        response.parts.append(ThinkingContent(content=reasoning_delta))

                    content_delta = getattr(delta, "content", None)
                    if content_delta:
                        if think_extractor is not None:
                            for kind, segment in think_extractor.feed(content_delta):
                                if not segment:
                                    continue
                                if kind == "thinking":
                                    response.parts.append(ThinkingContent(content=segment))
                                else:
                                    response.parts.append(TextContent(content=segment))
                        else:
                            response.parts.append(TextContent(content=content_delta))

                    audio_part = _audio_delta_to_part(getattr(delta, "audio", None))
                    if audio_part is not None:
                        response.parts.append(audio_part)

                    if hasattr(delta, "tool_calls") and delta.tool_calls:
                        _accumulate_tool_call_deltas(delta.tool_calls, _full_tool_calls, _tool_calls_by_index)

                    if _full_tool_calls:
                        response.parts.extend(_full_tool_calls)

                    finish_reason = chunk.choices[0].finish_reason
                    cut_short = normalize_finish_reason(finish_reason) or cut_short
                    if finish_reason == "tool_calls" and _full_tool_calls:
                        _give_tool_calls_their_own_ids(_full_tool_calls, messages_for_model)
                        tool_calls_sent = True

                    has_streamable = (
                        response.content
                        or response.thinking
                        or any(isinstance(p, AudioContent) for p in response.parts)
                    )
                    if has_streamable:
                        yield response
                    elif len(response.tool_calls) > 0 and finish_reason == "tool_calls":
                        yield response

                else:
                    if hasattr(response, "usage"):
                        response.usage = self._get_usage(chunk)
                        if cut_short:
                            # The answer was cut short (`length`, `content_filter`): the usage
                            # chunk, last of the stream, says so and hands over the calls.
                            if _full_tool_calls and not tool_calls_sent:
                                _give_tool_calls_their_own_ids(_full_tool_calls, messages_for_model)
                                response.parts.extend(_full_tool_calls)
                                tool_calls_sent = True
                            response.finish_reason = cut_short
                            cut_short_sent = True
                        yield response

            # A server that ends the stream otherwise than on `finish_reason:
            # "tool_calls"` (`stop`, or no reason at all, as some local engines
            # do) still asked for these calls: they must not be lost.
            if _full_tool_calls and not tool_calls_sent:
                _give_tool_calls_their_own_ids(_full_tool_calls, messages_for_model)
                yield ModelResponse(parts=list(_full_tool_calls), finish_reason=cut_short)
            elif cut_short and not cut_short_sent:
                # No usage chunk carried the reason: say so last.
                yield ModelResponse(finish_reason=cut_short)

        except Exception as e:
            raise RuntimeError(f"Error in calling openai API: {e}") from e

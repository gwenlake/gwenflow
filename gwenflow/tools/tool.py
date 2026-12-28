import asyncio
import collections.abc
import contextvars
import dataclasses
import enum
import inspect
import itertools
import json
import re
import types
import typing
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Iterator

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, create_model
from tenacity import RetryError, retry, retry_if_exception, stop_after_attempt, wait_exponential

from gwenflow.exceptions import ModelRetry
from gwenflow.logger import logger
from gwenflow.types.run_context import RunContext, context_parameter

# The context of the run that is calling a tool, bound by the agent around the call.
_RUN_CONTEXT: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("gwenflow_run_context", default=None)


def _is_failure(error: BaseException) -> bool:
    """Whether a tool that raised `error` is run again.

    `ModelRetry` is a request to the model, not a failure. An interruption that is not an
    `Exception` (`asyncio.CancelledError`, `KeyboardInterrupt`, `SystemExit`) stops the run:
    running the tool again would swallow the cancellation of a stopped or timed out run.
    """
    return isinstance(error, Exception) and not isinstance(error, ModelRetry)


_RETRY_FAILURES = retry_if_exception(_is_failure)


@contextmanager
def bind_run_context(context: RunContext | None) -> Iterator[None]:
    """Make `context` the one a tool receives while it is called (see `RunContext`)."""
    token = _RUN_CONTEXT.set(context)
    try:
        yield
    finally:
        _RUN_CONTEXT.reset(token)


def current_run_context() -> RunContext | None:
    return _RUN_CONTEXT.get()


def _require_sync_context(async_method: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(f"An event loop is running. Use `await {async_method}`.")


def _parse_docstring(func) -> tuple[str, dict[str, str]]:
    """Extract the summary and per-parameter descriptions from a docstring.

    Supports Google style (Args:) and reStructuredText style (:param name:).
    Returns (summary, {param_name: description}).
    """
    docstring = inspect.getdoc(func)
    if not docstring:
        return "", {}

    lines = docstring.splitlines()

    # --- RST style: :param name: description ---
    rst_params: dict[str, str] = {}
    for line in lines:
        m = re.match(r"\s*:param\s+(\w+)\s*:\s*(.*)", line)
        if m:
            rst_params[m.group(1)] = m.group(2).strip()

    # --- Summary: everything before the first section header or :param ---
    section_re = re.compile(r"^(\w[\w\s]*):\s*$")
    summary_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if section_re.match(stripped) or re.match(r":param\s", stripped):
            break
        summary_lines.append(stripped)
    summary = " ".join(line for line in summary_lines if line).strip()

    if rst_params:
        return summary, rst_params

    # --- Google style: Args: / Parameters: section ---
    args_headers = {"args", "arguments", "parameters"}
    other_headers = re.compile(r"^(\w[\w\s]*):\s*$")
    param_line = re.compile(r"^[ \t]{2,}(\w+)(?:\s*\([^)]*\))?\s*:\s*(.*)")

    google_params: dict[str, str] = {}
    in_args = False
    current_param: str | None = None
    current_desc: list[str] = []

    for line in lines:
        stripped = line.strip()
        section_m = other_headers.match(stripped)
        if section_m:
            if current_param:
                google_params[current_param] = " ".join(current_desc).strip()
                current_param, current_desc = None, []
            in_args = section_m.group(1).lower() in args_headers
            continue

        if not in_args:
            continue

        param_m = param_line.match(line)
        if param_m:
            if current_param:
                google_params[current_param] = " ".join(current_desc).strip()
            current_param = param_m.group(1)
            current_desc = [param_m.group(2).strip()] if param_m.group(2).strip() else []
        elif current_param and stripped:
            current_desc.append(stripped)

    if current_param:
        google_params[current_param] = " ".join(current_desc).strip()

    return summary, google_params


_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}
_ARRAYS = (list, tuple, set, frozenset, collections.abc.Sequence, collections.abc.Set, collections.abc.Iterable)
_OBJECTS = (dict, collections.abc.Mapping)
_ANYTHING = (Any, object)


def _enum_schema(values: list) -> dict | None:
    """`{"type": ..., "enum": [...]}` for values of one JSON type; `None` for mixed or other values."""
    kinds = {type(value) for value in values}
    if len(kinds) != 1 or next(iter(kinds)) not in _JSON_TYPES:
        return None
    return {"type": _JSON_TYPES[kinds.pop()], "enum": values}


def _inline_refs(schema: Any, definitions: dict, seen: tuple = ()) -> Any:
    """A pydantic JSON schema with its `$ref`s replaced by what they point to.

    The schema of a parameter sits inside the schema of the tool, where a
    pointer to its own `$defs` would lead nowhere. A model that contains
    itself cannot be written out: that part is left as a plain object.
    """
    if isinstance(schema, list):
        return [_inline_refs(item, definitions, seen) for item in schema]
    if not isinstance(schema, dict):
        return schema
    reference = schema.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/$defs/"):
        name = reference[len("#/$defs/") :]
        if name in seen or name not in definitions:
            return {"type": "object"}
        rest = {key: value for key, value in schema.items() if key != "$ref"}
        return {**_inline_refs(definitions[name], definitions, (*seen, name)), **_inline_refs(rest, definitions, seen)}
    return {key: _inline_refs(value, definitions, seen) for key, value in schema.items() if key != "$defs"}


def _model_schema(annotation: Any) -> dict | None:
    """The JSON schema of a pydantic model or of a dataclass."""
    try:
        if issubclass(annotation, BaseModel):
            schema = annotation.model_json_schema()
        else:
            schema = TypeAdapter(annotation).json_schema()
    except Exception:
        return None
    return _inline_refs(schema, schema.get("$defs", {}))


def _annotation_schema(annotation: Any) -> dict | None:
    """The JSON schema an annotation describes, or `None` when it says nothing usable."""
    if annotation in _JSON_TYPES:
        return {"type": _JSON_TYPES[annotation]}
    if annotation is type(None):
        return {"type": "null"}
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    if origin is typing.Annotated:
        return _annotation_schema(args[0])
    if origin is typing.Union or origin is types.UnionType:
        real = [arg for arg in args if arg is not type(None)]
        return _annotation_schema(real[0]) if len(real) == 1 else None  # `Optional[X]`; a real union says nothing
    if origin is typing.Literal:
        return _enum_schema([value for value in args if value is not None])

    container = origin or annotation
    if isinstance(container, type):
        if origin is None and issubclass(container, enum.Enum):
            return _enum_schema([member.value for member in container])
        if origin is None and (issubclass(container, BaseModel) or dataclasses.is_dataclass(container)):
            return _model_schema(container)
        if issubclass(container, (str, bytes)):
            return None
        if issubclass(container, _OBJECTS):
            schema: dict = {"type": "object"}
            if len(args) == 2 and args[0] is str and args[1] not in _ANYTHING:
                schema["additionalProperties"] = _annotation_schema(args[1]) or {"type": "string"}
            return schema
        if issubclass(container, _ARRAYS):
            schema = {"type": "array"}
            items = [arg for arg in args if arg is not Ellipsis]
            if len(items) == 1 and items[0] not in _ANYTHING:  # `List[X]`, `Tuple[X, ...]`
                schema["items"] = _annotation_schema(items[0]) or {"type": "string"}
            return schema
    return None


def _resolved_annotations(func) -> dict:
    """The annotations of `func` with those written as text resolved, when they can be."""
    try:
        return typing.get_type_hints(func, include_extras=True)
    except Exception:
        return {}


def function_to_json_schema(func, name: str = None, description: str = None, typed: bool = False) -> dict:
    """Convert a Python function into an OpenAI-compatible tool schema.

    By default only the bare types `str`, `int`, `float`, `bool`, `list` and
    `dict` are told to the model; every other annotation is sent as
    `"string"`. With ``typed=True`` the schema follows the annotations:
    `List[X]` and the other sequences are arrays of X, `Dict[str, X]` an
    object, `Optional[X]` is X, `Literal` and `Enum` are an `enum`, a pydantic
    model or a dataclass its JSON schema. A union of several types, a
    parameter without annotation and anything else stay `"string"`.

    Parameter descriptions are resolved in priority order:
      1. pydantic Field(description=...) as the parameter default
      2. Docstring Args / :param section
    The function description resolves as:
      1. Explicit ``description`` argument
      2. Docstring summary (first paragraph)
      3. Raw ``func.__doc__``
    A first parameter annotated ``RunContext`` is given by the agent, not by the
    model: it is left out of the schema.
    """
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }

    try:
        signature = inspect.signature(func)
    except ValueError as e:
        raise ValueError(f"Failed to get signature for function {func.__name__}: {str(e)}") from e

    doc_summary, doc_params = _parse_docstring(func)
    context_param = context_parameter(func)
    resolved = _resolved_annotations(func) if typed else {}

    parameters = {}
    for param in signature.parameters.values():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.name == context_param:
            continue
        param_type = type_map.get(param.annotation, "string")

        # Priority: Field(description=...) > docstring > nothing
        if hasattr(param.default, "description"):
            param_desc = param.default.description
        else:
            param_desc = doc_params.get(param.name, "")

        entry: dict = {"type": param_type}
        if typed:
            entry = dict(_annotation_schema(resolved.get(param.name, param.annotation)) or entry)
        if param_desc:
            entry["description"] = param_desc
        parameters[param.name] = entry

    required = [
        param.name
        for param in signature.parameters.values()
        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and param.name != context_param
        and (param.default is inspect.Parameter.empty or hasattr(param.default, "description"))
    ]

    return {
        "type": "function",
        "function": {
            "name": name or func.__name__,
            "description": description or doc_summary or func.__doc__ or "",
            "parameters": {
                "type": "object",
                "properties": parameters,
                "required": required,
            },
        },
    }


def arguments_model(func: Callable[..., Any], name: str, context_param: str | None = None) -> type[BaseModel]:
    """The pydantic model the arguments of a tool are validated against.

    One field per parameter of `func`, with its annotation and its default; the
    `RunContext` parameter is left out. Arguments the function does not have
    are refused, unless it takes `**kwargs`.
    """
    resolved = _resolved_annotations(func)
    fields: dict[str, Any] = {}
    extra = "forbid"
    for param in inspect.signature(func).parameters.values():
        if param.name in ("self", "cls") or param.name == context_param:
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            extra = "allow"
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        annotation = resolved.get(param.name, param.annotation)
        if annotation is inspect.Parameter.empty:
            annotation = Any
        fields[param.name] = (annotation, ... if param.default is inspect.Parameter.empty else param.default)
    config = ConfigDict(extra=extra, arbitrary_types_allowed=True, protected_namespaces=())
    try:
        with warnings.catch_warnings():  # a parameter may be called `schema` or `json`
            warnings.simplefilter("ignore", UserWarning)
            model = create_model(f"{name}_arguments", __config__=config, **fields)
            model.model_rebuild(force=True)  # an annotation that cannot be resolved fails here
            return model
    except Exception as e:  # an annotation pydantic cannot build a validator for
        raise TypeError(
            f"Tool {name!r}: `validate_arguments=True` needs annotations pydantic can validate ({e})."
        ) from e


def _invalid_arguments(name: str, error: ValidationError) -> str:
    """What the model reads when the arguments it sent do not fit the tool."""
    lines = []
    for item in error.errors(include_url=False):
        where = ".".join(str(part) for part in item["loc"]) or "arguments"
        line = f"- {where}: {item['msg']}"
        if item["type"] not in ("missing", "extra_forbidden"):
            line += f" (received {item['input']!r})"
        lines.append(line)
    return f"Invalid arguments for tool '{name}':\n" + "\n".join(lines) + "\nCorrect them and call the tool again."


@dataclass
class ToolReturn:
    """A tool result that carries data for the application next to what the model reads.

    Return it from a tool when the application needs more than the text the
    model gets, the sources a search cited for instance. `return_value` is
    sent to the model, cast to text like any tool result. `metadata` never
    is: the application reads it on `ToolResponse.metadata`, on the tool
    `Message` (`extra["tool_metadata"]`) and on `AgentEventToolCompleted.tool_metadata`.
    """

    return_value: Any = None
    metadata: Any = None


@dataclass
class ToolDefinition:
    """What the model is told of a tool: its name, its description and the JSON schema of its arguments.

    `prepare_tools` receives one per tool of the agent, built for the model request to
    come, and returns those to offer. A definition is a copy: it holds no reference to the
    tool or to its function, and what is changed on it (`description`, `parameters`) is
    sent to the model for that request only.
    """

    name: str
    description: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)


def _typed_schema(name: str | None, typed_schema: bool | None, validate_arguments: bool) -> bool:
    """Whether the schema of a tool follows the annotations: asked for, or implied by the validation."""
    if validate_arguments and typed_schema is False:
        raise ValueError(
            f"Tool {name!r}: `validate_arguments=True` needs a typed schema, and `typed_schema=False` was given. "
            "The arguments are validated against the annotations: with the default schema the model is told "
            'that a `List[str]` is a `"string"`, and would be refused for sending one. Leave `typed_schema` out.'
        )
    return bool(typed_schema) or bool(validate_arguments)


@dataclass(kw_only=True)
class BaseTool(ABC):
    name: str = field(default=None)
    description: str = field(default=None)
    parameters: dict[str, Any] = field(default=None)
    function_schema: dict[str, Any] = field(default=None)
    max_results: int = 50
    max_retries: int | None = 3
    requires_approval: bool = False
    """The agent runs the tool only after the user approved the call, and runs it once:
    `max_retries` is ignored, since a failure after the side effect (a write that timed
    out) would repeat a change the user approved a single time."""
    typed_schema: bool | None = field(default=None, kw_only=True)
    """The schema sent to the model follows the annotations (`List[str]` is an array of
    strings, `Optional[int]` an integer, `Literal` an enum) instead of sending as
    `"string"` everything but the bare types. The tool then receives what the schema
    says: a list, an integer. See `function_to_json_schema`. Left out, it is False,
    unless the tool validates its arguments (`validate_arguments`): validating implies a
    typed schema. Once the tool is built it reads True or False."""
    validate_arguments: bool = field(default=False, kw_only=True)
    """The arguments the model sends are validated against the annotations before the tool
    runs, and converted to them (`"2025"` becomes `2025` for an `int`). Arguments that do
    not fit are not passed to the tool: the model reads what is wrong (`ModelRetry`) and
    calls again. The schema of a tool that validates follows the annotations
    (`typed_schema`), so that the model is asked for what the validation accepts;
    `typed_schema=False` with `validate_arguments=True` is refused."""
    _context_param: str | None = field(default=None, init=False, repr=False)
    """Name of the parameter that takes the `RunContext`, when the tool asks for one."""
    _arguments_model: Any = field(default=None, init=False, repr=False)
    """The model `validate_arguments` checks the arguments against."""

    def _implementation(self) -> Callable[..., Any]:
        """The function whose signature describes the tool."""
        return self._run

    def _validated(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The arguments to run the tool with: as sent, or validated and converted."""
        if not self.validate_arguments:
            return kwargs
        if self._arguments_model is None:
            self._arguments_model = arguments_model(self._implementation(), self.name, self._context_param)
        try:
            checked = self._arguments_model.model_validate(kwargs)
        except ValidationError as e:
            raise ModelRetry(_invalid_arguments(self.name, e)) from e
        return {key: getattr(checked, key, value) for key, value in kwargs.items()}

    def __post_init__(self):
        self._context_param = context_parameter(self._run)
        self.typed_schema = _typed_schema(self.name or type(self).__name__, self.typed_schema, self.validate_arguments)
        self.function_schema = function_to_json_schema(self._run, typed=self.typed_schema)
        if self.name is None:
            self.name = self.function_schema["function"]["name"]
        if self.description is None:
            self.description = self.function_schema["function"]["description"]
        if self.parameters is None:
            self.parameters = self.function_schema["function"]["parameters"]
        if self.validate_arguments:  # a signature that cannot be validated is refused now, not on a call
            self._arguments_model = arguments_model(self._implementation(), self.name, self._context_param)

    @property
    def takes_context(self) -> bool:
        """Whether the tool receives the `RunContext` of the run that calls it."""
        return self._context_param is not None

    def _with_context(self, function: Callable[..., Any]) -> Callable[..., Any]:
        """`function`, given the run context when the tool takes one.

        The context is rebuilt on each attempt, so that `retry` counts them, on
        top of the times the tool already sent the model back to work in this
        run (`ModelRetry`). A tool called outside an agent gets the context
        passed by its caller, or an empty one.
        """
        name = self._context_param
        if name is None:
            return function
        bound = current_run_context()
        attempts = itertools.count()

        def arguments(kwargs: dict[str, Any]) -> dict[str, Any]:
            given = kwargs.get(name)
            context = bound or (given if isinstance(given, RunContext) else RunContext(tool_name=self.name))
            return {**kwargs, name: replace(context, retry=context.retry + next(attempts))}

        if inspect.iscoroutinefunction(function):

            async def acall(**kwargs: Any) -> Any:
                return await function(**arguments(kwargs))

            return acall

        def call(**kwargs: Any) -> Any:
            return function(**arguments(kwargs))

        return call

    def _cast_response_to_str(self, response) -> str:
        if response is None:
            return None
        if isinstance(response, str):
            return response
        elif isinstance(response, BaseModel):
            return response.model_dump_json(exclude_none=True)
        try:
            return json.dumps(response, ensure_ascii=False)
        except Exception as e:
            logger.error(e)
            return str(response)

    @abstractmethod
    def _run(self, **kwargs: Any) -> Any:
        """Actual implementation of the tool."""

    async def _arun(self, **kwargs: Any) -> Any:
        """Run a synchronous tool off the event loop unless it has an async implementation."""
        return await asyncio.to_thread(self._run, **kwargs)

    def _max_attempts(self) -> int | None:
        """One attempt for a tool that requires approval (see `requires_approval`)."""
        return 1 if self.requires_approval else self.max_retries

    def _cast_result(self, response: Any) -> str | ToolReturn:
        """The text of a tool result; a `ToolReturn` keeps its metadata, with its value cast."""
        if isinstance(response, ToolReturn):
            return ToolReturn(
                return_value=self._cast_response_to_str(response.return_value), metadata=response.metadata
            )
        return self._cast_response_to_str(response)

    def run(self, **kwargs: Any) -> str | ToolReturn:
        kwargs = self._validated(kwargs)
        attempts = self._max_attempts()
        _retry = retry(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=_RETRY_FAILURES,
            reraise=True,
        )
        try:
            response = _retry(self._with_context(self._run))(**kwargs)
        except RetryError as e:
            logger.error(f"Tool {self.name} failed after {attempts} retries: {e}")
            raise
        return self._cast_result(response)

    async def arun(self, **kwargs: Any) -> str | ToolReturn:
        if type(self)._arun is BaseTool._arun:
            return await asyncio.to_thread(self.run, **kwargs)
        return await self._arun_with_retries(self._arun, **kwargs)

    async def _arun_with_retries(self, function: Callable, /, **kwargs: Any) -> str | ToolReturn:
        kwargs = self._validated(kwargs)
        attempts = self._max_attempts()
        _retry = retry(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            retry=_RETRY_FAILURES,
            reraise=True,
        )
        try:
            response = await _retry(self._with_context(function))(**kwargs)
        except RetryError as e:
            logger.error(f"Tool {self.name} failed after {attempts} retries: {e}")
            raise
        return self._cast_result(response)


@dataclass(kw_only=True, init=False)
class Tool(BaseTool):
    function: Callable[..., Any] = field(default=None)

    def __init__(
        self,
        function: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        max_results: int = 50,
        max_retries: int | None = 3,
        requires_approval: bool = False,
        typed_schema: bool | None = None,
        validate_arguments: bool = False,
    ):
        self.function = function
        self.name = name
        self.description = description
        self.parameters = parameters
        self.function_schema = None
        self.max_results = max_results
        self.max_retries = max_retries
        self.requires_approval = requires_approval
        self.typed_schema = typed_schema
        self.validate_arguments = validate_arguments
        self._arguments_model = None
        self.__post_init__()

    def _implementation(self) -> Callable[..., Any]:
        return self.function if self.function is not None else self._run

    def __post_init__(self):
        if self.function is not None:
            self._context_param = context_parameter(self.function)
            name = self.name or getattr(self.function, "__name__", None)
            self.typed_schema = _typed_schema(name, self.typed_schema, self.validate_arguments)
            self.function_schema = function_to_json_schema(self.function, typed=self.typed_schema)
            if self.name is None:
                self.name = self.function_schema["function"]["name"]
            if self.description is None:
                self.description = self.function_schema["function"]["description"]
            if self.parameters is None:
                self.parameters = self.function_schema["function"]["parameters"]
            if self.validate_arguments:
                self._arguments_model = arguments_model(self.function, self.name, self._context_param)
        else:
            super().__post_init__()

    def _run(self, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.function):
            # Reached outside `run` / `arun` only: a caller that drives `_run` itself, in a thread.
            return asyncio.run(self.function(**kwargs))
        return self.function(**kwargs)

    def run(self, **kwargs: Any) -> str | ToolReturn:
        if inspect.iscoroutinefunction(self.function):
            _require_sync_context("tool.arun(...)")
            return asyncio.run(self.arun(**kwargs))
        return super().run(**kwargs)

    async def arun(self, **kwargs: Any) -> str | ToolReturn:
        if inspect.iscoroutinefunction(self.function):
            return await self._arun_with_retries(self.function, **kwargs)
        return await super().arun(**kwargs)

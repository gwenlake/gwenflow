"""Tool schemas that follow the annotations (opt-in).

By default `function_to_json_schema` sends as `"string"` every annotation but
the bare types, so the model is told to send text where the function expects a
list or a number. `strict_schema=True` on a tool makes the schema follow the
annotations. The default is unchanged: the first test pins it.
"""

import asyncio
import enum
from dataclasses import dataclass
from typing import Annotated, Any, Dict, FrozenSet, List, Literal, Optional, Sequence, Set, Tuple, Union
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, Field

from gwenflow import Agent, RunContext, Tool
from gwenflow.llms.base import ChatBase
from gwenflow.tools import BaseTool
from gwenflow.tools.tool import function_to_json_schema
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent, ToolCall


class Mode(enum.Enum):
    DEBIT = "debit"
    CREDIT = "credit"


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Period(BaseModel):
    year: int
    months: List[int] = []


class Ledger(BaseModel):
    name: str
    period: Period


class Node(BaseModel):
    name: str
    children: List["Node"] = []


@dataclass
class Window:
    start: int
    end: int = 12


DESCRIBED = Field(description="Described by a Field.")


def total(
    prefixes: List[str],
    year: Optional[int] = None,
    mode: Literal["debit", "credit"] = "debit",
):
    """Total of the accounts.

    Args:
        prefixes: Account number prefixes.
        year: The fiscal year.
        mode: Side of the ledger.
    """


def every_kind(
    ctx: RunContext[dict],
    text: str,
    count: int,
    ratio: float,
    flag: bool,
    bare_list: list,
    bare_dict: dict,
    names: List[str],
    numbers: list[int],
    sequence: Sequence[float],
    unique: Set[str],
    frozen: FrozenSet[int],
    many: Tuple[str, ...],
    pair: Tuple[str, int],
    nested: List[List[int]],
    anything: List[Any],
    by_name: Dict[str, int],
    free: Dict[str, Any],
    by_number: Dict[int, str],
    maybe: Optional[int],
    maybe_pipe: int | None,
    maybe_list: Optional[List[str]] = None,
    union: Union[int, str] = 0,
    literal: Literal["a", "b"] = "a",
    literal_int: Literal[1, 2, 3] = 1,
    literal_mixed: Literal["a", 1] = "a",
    literal_optional: Literal["a", None] = None,
    mode: Mode = Mode.DEBIT,
    level: Level = Level.LOW,
    period: Period = None,
    ledger: Ledger = None,
    node: Node = None,
    window: Window = None,
    annotated: Annotated[List[int], "ids"] = None,
    described: List[str] = DESCRIBED,
    untyped=None,
    opaque: Any = None,
    *args,
    **kwargs,
):
    """Every kind of parameter."""


EVERY_KIND_BY_DEFAULT = {
    "text": {"type": "string"},
    "count": {"type": "integer"},
    "ratio": {"type": "number"},
    "flag": {"type": "boolean"},
    "bare_list": {"type": "array"},
    "bare_dict": {"type": "object"},
    **{
        name: {"type": "string"}
        for name in (
            "names numbers sequence unique frozen many pair nested anything by_name free by_number maybe maybe_pipe "
            "maybe_list union literal literal_int literal_mixed literal_optional mode level period ledger node window "
            "annotated"
        ).split()
    },
    "described": {"type": "string", "description": "Described by a Field."},
    "untyped": {"type": "string"},
    "opaque": {"type": "string"},
}
REQUIRED = (
    "text count ratio flag bare_list bare_dict names numbers sequence unique frozen many pair nested anything "
    "by_name free by_number maybe maybe_pipe described"
).split()


def _parameters(func, **kwargs):
    return function_to_json_schema(func, **kwargs)["function"]["parameters"]


# ---------------------------------------------------------------------------
# The default is unchanged
# ---------------------------------------------------------------------------


def test_by_default_the_schema_is_what_it_was():
    """Pinned: these are the schemas sent before `strict` existed."""
    assert function_to_json_schema(total) == {
        "type": "function",
        "function": {
            "name": "total",
            "description": "Total of the accounts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prefixes": {"type": "string", "description": "Account number prefixes."},
                    "year": {"type": "string", "description": "The fiscal year."},
                    "mode": {"type": "string", "description": "Side of the ledger."},
                },
                "required": ["prefixes"],
            },
        },
    }
    parameters = _parameters(every_kind)
    assert parameters == {"type": "object", "properties": EVERY_KIND_BY_DEFAULT, "required": REQUIRED}
    assert list(parameters["properties"]) == list(EVERY_KIND_BY_DEFAULT)  # same order too

    assert function_to_json_schema(every_kind, strict=False) == function_to_json_schema(every_kind)
    assert Tool(every_kind).parameters == parameters
    assert Tool(every_kind).strict_schema is False


# ---------------------------------------------------------------------------
# strict=True
# ---------------------------------------------------------------------------


def test_the_example_of_the_documentation():
    assert _parameters(total, strict=True) == {
        "type": "object",
        "properties": {
            "prefixes": {"type": "array", "items": {"type": "string"}, "description": "Account number prefixes."},
            "year": {"type": "integer", "description": "The fiscal year."},
            "mode": {"type": "string", "enum": ["debit", "credit"], "description": "Side of the ledger."},
        },
        "required": ["prefixes"],  # `year` is optional: its default is None
    }


STRICT = {
    # bare types, as by default
    "text": {"type": "string"},
    "count": {"type": "integer"},
    "ratio": {"type": "number"},
    "flag": {"type": "boolean"},
    "bare_list": {"type": "array"},
    "bare_dict": {"type": "object"},
    # sequences
    "names": {"type": "array", "items": {"type": "string"}},
    "numbers": {"type": "array", "items": {"type": "integer"}},
    "sequence": {"type": "array", "items": {"type": "number"}},
    "unique": {"type": "array", "items": {"type": "string"}},
    "frozen": {"type": "array", "items": {"type": "integer"}},
    "many": {"type": "array", "items": {"type": "string"}},
    "pair": {"type": "array"},  # a tuple of different types: an array, its items left open
    "nested": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
    "anything": {"type": "array"},
    # mappings
    "by_name": {"type": "object", "additionalProperties": {"type": "integer"}},
    "free": {"type": "object"},
    "by_number": {"type": "object"},  # JSON keys are text
    # optional
    "maybe": {"type": "integer"},
    "maybe_pipe": {"type": "integer"},
    "maybe_list": {"type": "array", "items": {"type": "string"}},
    # enums
    "literal": {"type": "string", "enum": ["a", "b"]},
    "literal_int": {"type": "integer", "enum": [1, 2, 3]},
    "literal_optional": {"type": "string", "enum": ["a"]},
    "mode": {"type": "string", "enum": ["debit", "credit"]},
    "level": {"type": "integer", "enum": [1, 2]},
    # as by default: nothing usable in the annotation
    "union": {"type": "string"},
    "literal_mixed": {"type": "string"},
    "untyped": {"type": "string"},
    "opaque": {"type": "string"},
    # Annotated is its first argument
    "annotated": {"type": "array", "items": {"type": "integer"}},
    "described": {"type": "array", "items": {"type": "string"}, "description": "Described by a Field."},
}


@pytest.mark.parametrize("name", STRICT)
def test_each_mapping(name):
    assert _parameters(every_kind, strict=True)["properties"][name] == STRICT[name]


def test_a_pydantic_model_or_a_dataclass_gives_its_json_schema():
    properties = _parameters(every_kind, strict=True)["properties"]

    assert properties["period"] == {
        "type": "object",
        "title": "Period",
        "properties": {
            "year": {"title": "Year", "type": "integer"},
            "months": {"default": [], "items": {"type": "integer"}, "title": "Months", "type": "array"},
        },
        "required": ["year"],
    }
    assert properties["window"]["type"] == "object"
    assert properties["window"]["properties"]["start"] == {"title": "Start", "type": "integer"}
    assert properties["window"]["required"] == ["start"]


def test_a_nested_model_is_written_in_place():
    """A `$ref` to the model's own `$defs` would point nowhere inside the schema of the tool."""
    ledger = _parameters(every_kind, strict=True)["properties"]["ledger"]

    assert "$defs" not in ledger and "$ref" not in str(ledger)
    assert ledger["properties"]["period"]["properties"]["year"] == {"title": "Year", "type": "integer"}

    node = _parameters(every_kind, strict=True)["properties"]["node"]  # a model that contains itself
    assert "$ref" not in str(node)
    assert node["properties"]["children"]["items"] == {"type": "object"}


def test_the_required_parameters_the_order_and_the_context_are_the_same_in_both_modes():
    strict, default = _parameters(every_kind, strict=True), _parameters(every_kind)
    assert strict["required"] == default["required"] == REQUIRED
    assert list(strict["properties"]) == list(default["properties"])
    assert "ctx" not in strict["properties"] and "args" not in strict["properties"]


def test_annotations_written_as_text_are_resolved():
    def lookup(prefixes: "List[str]", year: "Optional[int]" = None, unknown: "NotDefinedAnywhere" = None):  # noqa: F821
        """Look accounts up."""

    assert _parameters(lookup)["properties"]["prefixes"] == {"type": "string"}  # by default, as before

    def resolvable(prefixes: "List[str]", year: "Optional[int]" = None):
        """Look accounts up."""

    assert _parameters(resolvable, strict=True)["properties"] == {
        "prefixes": {"type": "array", "items": {"type": "string"}},
        "year": {"type": "integer"},
    }
    # One name that cannot be resolved: the function is still a tool, its parameters sent as text.
    assert set(_parameters(lookup, strict=True)["properties"]) == {"prefixes", "year", "unknown"}
    assert _parameters(lookup, strict=True)["properties"]["unknown"] == {"type": "string"}


# ---------------------------------------------------------------------------
# Where tools are made
# ---------------------------------------------------------------------------


def test_tool_takes_the_switch():
    strict = Tool(total, strict_schema=True)
    assert strict.strict_schema is True
    assert strict.parameters["properties"]["prefixes"]["type"] == "array"
    assert strict.function_schema["function"]["parameters"] == strict.parameters
    assert Tool(total).parameters["properties"]["prefixes"]["type"] == "string"

    explicit = Tool(total, strict_schema=True, parameters={"type": "object", "properties": {}})
    assert explicit.parameters == {"type": "object", "properties": {}}  # given parameters win, as before


def test_a_base_tool_subclass_takes_the_switch():
    @dataclass
    class TotalTool(BaseTool):
        name: str = "total"
        description: str = "Total of the accounts."

        def _run(self, prefixes: List[str], year: Optional[int] = None) -> str:
            return f"{prefixes!r} {year!r}"

    assert TotalTool().parameters["properties"]["prefixes"] == {"type": "string"}
    assert TotalTool().strict_schema is False
    strict = TotalTool(strict_schema=True)
    assert strict.parameters["properties"] == {
        "prefixes": {"type": "array", "items": {"type": "string"}},
        "year": {"type": "integer"},
    }


def _scripted_agent(turns, **kwargs):
    script = iter(turns)

    def invoke(input=None, **kw):
        return next(script)

    async def ainvoke(input=None, **kw):
        return next(script)

    def stream(input=None, **kw):
        yield next(script)

    async def astream(input=None, **kw):
        yield next(script)

    llm = MagicMock()
    llm.get_context_size.return_value = 96000
    llm.response_format = None
    llm.tools = []
    llm.tool_choice = None
    llm.invoke.side_effect = invoke
    llm.ainvoke.side_effect = ainvoke
    llm.stream.side_effect = stream
    llm.astream.side_effect = astream
    llm.input_to_message_list.side_effect = ChatBase.input_to_message_list.__get__(llm)
    llm.get_thinking_parts.return_value = None
    return Agent(llm=llm, **kwargs)


def test_the_agent_decorator_takes_the_switch_and_the_agent_gives_its_default():
    agent = _scripted_agent([])

    @agent.tool
    def plain(prefixes: List[str]) -> str:
        """Plain."""

    @agent.tool(strict_schema=True)
    def strict(prefixes: List[str]) -> str:
        """Strict."""

    by_name = {t.name: t for t in agent.tools}
    assert by_name["plain"].parameters["properties"]["prefixes"] == {"type": "string"}
    assert by_name["strict"].parameters["properties"]["prefixes"] == {"type": "array", "items": {"type": "string"}}
    assert {t.name: t.parameters for t in agent.llm.tools} == {t.name: t.parameters for t in agent.tools}

    agent = _scripted_agent([], strict_tool_schemas=True, tools=[Tool(total)])

    @agent.tool
    def by_default(prefixes: List[str]) -> str:
        """Strict, from the agent."""

    @agent.tool(strict_schema=False, requires_approval=True)
    def opted_out(prefixes: List[str]) -> str:
        """Not strict."""

    by_name = {t.name: t for t in agent.tools}
    assert by_name["by_default"].parameters["properties"]["prefixes"]["type"] == "array"
    assert by_name["opted_out"].parameters["properties"]["prefixes"]["type"] == "string"
    assert by_name["opted_out"].requires_approval is True
    # A tool built elsewhere keeps its own setting: the agent does not rebuild it.
    assert by_name["total"].parameters["properties"]["prefixes"]["type"] == "string"


# ---------------------------------------------------------------------------
# What the function receives
# ---------------------------------------------------------------------------


def _turn(content=None, tool_calls=None):
    parts = ([TextContent(content=content)] if content else []) + (tool_calls or [])
    return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=1, output_tokens=1))


def _run(agent, path):
    if path == "run":
        return agent.run("Total?")
    if path == "arun":
        return asyncio.run(agent.arun("Total?"))
    if path == "run_stream":
        items = list(agent.run_stream("Total?"))
    else:

        async def consume():
            return [item async for item in agent.arun_stream("Total?")]

        items = asyncio.run(consume())
    assert isinstance(items[-1], AgentResponse)
    return items[-1]


@pytest.mark.parametrize("path", ["run", "arun", "run_stream", "arun_stream"])
def test_the_function_receives_what_the_model_sent(path):
    """No coercion in either mode: a strict schema asks for a list, and the function gets the list."""
    received = []

    def total(prefixes: List[str], year: Optional[int] = None, mode: Mode = Mode.DEBIT) -> str:
        """Total of the accounts."""
        received.append((prefixes, year, mode))
        return "1250"

    call = ToolCall(id="c1", name="total", arguments='{"prefixes": ["70", "706"], "year": 2025, "mode": "credit"}')
    agent = _scripted_agent([_turn(tool_calls=[call]), _turn("1250")], tools=[Tool(total, strict_schema=True)])

    response = _run(agent, path)

    assert received == [(["70", "706"], 2025, "credit")]  # a list, an int, and the value of the enum as text
    assert response.content == "1250"


# ---------------------------------------------------------------------------
# Durable runs
# ---------------------------------------------------------------------------


def test_the_activity_copy_of_a_tool_carries_its_strict_schema():
    pytest.importorskip("temporalio")
    from gwenflow.durability import TemporalDurability
    from gwenflow.durability.agents import _ActivityTool

    strict, plain = Tool(total, strict_schema=True), Tool(total)

    copy = _ActivityTool.wrap(strict, TemporalDurability())
    assert copy.parameters == strict.parameters  # what the model is sent in the workflow
    assert copy.parameters["properties"]["prefixes"] == {
        "type": "array",
        "items": {"type": "string"},
        "description": "Account number prefixes.",
    }
    assert copy.strict_schema is True

    copy = _ActivityTool.wrap(plain, TemporalDurability())
    assert copy.parameters == plain.parameters and copy.strict_schema is False

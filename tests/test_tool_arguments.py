"""`validate_arguments`: the arguments the model sends are checked against the annotations.

Arguments that fit are converted and passed to the tool; arguments that do not
are never passed: the model reads what is wrong, as the result of the call, and
calls again. Without the option a tool receives what the model sent, as before.
"""

import asyncio
import enum
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

import pytest
from pydantic import BaseModel, Field

from gwenflow import Agent, BaseTool, ModelRetry, RunContext, Tool
from gwenflow.testing import ScriptedModel, tool_call
from gwenflow.types import AgentResponse

PATHS = ["run", "arun", "run_stream", "arun_stream"]
RECEIVED = []


class Side(enum.Enum):
    DEBIT = "debit"
    CREDIT = "credit"


class Period(BaseModel):
    year: int
    month: int = 12


def total(prefixes: List[str], year: Optional[int] = None, mode: Literal["debit", "credit"] = "debit") -> str:
    """Total of the accounts."""
    RECEIVED.append({"prefixes": prefixes, "year": year, "mode": mode})
    return "1 250"


async def atotal(prefixes: List[str], year: int) -> str:
    """Total of the accounts."""
    RECEIVED.append({"prefixes": prefixes, "year": year})
    return "1 250"


@pytest.fixture(autouse=True)
def _reset():
    RECEIVED.clear()


def _run(agent, path, task="go", **kwargs):
    if path == "run":
        return agent.run(task, **kwargs)
    if path == "arun":
        return asyncio.run(agent.arun(task, **kwargs))
    if path == "run_stream":
        items = list(agent.run_stream(task, **kwargs))
    else:

        async def consume():
            return [item async for item in agent.arun_stream(task, **kwargs)]

        items = asyncio.run(consume())
    assert isinstance(items[-1], AgentResponse)
    return items[-1]


def _tool_results(model):
    return [m.content for m in model.requests[-1] if m.role == "tool"]


# -- the tool alone -----------------------------------------------------------


def test_without_the_option_a_tool_receives_what_the_model_sent():
    tool = Tool(total)
    assert tool.validate_arguments is False
    tool.run(prefixes="70, 706", year="2025")
    assert RECEIVED == [{"prefixes": "70, 706", "year": "2025", "mode": "debit"}]


def test_arguments_that_fit_are_converted():
    Tool(total, validate_arguments=True).run(prefixes=["70"], year="2025", mode="credit")
    assert RECEIVED == [{"prefixes": ["70"], "year": 2025, "mode": "credit"}]


def test_arguments_that_do_not_fit_never_reach_the_tool():
    with pytest.raises(ModelRetry) as refused:
        Tool(total, validate_arguments=True).run(prefixes="70", year="soon", mode="both", extra=1)
    message = refused.value.message
    assert RECEIVED == []
    assert message.startswith("Invalid arguments for tool 'total':")
    assert "- prefixes: Input should be a valid list (received '70')" in message
    assert "- year: Input should be a valid integer" in message and "(received 'soon')" in message
    assert "- mode: Input should be 'debit' or 'credit' (received 'both')" in message
    assert "- extra: Extra inputs are not permitted" in message
    assert message.endswith("Correct them and call the tool again.")


def test_a_missing_argument_is_named():
    with pytest.raises(ModelRetry, match="- prefixes: Field required"):
        Tool(total, validate_arguments=True).run(year=2025)
    assert RECEIVED == []


def test_only_the_arguments_sent_are_passed_so_defaults_stay_the_functions():
    seen = {}

    def tool(a: int, b: Optional[int] = None, c: str = Field(default="x", description="A letter.")) -> str:
        """Doc."""
        seen.update(a=a, b=b, c=c)
        return "ok"

    Tool(tool, validate_arguments=True).run(a="3", c="y")
    assert seen == {"a": 3, "b": None, "c": "y"}


def test_enums_models_and_extra_keywords():
    seen = {}

    def tool(side: Side, period: Period, **others) -> str:
        """Doc."""
        seen.update(side=side, period=period, others=others)
        return "ok"

    Tool(tool, validate_arguments=True).run(side="credit", period={"year": "2025"}, note="free")
    assert seen == {"side": Side.CREDIT, "period": Period(year=2025, month=12), "others": {"note": "free"}}


def test_the_run_context_is_not_an_argument():
    seen = {}

    def tool(ctx: RunContext[dict], year: int) -> str:
        """Doc."""
        seen.update(deps=ctx.deps, year=year)
        return "ok"

    model = ScriptedModel([tool_call("tool", year="2025"), "done"])
    Agent(llm=model, tools=[Tool(tool, validate_arguments=True)]).run("go", deps={"client": "ACME"})
    assert seen == {"deps": {"client": "ACME"}, "year": 2025}


def test_a_tool_class_and_an_async_tool():
    class Lookup(BaseTool):
        name: str = "lookup"
        description: str = "Look up."

        def _run(self, year: int, schema: str = "main"):
            RECEIVED.append((year, schema))
            return "ok"

    Lookup(validate_arguments=True).run(year="2025")
    assert RECEIVED == [(2025, "main")]
    with pytest.raises(ModelRetry, match="- year:"):
        Lookup(validate_arguments=True).run(year="x")

    RECEIVED.clear()
    asyncio.run(Tool(atotal, validate_arguments=True).arun(prefixes=["70"], year="2025"))
    assert RECEIVED == [{"prefixes": ["70"], "year": 2025}]
    with pytest.raises(ModelRetry, match="- year:"):
        asyncio.run(Tool(atotal, validate_arguments=True).arun(prefixes=["70"], year="x"))


def test_a_signature_that_cannot_be_validated_is_refused_when_the_tool_is_built():
    def tool(when: "NoSuchType") -> str:  # noqa: F821
        """Doc."""

    Tool(tool)  # fine without the option
    with pytest.raises(TypeError, match="`validate_arguments=True` needs annotations pydantic can validate"):
        Tool(tool, validate_arguments=True)


# -- in a run -------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_the_model_reads_what_is_wrong_and_calls_again(path):
    model = ScriptedModel(
        [tool_call("total", prefixes="70", year="soon"), tool_call("total", prefixes=["70"], year="2025"), "1 250 €"]
    )
    agent = Agent(llm=model, tools=[Tool(total, typed_schema=True, validate_arguments=True, max_retries=1)])

    response = _run(agent, path)

    assert response.content == "1 250 €" and response.finish_reason == "stop"
    assert RECEIVED == [{"prefixes": ["70"], "year": 2025, "mode": "debit"}]  # the tool ran once, on good arguments
    first, second = _tool_results(model)
    assert first.startswith("Invalid arguments for tool 'total':") and "- year:" in first
    assert second == "1 250"


@pytest.mark.parametrize("path", PATHS)
def test_an_async_tool_in_a_run(path):
    model = ScriptedModel([tool_call("atotal", prefixes=["70"], year="x"), "done"])
    agent = Agent(llm=model, tools=[Tool(atotal, validate_arguments=True)])
    response = _run(agent, path)
    assert response.content == "done" and RECEIVED == []
    assert "- year:" in _tool_results(model)[0]


def test_the_agent_sets_the_default_of_its_decorator():
    agent = Agent(llm=ScriptedModel([]), validate_tool_arguments=True)

    @agent.tool
    def checked(year: int) -> str:
        """Doc."""

    @agent.tool(validate_arguments=False)
    def unchecked(year: int) -> str:
        """Doc."""

    given = Tool(total)
    agent.tools = [*agent.tools, given]
    assert [t.validate_arguments for t in agent.tools] == [True, False, False]

    plain = Agent(llm=ScriptedModel([]))

    @plain.tool
    def default(year: int) -> str:
        """Doc."""

    @plain.tool(validate_arguments=True)
    def asked(year: int) -> str:
        """Doc."""

    assert [t.validate_arguments for t in plain.tools] == [False, True]


# ---------------------------------------------------------------------------
# Validating implies a typed schema: the model is asked for what the validation accepts
# ---------------------------------------------------------------------------


def test_the_schema_of_a_validating_tool_is_typed():
    typed, default = Tool(total, typed_schema=True), Tool(total)
    assert typed.parameters != default.parameters
    validating = Tool(total, validate_arguments=True)
    assert validating.typed_schema is True and validating.parameters == typed.parameters
    assert Tool(total, typed_schema=True, validate_arguments=True).parameters == typed.parameters
    # A typed schema without validation stays possible, and the default is unchanged.
    assert typed.validate_arguments is False
    assert default.typed_schema is False and default.validate_arguments is False


def test_a_validating_tool_class_has_a_typed_schema():
    class TotalTool(BaseTool):
        name: str = "total"
        description: str = "Total."

        def _run(self, prefixes: List[str], year: Optional[int] = None) -> str:
            return "1 250"

    assert TotalTool().typed_schema is False
    assert TotalTool().parameters["properties"]["prefixes"] == {"type": "string"}
    validating = TotalTool(validate_arguments=True)
    assert validating.typed_schema is True
    assert validating.parameters["properties"]["prefixes"] == {"type": "array", "items": {"type": "string"}}
    with pytest.raises(ValueError, match="`validate_arguments=True` needs a typed schema"):
        TotalTool(typed_schema=False, validate_arguments=True)


def test_validating_without_a_typed_schema_is_refused_when_the_tool_is_built():
    with pytest.raises(ValueError) as refused:
        Tool(total, typed_schema=False, validate_arguments=True)
    message = str(refused.value)
    assert message.startswith("Tool 'total': `validate_arguments=True` needs a typed schema")
    assert "would be refused for sending one" in message  # it says why
    Tool(total, typed_schema=False)  # written out without validation: the default schema, as before


def test_the_agent_default_gives_typed_schemas_to_the_tools_it_wraps():
    agent = Agent(llm=ScriptedModel([]), validate_tool_arguments=True)

    @agent.tool
    def inherited(prefixes: List[str]) -> str:
        """Doc."""

    @agent.tool(validate_arguments=False)
    def opted_out(prefixes: List[str]) -> str:
        """Doc."""

    by_name = {t.name: t for t in agent.tools}
    assert by_name["inherited"].typed_schema is True and by_name["inherited"].validate_arguments is True
    assert by_name["inherited"].parameters["properties"]["prefixes"] == {"type": "array", "items": {"type": "string"}}
    assert by_name["opted_out"].typed_schema is False
    assert by_name["opted_out"].parameters["properties"]["prefixes"] == {"type": "string"}
    with pytest.raises(ValueError, match="needs a typed schema"):
        agent.tool(typed_schema=False)(total)

    plain = Agent(llm=ScriptedModel([]))

    @plain.tool(validate_arguments=True)
    def asked(prefixes: List[str]) -> str:
        """Doc."""

    assert plain.tools[0].typed_schema is True


class Line(BaseModel):
    account: str
    amount: float = 0.0


def every_mapped_type(
    text: str,
    count: int,
    rate: float,
    flag: bool,
    items: list,
    data: dict,
    prefixes: List[str],
    years: Sequence[int],
    unique: Set[str],
    pair: Tuple[int, ...],
    amounts: Dict[str, float],
    year: Optional[int],
    mode: Literal["debit", "credit"],
    side: Side,
    period: Period,
    lines: List[Line],
) -> str:
    """Every kind of annotation a typed schema maps."""
    return "ok"


def _example(schema: dict, definitions: dict) -> object:
    """A value a model that follows `schema` sends."""
    if "$ref" in schema:
        return _example(definitions[schema["$ref"].rsplit("/", 1)[1]], definitions)
    if "enum" in schema:
        return schema["enum"][-1]
    kind = schema.get("type")
    if kind == "array":
        return [_example(schema["items"], definitions)] * 2 if "items" in schema else ["a", 1]
    if kind == "object":
        if "properties" in schema:
            return {key: _example(value, definitions) for key, value in schema["properties"].items()}
        extra = schema.get("additionalProperties")
        return {"k": _example(extra, definitions)} if isinstance(extra, dict) else {"k": "v"}
    return {"string": "text", "integer": 3, "number": 2.5, "boolean": True}[kind]


MAPPED = list(Tool(every_mapped_type, validate_arguments=True).parameters["properties"])


@pytest.mark.parametrize("name", MAPPED)
def test_what_the_schema_describes_is_never_refused(name):
    """One case per mapped type: a model that sends what it was told to is accepted."""
    tool = Tool(every_mapped_type, validate_arguments=True)
    properties = tool.parameters["properties"]
    definitions = {**tool.parameters.get("$defs", {}), **properties[name].get("$defs", {})}
    assert properties[name] != {"type": "string"} or name == "text"  # typed, not the default "string"
    arguments = {key: _example(schema, definitions) for key, schema in properties.items()}
    assert tool._validated(arguments).keys() == arguments.keys()
    # And the default schema of the same function would have had the model refused.
    if name not in ("text", "count", "rate", "flag", "items", "data"):
        assert Tool(every_mapped_type).parameters["properties"][name] == {"type": "string"}

"""`RunContext` and `deps`: what a tool can read about the run that calls it.

A tool takes the context when its first parameter is annotated `RunContext`.
The parameter is not shown to the model, and a tool that does not ask for the
context behaves as before.
"""

import asyncio
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest
from tenacity import wait_none

from gwenflow import Agent, RunContext, Tool
from gwenflow.llms.base import ChatBase
from gwenflow.tools import BaseTool
from gwenflow.tools.tool import function_to_json_schema
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent, ToolCall
from gwenflow.types.run_context import context_parameter


@dataclass
class Session:
    client: str = "ACME"
    seen: list = field(default_factory=list)


def total_accounts(ctx: RunContext[Session], prefixes: list) -> str:
    """Total of the accounts that start with the prefixes.

    Args:
        ctx: The context of the run (documented for the reader: the model never sees it).
        prefixes: Account number prefixes.
    """
    ctx.deps.seen.append(ctx)
    return f"{ctx.deps.client}: {len(prefixes)} prefixes"


async def total_accounts_async(ctx: RunContext[Session], prefixes: list) -> str:
    """Total of the accounts that start with the prefixes."""
    ctx.deps.seen.append(ctx)
    return f"{ctx.deps.client}: {len(prefixes)} prefixes"


@dataclass(kw_only=True)
class TotalTool(BaseTool):
    name: str = "total_accounts"
    description: str = "Total of the accounts that start with the prefixes"

    def _run(self, ctx: RunContext[Session], prefixes: list) -> str:
        ctx.deps.seen.append(ctx)
        return f"{ctx.deps.client}: {len(prefixes)} prefixes"


@dataclass(kw_only=True)
class AsyncTotalTool(BaseTool):
    name: str = "total_accounts"
    description: str = "Total of the accounts that start with the prefixes"

    def _run(self, ctx: RunContext[Session], prefixes: list) -> str:  # the synchronous entry points
        ctx.deps.seen.append(ctx)
        return f"{ctx.deps.client}: {len(prefixes)} prefixes"

    async def _arun(self, ctx: RunContext[Session], prefixes: list) -> str:
        ctx.deps.seen.append(ctx)
        return f"{ctx.deps.client}: {len(prefixes)} prefixes"


# ---------------------------------------------------------------------------
# Schema and detection
# ---------------------------------------------------------------------------


def test_context_parameter_is_not_in_the_schema():
    tool = Tool(total_accounts)
    assert tool.takes_context
    assert tool.parameters == {
        "type": "object",
        "properties": {"prefixes": {"type": "array", "description": "Account number prefixes."}},
        "required": ["prefixes"],
    }
    assert TotalTool().parameters["properties"].keys() == {"prefixes"}
    assert TotalTool().parameters["required"] == ["prefixes"]


def test_detection_is_by_annotation_not_by_name():
    def with_ctx_argument(ctx, query: str) -> str:
        return f"{ctx}/{query}"

    def with_typed_ctx_argument(ctx: str, query: str) -> str:
        return f"{ctx}/{query}"

    for function in (with_ctx_argument, with_typed_ctx_argument):
        tool = Tool(function)
        assert not tool.takes_context
        assert list(tool.parameters["properties"]) == ["ctx", "query"]
        assert tool.parameters["required"] == ["ctx", "query"]
        assert tool.run(ctx="a", query="b") == "a/b"


def test_annotation_forms():
    import gwenflow

    def bare(ctx: RunContext, x: str): ...

    def generic(ctx: RunContext[Session], x: str): ...

    def other_name(context: RunContext[dict], x: str): ...

    def qualified(ctx: gwenflow.RunContext[Session], x: str): ...

    def as_text(ctx: "RunContext[Session]", x: str): ...

    def local_deps(ctx: "RunContext[NotImportable]", x: str): ...  # noqa: F821

    assert context_parameter(bare) == "ctx"
    assert context_parameter(generic) == "ctx"
    assert context_parameter(other_name) == "context"
    assert context_parameter(qualified) == "ctx"
    assert context_parameter(as_text) == "ctx"
    assert context_parameter(local_deps) == "ctx"  # the annotation cannot be resolved: read as text


def test_another_library_run_context_is_an_ordinary_parameter():
    namespace: dict = {}
    exec(
        "class RunContext: ...\ndef tool(ctx: 'RunContext', x: str): ...\n",
        namespace,
    )
    assert context_parameter(namespace["tool"]) is None


def test_context_must_be_the_first_parameter():
    def misplaced(x: str, ctx: RunContext[Session]): ...

    with pytest.raises(ValueError, match="must be the first parameter"):
        Tool(misplaced)


def test_schema_of_tools_without_a_context_is_unchanged():
    def lookup(code: str, limit: int = 3) -> str:
        """Looks a code up.

        Args:
            code: The code.
            limit: How many.
        """

    assert function_to_json_schema(lookup) == {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "Looks a code up.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "The code."},
                    "limit": {"type": "integer", "description": "How many."},
                },
                "required": ["code"],
            },
        },
    }


# ---------------------------------------------------------------------------
# A tool called without an agent
# ---------------------------------------------------------------------------


def test_tool_called_directly_gets_the_given_context_or_an_empty_one():
    session = Session()
    assert Tool(total_accounts).run(ctx=RunContext(deps=session), prefixes=["70"]) == "ACME: 1 prefixes"
    assert session.seen[0].deps is session

    def name_of(ctx: RunContext, x: str) -> str:
        return f"{ctx.tool_name}/{ctx.deps}/{ctx.retry}"

    assert Tool(name_of).run(x="a") == "name_of/None/0"


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


def _turn(content=None, tool_calls=None):
    parts = [TextContent(content=content)] if content else []
    parts += tool_calls or []
    return ModelResponse(
        parts=parts,
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=RequestUsage(input_tokens=10, output_tokens=5),
    )


def _scripted_llm(turns, seen=None):
    """Plays `turns` in order on every path; records the messages of each request in `seen`."""
    script = iter(turns)
    seen = [] if seen is None else seen

    def invoke(input=None, **kwargs):
        seen.append(input)
        return next(script)

    async def ainvoke(input=None, **kwargs):
        return invoke(input)

    def stream(input=None, **kwargs):
        turn = invoke(input)
        if turn.content:
            yield ModelResponse(parts=[TextContent(content=turn.content)])
        yield ModelResponse(parts=list(turn.tool_calls), usage=turn.usage)

    async def astream(input=None, **kwargs):
        for chunk in stream(input):
            yield chunk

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
    return llm


def _run(agent, path, task="Total des ventes ?", **kwargs):
    if path == "run":
        return agent.run(task, **kwargs)
    if path == "arun":
        return asyncio.run(agent.arun(task, **kwargs))
    if path == "run_stream":
        return [e for e in agent.run_stream(task, **kwargs) if isinstance(e, AgentResponse)][-1]

    async def consume():
        return [e async for e in agent.arun_stream(task, **kwargs) if isinstance(e, AgentResponse)][-1]

    return asyncio.run(consume())


PATHS = ["run", "arun", "run_stream", "arun_stream"]
CALL = ToolCall(id="c1", name="total_accounts", arguments='{"prefixes": ["70", "706"]}')

TOOLS = {
    "function": lambda: Tool(total_accounts),
    "async function": lambda: Tool(total_accounts_async, name="total_accounts"),
    "class": lambda: TotalTool(),
    "async class": lambda: AsyncTotalTool(),
}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", TOOLS)
def test_tool_receives_the_context(path, kind):
    session = Session()
    llm = _scripted_llm([_turn(tool_calls=[CALL]), _turn("Total : 2.")])
    agent = Agent(llm=llm, tools=[TOOLS[kind]()])

    response = _run(agent, path, deps=session)

    assert response.content == "Total : 2."
    tool_message = next(m for m in response.messages if m.role == "tool")
    assert tool_message.content == "ACME: 2 prefixes"

    (ctx,) = session.seen
    assert ctx.deps is session
    assert ctx.tool_name == "total_accounts"
    assert ctx.tool_call_id == "c1"
    assert ctx.retry == 0
    assert ctx.run_id == response.run_id
    assert ctx.usage is response.usage
    # The history when the tool was called: the user's message and the turn that calls the tool.
    assert [m.role for m in ctx.messages] == ["user", "assistant"]
    assert ctx.messages[-1].tool_calls[0]["id"] == "c1"


@pytest.mark.parametrize("path", PATHS)
def test_model_is_not_shown_the_context_parameter(path):
    llm = _scripted_llm([_turn(tool_calls=[CALL]), _turn("ok")])
    agent = Agent(llm=llm, tools=[Tool(total_accounts)])
    _run(agent, path, deps=Session())
    (tool,) = agent.llm.tools
    assert list(tool.parameters["properties"]) == ["prefixes"]
    assert list(tool.function_schema["function"]["parameters"]["properties"]) == ["prefixes"]


@pytest.mark.parametrize("path", PATHS)
def test_an_argument_named_like_the_context_is_replaced_by_it(path):
    session = Session()
    call = ToolCall(id="c1", name="total_accounts", arguments='{"ctx": "forged", "prefixes": ["70"]}')
    llm = _scripted_llm([_turn(tool_calls=[call]), _turn("ok")])
    _run(Agent(llm=llm, tools=[Tool(total_accounts)]), path, deps=session)
    assert session.seen[0].deps is session


@pytest.mark.parametrize("path", PATHS)
def test_tools_without_a_context_are_unchanged(path):
    def lookup(ctx, query: str) -> str:
        """A tool whose own argument is called `ctx`."""
        return f"{ctx}:{query}"

    def plain(query: str) -> str:
        """A tool without a context."""
        return query.upper()

    calls = [
        ToolCall(id="c1", name="lookup", arguments='{"ctx": "ledger", "query": "70"}'),
        ToolCall(id="c2", name="plain", arguments='{"query": "abc"}'),
    ]
    llm = _scripted_llm([_turn(tool_calls=calls), _turn("ok")])
    response = _run(Agent(llm=llm, tools=[Tool(lookup), Tool(plain)]), path, deps=Session())
    assert [m.content for m in response.messages if m.role == "tool"] == ["ledger:70", "ABC"]


@pytest.mark.parametrize("path", PATHS)
def test_deps_default_to_none(path):
    def whoami(ctx: RunContext) -> str:
        """Says who is asking."""
        return f"deps={ctx.deps}"

    call = ToolCall(id="c1", name="whoami", arguments="{}")
    llm = _scripted_llm([_turn(tool_calls=[call]), _turn("ok")])
    response = _run(Agent(llm=llm, tools=[Tool(whoami)]), path)
    assert next(m for m in response.messages if m.role == "tool").content == "deps=None"


def test_agent_tool_decorator():
    session = Session()
    llm = _scripted_llm([_turn(tool_calls=[CALL]), _turn("ok")])
    agent = Agent(llm=llm)

    @agent.tool
    def total_accounts(ctx: RunContext[Session], prefixes: list) -> str:
        """Total of the accounts."""
        return ctx.deps.client

    response = agent.run("Total ?", deps=session)
    assert next(m for m in response.messages if m.role == "tool").content == "ACME"


def test_each_run_has_its_own_deps_and_none_is_kept_after_it():
    first, second = Session(client="A"), Session(client="B")
    turns = [_turn(tool_calls=[CALL]), _turn("ok"), _turn(tool_calls=[CALL]), _turn("ok")]
    agent = Agent(llm=_scripted_llm(turns), tools=[Tool(total_accounts)])

    agent.run("Total ?", deps=first)
    assert agent._run_context is None  # the agent does not keep the deps of a finished run
    agent.run("Et maintenant ?", deps=second)

    assert [c.deps for c in first.seen] == [first]
    assert [c.deps for c in second.seen] == [second]
    assert second.seen[0].run_id != first.seen[0].run_id


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------


@pytest.fixture
def no_wait(monkeypatch):
    """Tool retries without the pause between two attempts."""
    monkeypatch.setattr("gwenflow.tools.tool.wait_exponential", lambda **kwargs: wait_none())


def _flaky(failures):
    def total_accounts(ctx: RunContext[Session], prefixes: list) -> str:
        """Total of the accounts."""
        ctx.deps.seen.append(ctx.retry)
        if ctx.retry < failures:
            raise RuntimeError("ledger unavailable")
        return f"ok after {ctx.retry} retries"

    async def total_accounts_async(ctx: RunContext[Session], prefixes: list) -> str:
        """Total of the accounts."""
        return total_accounts(ctx, prefixes)

    return total_accounts, total_accounts_async


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("is_async", [False, True])
def test_retry_counts_the_attempts_of_a_tool_call(path, is_async, no_wait):
    session = Session()
    function = _flaky(failures=2)[is_async]
    llm = _scripted_llm([_turn(tool_calls=[CALL]), _turn("ok")])
    agent = Agent(llm=llm, tools=[Tool(function, name="total_accounts")])

    response = _run(agent, path, deps=session)

    assert session.seen == [0, 1, 2]
    assert next(m for m in response.messages if m.role == "tool").content == "ok after 2 retries"


def test_retry_starts_again_at_zero_for_the_next_call(no_wait):
    session = Session()
    second = ToolCall(id="c2", name="total_accounts", arguments='{"prefixes": []}')
    llm = _scripted_llm([_turn(tool_calls=[CALL]), _turn(tool_calls=[second]), _turn("ok")])
    agent = Agent(llm=llm, tools=[Tool(_flaky(failures=1)[0])])

    agent.run("Total ?", deps=session)

    assert session.seen == [0, 1, 0, 1]


# ---------------------------------------------------------------------------
# Teammates and sub-agents
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_a_teammate_receives_the_same_deps(path):
    session = Session()
    member = Agent(
        name="ledger",
        llm=_scripted_llm([_turn(tool_calls=[CALL]), _turn("Le total est 2.")]),
        tools=[Tool(total_accounts)],
    )
    ask = ToolCall(id="h1", name="ask_ledger", arguments='{"task": "Total des comptes 70"}')
    lead = Agent(name="lead", llm=_scripted_llm([_turn(tool_calls=[ask]), _turn("C'est 2.")]), team=[member])

    response = _run(lead, path, deps=session)

    assert response.content == "C'est 2."
    assert [c.deps for c in session.seen] == [session]


@pytest.mark.parametrize("path", PATHS)
def test_a_subagent_receives_the_same_deps(path):
    session = Session()
    spawn = ToolCall(
        id="s1",
        name="spawn_agent",
        arguments='{"description": "total", "prompt": "Total des comptes 70", "tools": ["total_accounts"]}',
    )
    # One model for the agent and its sub-agent: the turns are played in the order of the requests.
    llm = _scripted_llm([_turn(tool_calls=[spawn]), _turn(tool_calls=[CALL]), _turn("Le total est 2."), _turn("2.")])
    agent = Agent(name="lead", llm=llm, tools=[Tool(total_accounts)], subagents=True)

    response = _run(agent, path, deps=session)

    assert response.content == "2."
    assert [c.deps for c in session.seen] == [session]


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

HARNESS_TOOLS = '''
from gwenflow import RunContext


def total_accounts(ctx: RunContext[dict], prefixes: list) -> str:
    """Total of the accounts that start with the prefixes."""
    return f"{ctx.deps['client']}: {len(prefixes)} prefixes"
'''


@pytest.mark.parametrize("path", PATHS)
def test_a_harness_tool_can_take_the_context(tmp_path, path):
    from gwenflow import Harness

    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "ledger.py").write_text(HARNESS_TOOLS)
    (tmp_path / "harness.yaml").write_text("name: ledger\nmodel: gpt-5-mini\n")

    harness = Harness.load(tmp_path)
    (tool,) = harness.tools
    assert tool.takes_context
    assert list(tool.parameters["properties"]) == ["prefixes"]

    agent = harness.build_agent()
    agent.llm = _scripted_llm([_turn(tool_calls=[CALL]), _turn("ok")])
    response = _run(agent, path, deps={"client": "ACME"})
    assert next(m for m in response.messages if m.role == "tool").content == "ACME: 2 prefixes"

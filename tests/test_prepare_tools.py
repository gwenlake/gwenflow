"""`prepare_tools`: the tools offered to the model are chosen before every request.

It filters: it returns some of the tools it was given, in the order it wants.
A call to a tool that was not offered on the turn is answered like a call to a
tool that does not exist. An agent without it sends the same request as before.
"""

import asyncio
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from gwenflow import Agent, RunContext, Tool
from gwenflow.llms.base import ChatBase
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent, ToolCall


@dataclass
class Session:
    documents: bool = False


def attach_document(ctx: RunContext[Session], name: str) -> str:
    """Attach a document to the conversation."""
    ctx.deps.documents = True
    return f"{name} attached"


def read_document(name: str) -> str:
    """Read an attached document."""
    return f"content of {name}"


def list_accounts() -> str:
    """List the accounts."""
    return "70, 706"


DOCUMENT_TOOLS = {"read_document"}


def prepare(ctx: RunContext[Session], tools: list) -> list:
    return tools if ctx.deps.documents else [t for t in tools if t.name not in DOCUMENT_TOOLS]


async def aprepare(ctx: RunContext[Session], tools: list) -> list:
    await asyncio.sleep(0)
    return prepare(ctx, tools)


def _turn(content=None, tool_calls=None):
    parts = [TextContent(content=content)] if content else []
    parts += tool_calls or []
    return ModelResponse(
        parts=parts,
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=RequestUsage(input_tokens=10, output_tokens=5),
    )


class _Requests(list):
    """What each model request was sent: the tools on the wire and the tokens reserved for them."""


def _agent(turns, **kwargs):
    """An agent on a scripted model; `agent.requests` records the tools of each request."""
    script = iter(turns)
    requests = _Requests()
    holder = {}

    def invoke(input=None, **kw):
        agent = holder["agent"]
        tools = agent.llm.tools
        requests.append(
            {
                "tools": None if tools is None else [t.name for t in tools],
                "objects": None if tools is None else list(tools),
                "tool_choice": agent.llm.tool_choice,
                "reserved_tokens": agent.history.reserved_tokens,
            }
        )
        return next(script)

    async def ainvoke(input=None, **kw):
        return invoke(input)

    def stream(input=None, **kw):
        turn = invoke(input)
        if turn.content:
            yield ModelResponse(parts=[TextContent(content=turn.content)])
        yield ModelResponse(parts=list(turn.tool_calls), usage=turn.usage)

    async def astream(input=None, **kw):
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

    kwargs.setdefault("tools", [Tool(attach_document), Tool(read_document), Tool(list_accounts)])
    agent = Agent(llm=llm, **kwargs)
    holder["agent"] = agent
    agent.requests = requests
    return agent


def _run(agent, path, task="Lis le bilan.", **kwargs):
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
ATTACH = ToolCall(id="c1", name="attach_document", arguments='{"name": "bilan.pdf"}')
READ = ToolCall(id="c2", name="read_document", arguments='{"name": "bilan.pdf"}')
ALL = ["attach_document", "read_document", "list_accounts"]
WITHOUT_DOCUMENTS = ["attach_document", "list_accounts"]


def _tool_results(response):
    return [m.content for m in response.messages if m.role == "tool"]


# ---------------------------------------------------------------------------
# A tool hidden on a turn and offered on the next
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("function", [prepare, aprepare], ids=["sync", "async"])
def test_a_tool_is_offered_once_the_state_changed(path, function):
    agent = _agent(
        [_turn(tool_calls=[ATTACH]), _turn(tool_calls=[READ]), _turn("Le bilan est lu.")], prepare_tools=function
    )

    response = _run(agent, path, deps=Session())

    assert response.content == "Le bilan est lu."
    assert [r["tools"] for r in agent.requests] == [WITHOUT_DOCUMENTS, ALL, ALL]
    assert _tool_results(response) == ["bilan.pdf attached", "content of bilan.pdf"]


@pytest.mark.parametrize("path", PATHS)
def test_a_call_to_a_hidden_tool_is_answered_as_an_unknown_tool_and_the_run_continues(path):
    ran = []

    def read_document(name: str) -> str:
        """Read an attached document."""
        ran.append(name)
        return "content"

    agent = _agent(
        [_turn(tool_calls=[READ]), _turn("Aucun document n'est joint.")],
        tools=[Tool(attach_document), Tool(read_document)],
        prepare_tools=prepare,
    )

    response = _run(agent, path, deps=Session())

    assert response.finish_reason == "stop"
    assert response.content == "Aucun document n'est joint."
    assert ran == []
    # The same words as for a tool the agent does not have.
    assert _tool_results(response) == ["Tool read_document does not exist"]
    unknown = _agent([_turn(tool_calls=[ToolCall(id="c9", name="nope", arguments="{}")]), _turn("ok")])
    assert _tool_results(_run(unknown, path)) == ["Tool nope does not exist"]


@pytest.mark.parametrize("path", PATHS)
def test_a_hidden_tool_that_requires_approval_is_not_submitted_for_approval(path):
    agent = _agent(
        [_turn(tool_calls=[READ]), _turn("ok")],
        tools=[Tool(attach_document), Tool(read_document, requires_approval=True)],
        prepare_tools=prepare,
    )
    response = _run(agent, path, deps=Session())
    assert response.finish_reason == "stop"
    assert response.pending_approvals == []
    assert _tool_results(response) == ["Tool read_document does not exist"]


@pytest.mark.parametrize("path", PATHS)
def test_an_approved_call_runs_when_the_run_resumes(path):
    """The call was offered by the run that paused: the run that resumes executes it before any new turn."""
    agent = _agent(
        [_turn(tool_calls=[READ]), _turn("Lu.")],
        tools=[Tool(attach_document), Tool(read_document, requires_approval=True)],
        prepare_tools=prepare,
    )
    session = Session(documents=True)
    paused = _run(agent, path, deps=session)
    assert paused.finish_reason == "approval_required"

    session.documents = False  # hidden again by the time the user answers
    resumed = _run(agent, path, task=None, approvals={"c2": True}, deps=session)

    assert _tool_results(resumed) == ["content of bilan.pdf"]
    assert resumed.content == "Lu."


# ---------------------------------------------------------------------------
# What prepare_tools receives and may return
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_prepare_tools_receives_the_run_context_and_every_tool(path):
    seen = []

    def spy(ctx, tools):
        seen.append((ctx, [t.name for t in tools]))
        return tools

    session = Session()
    agent = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")], prepare_tools=spy)
    response = _run(agent, path, deps=session)

    assert [names for _, names in seen] == [ALL, ALL]  # once per model request, always the whole catalog
    first, second = (ctx for ctx, _ in seen)
    assert first.deps is session and first.run_id == response.run_id and first.usage is response.usage
    assert first.tool_name is None and first.tool_call_id is None
    assert [m.role for m in first.messages] == ["user"]
    assert [m.role for m in second.messages] == ["user", "assistant", "tool"]


@pytest.mark.parametrize("path", PATHS)
def test_the_order_returned_is_the_order_sent(path):
    agent = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: list(reversed(tools)))
    _run(agent, path)
    assert agent.requests[0]["tools"] == list(reversed(ALL))


@pytest.mark.parametrize("path", PATHS)
def test_an_empty_list_offers_no_tool(path):
    agent = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: [])
    response = _run(agent, path)
    assert response.content == "ok"
    assert agent.requests[0]["tools"] is None
    assert agent.requests[0]["reserved_tokens"] == 0


@pytest.mark.parametrize("path", PATHS)
def test_a_tool_that_was_not_given_is_refused(path):
    stranger = Tool(list_accounts, name="stranger")
    agent = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: tools + [stranger])
    with pytest.raises(ValueError, match=r"returned tools it was not given: \['stranger'\]"):
        _run(agent, path)
    assert agent.requests == []  # refused before the model request


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("returned", [None, "read_document", Tool(list_accounts)], ids=["None", "str", "a tool"])
def test_anything_but_a_list_is_refused(path, returned):
    agent = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: returned)
    with pytest.raises(TypeError, match="must return the list of the tools to offer"):
        _run(agent, path)


def test_an_async_prepare_tools_in_a_synchronous_run_inside_an_event_loop_says_what_to_call():
    agent = _agent([_turn("ok")], prepare_tools=aprepare)

    async def inside_a_loop():
        return agent.run("go", deps=Session())

    with pytest.raises(RuntimeError, match="async `prepare_tools`"):
        asyncio.run(inside_a_loop())


# ---------------------------------------------------------------------------
# Structured output, token budget, state of the agent after a run
# ---------------------------------------------------------------------------


class Answer(BaseModel):
    text: str


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("offered", [WITHOUT_DOCUMENTS, []], ids=["some tools", "no tool"])
def test_final_result_stays_on_offer_with_a_response_model(path, offered):
    final = ToolCall(id="f1", name="final_result", arguments='{"text": "ok"}')
    agent = _agent(
        [_turn(tool_calls=[final])],
        response_model=Answer,
        prepare_tools=lambda ctx, tools: [t for t in tools if t.name in offered],
    )
    response = _run(agent, path)
    assert agent.requests[0]["tools"] == [*offered, "final_result"]
    assert response.parsed == Answer(text="ok")


@pytest.mark.parametrize("path", PATHS)
def test_the_token_budget_counts_the_tools_offered(path):
    agent = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")], prepare_tools=prepare)
    everything = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")])
    _run(agent, path, deps=Session())
    _run(everything, path, deps=Session())

    hidden, offered = (r["reserved_tokens"] for r in agent.requests)
    assert 0 < hidden < offered
    assert offered == everything.requests[0]["reserved_tokens"]


@pytest.mark.parametrize("path", PATHS)
def test_the_agent_is_left_as_the_run_found_it(path):
    agent = _agent([_turn("ok")], prepare_tools=prepare)
    before = list(agent.llm.tools)
    _run(agent, path, deps=Session())
    assert agent.llm.tools == before  # every tool again: the choice was for the turns of that run
    assert agent._offered_tools is None

    failing = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: None)
    before = list(failing.llm.tools)
    with pytest.raises(TypeError):
        _run(failing, path)
    assert failing.llm.tools == before


# ---------------------------------------------------------------------------
# Without prepare_tools nothing changes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_without_prepare_tools_the_request_is_the_same_as_before(path):
    plain = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")])
    wire = plain.llm.tools  # the list the agent built when it was created
    _run(plain, path, deps=Session())

    for request in plain.requests:
        assert request["objects"] == wire and all(a is b for a, b in zip(request["objects"], wire, strict=True))
        assert request["tools"] == ALL
    assert plain.llm.tools is wire  # never reassigned
    assert plain._offered_tools is None

    # And an agent whose prepare_tools keeps everything sends the same tools, choice and budget.
    passthrough = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")], prepare_tools=lambda ctx, tools: tools)
    _run(passthrough, path, deps=Session())
    strip = [{k: v for k, v in r.items() if k != "objects"} for r in plain.requests]
    assert [{k: v for k, v in r.items() if k != "objects"} for r in passthrough.requests] == strip


# ---------------------------------------------------------------------------
# MCP tools: the run binds one catalog, and prepare_tools filters it
# ---------------------------------------------------------------------------


class _Server:
    """Stands for an MCP server: its tools are discovered when the run starts."""

    name = "documents"

    def __init__(self):
        self.listings = 0

    def get_tools(self):
        self.listings += 1
        return [Tool(read_document)]


@pytest.mark.parametrize("path", PATHS)
def test_mcp_tools_are_filtered_like_the_others(path):
    server = _Server()
    agent = _agent(
        [_turn(tool_calls=[ATTACH]), _turn(tool_calls=[READ]), _turn("Lu.")],
        tools=[Tool(attach_document), Tool(list_accounts)],
        mcp_servers=[server],
        prepare_tools=prepare,
    )
    before = agent.llm.tools

    response = _run(agent, path, deps=Session())

    assert response.content == "Lu."
    with_documents = ["attach_document", "list_accounts", "read_document"]
    assert [r["tools"] for r in agent.requests] == [WITHOUT_DOCUMENTS, with_documents, with_documents]
    assert _tool_results(response) == ["bilan.pdf attached", "content of bilan.pdf"]
    assert agent.llm.tools is before

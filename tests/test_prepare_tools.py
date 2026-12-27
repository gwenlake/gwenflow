"""`prepare_tools`: the tools offered to the model are chosen before every request.

It receives a `ToolDefinition` for each tool of the agent, a copy made for the
request, and returns those to offer, in the order it wants. What it changes on
a definition is sent for that request only: the agent's tools are out of its
reach. A call to a tool that was not offered on the turn is answered like a
call to a tool that does not exist. An agent without it sends the same request
as before.
"""

import asyncio
import copy
import json
from dataclasses import dataclass, replace
from typing import List, Optional
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel

from gwenflow import Agent, RunContext, Tool, ToolDefinition
from gwenflow.llms.base import ChatBase
from gwenflow.llms.openai import ChatOpenAI
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent, ToolCall


@dataclass
class Session:
    documents: bool = False
    user: str = ""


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
                # What a provider client writes in the request for these tools, as text.
                "wire": json.dumps([ChatOpenAI._tool_to_openai(None, t) for t in tools or []], sort_keys=True),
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
    stranger = ToolDefinition(name="stranger", description="List the accounts.")
    agent = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: tools + [stranger])
    with pytest.raises(ValueError, match=r"returned tools it was not given: \['stranger'\]"):
        _run(agent, path)
    assert agent.requests == []  # refused before the model request


@pytest.mark.parametrize("path", PATHS)
def test_changing_the_name_of_a_definition_does_not_rename_a_tool(path):
    def rename(ctx, tools):
        tools[0].name = "attach"
        return tools

    agent = _agent([_turn("ok")], prepare_tools=rename)
    with pytest.raises(ValueError, match=r"returned tools it was not given: \['attach'\]"):
        _run(agent, path)
    assert [t.name for t in agent.tools] == ALL


@pytest.mark.parametrize("path", PATHS)
def test_the_same_name_twice_keeps_the_first(path):
    def twice(ctx, tools):
        again = replace(tools[0], description="A second description.")
        return [tools[2], tools[0], again, tools[2]]

    agent = _agent([_turn("ok")], prepare_tools=twice)
    _run(agent, path)
    assert agent.requests[0]["tools"] == ["list_accounts", "attach_document"]
    assert "A second description." not in agent.requests[0]["wire"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    "returned",
    [None, "read_document", Tool(list_accounts), [Tool(list_accounts)], ["read_document"]],
    ids=["None", "str", "a tool", "tools", "names"],
)
def test_anything_but_a_list_of_definitions_is_refused(path, returned):
    agent = _agent([_turn("ok")], prepare_tools=lambda ctx, tools: returned)
    with pytest.raises(TypeError, match="must return the list of the tools to offer"):
        _run(agent, path)
    assert agent.requests == []


def test_an_async_prepare_tools_in_a_synchronous_run_inside_an_event_loop_says_what_to_call():
    agent = _agent([_turn("ok")], prepare_tools=aprepare)

    async def inside_a_loop():
        return agent.run("go", deps=Session())

    with pytest.raises(RuntimeError, match="async `prepare_tools`"):
        asyncio.run(inside_a_loop())


# ---------------------------------------------------------------------------
# Definitions: copies of what the model is told, for one request
# ---------------------------------------------------------------------------


def _sent(request) -> dict:
    """The tools of a request, by name, as a provider client writes them."""
    return {tool["function"]["name"]: tool["function"] for tool in json.loads(request["wire"])}


@pytest.mark.parametrize("path", PATHS)
def test_prepare_tools_receives_definitions_and_nothing_of_the_tools(path):
    seen = []

    def spy(ctx, tools):
        seen.append(tools)
        return tools

    agent = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")], prepare_tools=spy)
    _run(agent, path, deps=Session())

    first, second = seen
    for definition, tool in zip(first, agent.tools, strict=True):
        assert type(definition) is ToolDefinition
        assert vars(definition) == {"name": tool.name, "description": tool.description, "parameters": tool.parameters}
        # A copy, all the way down, and no way back to the tool or to its function.
        assert definition.parameters is not tool.parameters
        assert definition.parameters["properties"] is not tool.parameters["properties"]
        assert not any(value is tool or callable(value) for value in vars(definition).values())
    assert first[1].description == "Read an attached document."
    assert first[1].parameters["properties"] == {"name": {"type": "string"}}
    # Each request gets its own copies.
    assert all(a is not b and a.parameters is not b.parameters for a, b in zip(first, second, strict=True))


def personalize(ctx: RunContext[Session], tools: List[ToolDefinition]) -> List[ToolDefinition]:
    """Describes `read_document` for the user of the run, on the turns where they have documents."""
    if ctx.deps.documents:
        return tools
    for tool in tools:
        if tool.name == "read_document":
            tool.description = f"Read a document of {ctx.deps.user}."
            tool.parameters["properties"]["name"]["description"] = f"One of the files of {ctx.deps.user}"
            tool.parameters["properties"]["name"]["enum"] = [f"{ctx.deps.user}.pdf"]
    return tools


async def apersonalize(ctx: RunContext[Session], tools: List[ToolDefinition]) -> List[ToolDefinition]:
    await asyncio.sleep(0)
    return personalize(ctx, tools)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("function", [personalize, apersonalize], ids=["sync", "async"])
def test_a_changed_definition_is_sent_on_that_turn_only_and_never_reaches_the_tool(path, function):
    """The leak this closes: a description written for a user must not be read by the next one."""
    turns = [_turn(tool_calls=[ATTACH]), _turn("ok"), _turn("ok")]
    agent = _agent(turns, prepare_tools=function)
    tools = list(agent.tools)
    before = copy.deepcopy([(t.name, t.description, t.parameters, t.function_schema) for t in tools])
    original = {"name": "read_document", "description": "Read an attached document."}
    original["parameters"] = copy.deepcopy(tools[1].parameters)

    _run(agent, path, deps=Session(user="alice"))  # the first turn attaches a document
    _run(agent, path, deps=Session(user="bob", documents=True))

    first, second, other_run = (_sent(r)["read_document"] for r in agent.requests)
    assert first["description"] == "Read a document of alice."
    assert first["parameters"]["properties"]["name"] == {
        "type": "string",
        "description": "One of the files of alice",
        "enum": ["alice.pdf"],
    }
    assert second == original  # the next turn starts again from the tool
    assert other_run == original and "alice" not in agent.requests[2]["wire"]
    # The agent's tools are the same objects, unchanged, and are what every other request carries.
    assert all(a is b for a, b in zip(agent.tools, tools, strict=True))
    assert [(t.name, t.description, t.parameters, t.function_schema) for t in tools] == before
    assert agent.requests[1]["objects"] == tools and agent.requests[2]["objects"] == tools
    # On the first turn the two tools left alone are the agent's own, in place.
    assert agent.requests[0]["objects"][0] is tools[0] and agent.requests[0]["objects"][2] is tools[2]
    assert agent.requests[0]["objects"][1] is not tools[1]


@pytest.mark.parametrize("path", PATHS)
def test_a_definition_can_be_replaced_by_a_new_one_of_the_same_name(path):
    def describe(ctx, tools):
        return [replace(t, description=t.description + " Ask before.") for t in tools]

    agent = _agent([_turn("ok")], prepare_tools=describe)
    _run(agent, path)
    assert [f["description"] for f in _sent(agent.requests[0]).values()] == [
        "Attach a document to the conversation. Ask before.",
        "Read an attached document. Ask before.",
        "List the accounts. Ask before.",
    ]
    assert agent.tools[2].description == "List the accounts."


@pytest.mark.parametrize("path", PATHS)
def test_the_token_budget_counts_what_is_sent(path):
    def describe(ctx, tools):
        tools[0].description = "Attach a document. " * 200
        return tools

    described = _agent([_turn("ok")], prepare_tools=describe)
    plain = _agent([_turn("ok")])
    _run(described, path)
    _run(plain, path)
    assert described.requests[0]["reserved_tokens"] > plain.requests[0]["reserved_tokens"] + 500


def total(prefixes: List[str], year: Optional[int] = None) -> str:
    """Total of the accounts."""
    return f"{len(prefixes)} accounts, {year}"


@pytest.mark.parametrize("path", PATHS)
def test_changed_parameters_guide_the_model_and_enforce_nothing(path):
    """Arguments are validated against the annotations of the function, whatever the definition says."""

    def only_2025(ctx, tools):
        tools[0].parameters["properties"]["year"] = {"type": "integer", "enum": [2025]}
        tools[0].parameters["properties"].pop("prefixes")
        return tools

    outside = ToolCall(id="c1", name="total", arguments='{"prefixes": ["70"], "year": "2024"}')
    wrong = ToolCall(id="c2", name="total", arguments='{"prefixes": "70", "year": 2025}')
    agent = _agent(
        [_turn(tool_calls=[outside]), _turn(tool_calls=[wrong]), _turn("ok")],
        tools=[Tool(total, validate_arguments=True)],
        prepare_tools=only_2025,
    )
    response = _run(agent, path)

    assert _sent(agent.requests[0])["total"]["parameters"]["properties"] == {
        "year": {"type": "integer", "enum": [2025]}
    }
    accepted, refused = _tool_results(response)
    assert accepted == "1 accounts, 2024"  # outside the narrowed schema, within the annotations: run, and converted
    assert refused.startswith("Invalid arguments for tool 'total':\n- prefixes: Input should be a valid list")


# ---------------------------------------------------------------------------
# Structured output, token budget, state of the agent after a run
# ---------------------------------------------------------------------------


class Answer(BaseModel):
    text: str


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("offered", [WITHOUT_DOCUMENTS, []], ids=["some tools", "no tool"])
def test_final_result_stays_on_offer_with_a_response_model(path, offered):
    final = ToolCall(id="f1", name="final_result", arguments='{"text": "ok"}')
    given = []

    def choose(ctx, tools):
        given.append([t.name for t in tools])
        return [t for t in tools if t.name in offered]

    agent = _agent([_turn(tool_calls=[final])], response_model=Answer, prepare_tools=choose)
    response = _run(agent, path)
    assert given == [ALL]  # the structured-output tool is the agent's: the function is not shown it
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

    # And an agent whose prepare_tools keeps everything sends the same tools (the agent's own
    # objects, the same text on the wire), choice and budget.
    passthrough = _agent([_turn(tool_calls=[ATTACH]), _turn("ok")], prepare_tools=lambda ctx, tools: tools)
    _run(passthrough, path, deps=Session())
    strip = [{k: v for k, v in r.items() if k != "objects"} for r in plain.requests]
    assert [{k: v for k, v in r.items() if k != "objects"} for r in passthrough.requests] == strip
    for request in passthrough.requests:
        assert all(a is b for a, b in zip(request["objects"], passthrough.tools, strict=True))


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

"""Durable execution with Temporal: durable agents and flows, `AgentWorkflow`, `DurableFlow`.

Workflow tests need a Temporal server: there is no in-process mode, the server
holds the history that workflows are replayed from. `_env()` picks one:

- `TEMPORAL_TEST_SERVER_PATH`: an existing time-skipping test server binary;
- `TEMPORAL_CLI_PATH`: an existing `temporal` CLI, run as a local dev server;
- otherwise the time-skipping test server, downloaded by the SDK on first use.

When none is available (offline, blocked download), those tests are skipped
with the reason, except in CI (`CI` set), where they fail; tests marked "no server" below always run. LLMs are stubs and
tiktoken is replaced by a byte encoder, so no HTTP call is made to a model
provider.

Workflows, agents and node types are defined at module level and nothing runs
at import: the Temporal sandbox re-imports workflow modules.
"""

import pytest

pytest.importorskip("temporalio")

import asyncio  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import timedelta  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402
from pathlib import Path  # noqa: E402

import httpx  # noqa: E402
import tiktoken  # noqa: E402
from temporalio import workflow  # noqa: E402
from temporalio.client import Client, WorkflowFailureError, WorkflowHistory  # noqa: E402
from temporalio.common import RetryPolicy  # noqa: E402
from temporalio.converter import DataConverter  # noqa: E402
from temporalio.exceptions import ApplicationError  # noqa: E402
from temporalio.testing import WorkflowEnvironment  # noqa: E402
from temporalio.worker import Replayer, Worker  # noqa: E402
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner  # noqa: E402

with workflow.unsafe.imports_passed_through():
    from gwenflow import Agent, ChatOpenAI, Tool, ToolReturn
    from gwenflow.durability import (
        AgentWorkflow,
        ClaimCheckCodec,
        DurableFlow,
        GwenflowDurabilityError,
        InMemoryBlobStore,
        TemporalDurability,
        worker_options,
    )
    from gwenflow.durability.temporal import _non_retryable_status
    from gwenflow.flows import Flow, FlowNodeError
    from gwenflow.flows.handlers import node_type
    from gwenflow.llms.base import ChatBase
    from gwenflow.memory import ChatMemoryBuffer
    from gwenflow.types import TOOL_METADATA_KEY, ModelResponse
    from gwenflow.types.message import TextContent, ToolCall

FIXTURES = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# Offline tokenizer
# ---------------------------------------------------------------------------


class _ByteEncoding:
    """Stand-in for a tiktoken encoding: one token per UTF-8 byte, no vocabulary download."""

    def encode(self, text, **kw):
        return list(str(text).encode())

    def decode(self, ids, **kw):
        return bytes(ids).decode(errors="ignore")


def _count_bytes(text) -> int:
    return len(str(text).encode())


@pytest.fixture(autouse=True)
def offline_tiktoken(monkeypatch):
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: _ByteEncoding())
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda name: _ByteEncoding())


def _history() -> ChatMemoryBuffer:
    # The durable agents are built at import, before any fixture runs, and
    # `TemporalDurability.bind()` warms the tokenizer up: count bytes instead.
    return ChatMemoryBuffer(max_fraction=0.85, tokenizer_fn=_count_bytes)


# ---------------------------------------------------------------------------
# Stub LLMs and tools
# ---------------------------------------------------------------------------

CALLS = {"llm": 0, "tool": 0}


@dataclass(kw_only=True)
class TurnChat(ChatBase):
    """Calls the tool once per user turn, then answers with what it has seen."""

    response_format: object = None

    async def ainvoke(self, input=None, **kw):
        CALLS["llm"] += 1
        last_user = max(i for i, m in enumerate(input) if m.get("role") == "user")
        tool_after = [m for m in input[last_user:] if m.get("role") == "tool"]
        if not tool_after:
            return ModelResponse(parts=[ToolCall(id=f"call_{CALLS['llm']}", name="get_rate", arguments="{}")])
        users = [m["content"] for m in input if m.get("role") == "user"]
        return ModelResponse(
            parts=[TextContent(content=f"turn {len(users)}: {users[-1]} -> {tool_after[-1]['content']}")]
        )

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


@dataclass(kw_only=True)
class RateChat(ChatBase):
    """Asks for the EUR rate, then reports the tool result."""

    response_format: object = None

    async def ainvoke(self, input=None, **kw):
        CALLS["llm"] += 1
        tool_messages = [m for m in input if m.get("role") == "tool"]
        if not tool_messages:
            return ModelResponse(
                parts=[ToolCall(id="call_1", name="get_currency_rate", arguments='{"currency": "EUR"}')]
            )
        return ModelResponse(parts=[TextContent(content="1 EUR = " + tool_messages[-1]["content"] + " USD")])

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


def get_rate() -> str:
    """Current EUR/USD rate."""
    CALLS["tool"] += 1
    return "1.08"


def get_currency_rate(currency: str) -> str:
    """Exchange rate for a currency."""
    CALLS["tool"] += 1
    return "1.08"


async def get_cited_rate(currency: str) -> ToolReturn:
    """Exchange rate for a currency, with its source. Async: the activity must await it."""
    CALLS["tool"] += 1
    return ToolReturn(return_value="1.08", metadata={"source": "ECB", "currency": currency})


def get_broken_rate(currency: str) -> str:
    """Exchange rate for a currency (its provider is down)."""
    CALLS["tool"] += 1
    raise ValueError(f"no rate for {currency}")


class ProviderError(Exception):
    """Stand-in for a provider SDK error (openai, anthropic and mistral expose `status_code`)."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@dataclass(kw_only=True)
class PlanChat(ChatBase):
    """A reasoning model: answers with a plan."""

    response_format: object = None

    async def ainvoke(self, input=None, **kw):
        CALLS["reasoning"] = CALLS.get("reasoning", 0) + 1
        return ModelResponse(parts=[TextContent(content="look the rate up, then answer")])

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


@dataclass(kw_only=True)
class RejectingChat(ChatBase):
    """Every request fails with the given HTTP status."""

    response_format: object = None
    status_code: int = 400
    wrapped: bool = False
    """As the provider adapters do: the SDK error is the cause of a `RuntimeError`."""

    async def ainvoke(self, input=None, **kw):
        CALLS["llm"] += 1
        if self.wrapped:
            try:
                raise ProviderError(self.status_code)
            except ProviderError as e:
                raise RuntimeError(f"Error in calling provider API: {e}") from e
        raise ProviderError(self.status_code)

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


@dataclass(kw_only=True)
class AdapterChat(ChatBase):
    """Fails as a provider adapter does: `error`, raised by the SDK, is the cause of a `RuntimeError`."""

    response_format: object = None
    error: object = None

    async def ainvoke(self, input=None, **kw):
        CALLS["llm"] += 1
        try:
            raise self.error
        except Exception as e:
            raise RuntimeError(f"Error in calling provider API: {e}") from e

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


@dataclass(kw_only=True)
class SlowChat(ChatBase):
    """Answers after `seconds`, longer than the heartbeat timeout of its agent."""

    response_format: object = None
    seconds: float = 3.0

    async def ainvoke(self, input=None, **kw):
        CALLS["llm"] += 1
        await asyncio.sleep(self.seconds)
        return ModelResponse(parts=[TextContent(content="took my time")])

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


class _Unauthorized(BaseHTTPRequestHandler):
    """A provider endpoint that refuses every request with a 401."""

    def do_POST(self):  # noqa: N802 (name set by `BaseHTTPRequestHandler`)
        CALLS["http"] = CALLS.get("http", 0) + 1
        body = json.dumps({"error": {"message": "bad key", "type": "invalid_request_error", "code": "invalid_api_key"}})
        self.send_response(401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


# ---------------------------------------------------------------------------
# Flow node types
# ---------------------------------------------------------------------------

ATTEMPTS: dict[str, int] = {}
SPANS: dict[str, tuple[float, float]] = {}
_lock = threading.Lock()


@node_type("temporal_test.Value")
def _value(parameters, input_data):
    return parameters["value"]


@node_type("temporal_test.Sleep")
def _sleep(parameters, input_data):
    start = time.monotonic()
    time.sleep(parameters["seconds"])
    SPANS[parameters["value"]] = (start, time.monotonic())
    return parameters["value"]


@node_type("temporal_test.Flaky")
def _flaky(parameters, input_data):
    with _lock:
        ATTEMPTS[parameters["key"]] = ATTEMPTS.get(parameters["key"], 0) + 1
        attempt = ATTEMPTS[parameters["key"]]
    if attempt <= parameters["failures"]:
        raise RuntimeError("transient error")
    return f"ok after {attempt} attempts"


@node_type("temporal_test.Big")
def _big(parameters, input_data):
    return {"token_seen": parameters.get("token") == "s3cret", "rows": ["x" * 100] * 5000}  # ~500 KB


@node_type("temporal_test.Join")
def _join(parameters, input_data):
    return {name: (len(v["rows"]) if isinstance(v, dict) else v) for name, v in sorted(input_data.items())}


# ---------------------------------------------------------------------------
# Module-level agents, flow and workflows (nothing Temporal-specific but the durability)
# ---------------------------------------------------------------------------

analyst = Agent(
    name="analyst",
    llm=TurnChat(model="stub", context_window=128000),
    tools=[Tool(get_rate)],
    history=_history(),
    durability=TemporalDurability(),
)
brief_flow = Flow.from_file(FIXTURES / "brief.yaml", durability=TemporalDurability())

finance = Agent(
    name="finance",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_currency_rate)],
    history=_history(),
    durability=TemporalDurability(),
)
finance_approval = Agent(
    name="finance-approval",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_currency_rate, requires_approval=True)],
    history=_history(),
    durability=TemporalDurability(),
)

cited = Agent(
    name="cited",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_cited_rate, name="get_currency_rate")],
    history=_history(),
    durability=TemporalDurability(),
)

broken = Agent(
    name="broken",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_broken_rate, name="get_currency_rate", max_retries=2)],
    history=_history(),
    durability=TemporalDurability(),
)
thinker = Agent(
    name="thinker",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    reasoning_model=PlanChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_currency_rate)],
    history=_history(),
    durability=TemporalDurability(),
)
# Options a workflow cannot run yet: the agents are still built, and still usable outside one.
lead = Agent(
    name="lead",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    team=[Agent(name="helper", llm=RateChat(model="gpt-5-mini", context_window=128000), history=_history())],
    history=_history(),
    durability=TemporalDurability(),
)
auto_window = Agent(
    name="auto-window",
    llm=RateChat(model="gpt-5-mini", context_window="auto", fallback_context_window=128000),
    history=_history(),
    durability=TemporalDurability(),
)
rejected = Agent(
    name="rejected",
    llm=RejectingChat(model="gpt-5-mini", context_window=128000, status_code=400),
    history=_history(),
    durability=TemporalDurability(),
)
throttled = Agent(
    name="throttled",
    llm=RejectingChat(model="gpt-5-mini", context_window=128000, status_code=429),
    history=_history(),
    durability=TemporalDurability(),
)
wrapped_rejected = Agent(
    name="wrapped-rejected",
    llm=RejectingChat(model="gpt-5-mini", context_window=128000, status_code=401, wrapped=True),
    history=_history(),
    durability=TemporalDurability(),
)
wrapped_throttled = Agent(
    name="wrapped-throttled",
    llm=RejectingChat(model="gpt-5-mini", context_window=128000, status_code=429, wrapped=True),
    history=_history(),
    durability=TemporalDurability(),
)
# A request three times longer than the heartbeat timeout: the activity must report it is alive.
patient = Agent(
    name="patient",
    llm=SlowChat(model="gpt-5-mini", context_window=128000, seconds=3.0),
    history=_history(),
    durability=TemporalDurability(
        model_activity_config={
            "start_to_close_timeout": timedelta(seconds=30),
            "heartbeat_timeout": timedelta(seconds=1),
            "retry_policy": RetryPolicy(maximum_attempts=1),
        }
    ),
)


@workflow.defn
class MorningBrief:  # no Gwenflow base class
    @workflow.run
    async def run(self, prompt: str) -> list:
        inputs = await brief_flow.arun()
        first = await analyst.arun(f"{prompt} ({inputs['news']})")
        second = await analyst.arun("And tomorrow?")  # same per-run copy: history kept
        return [inputs, first.content, second.content]


@workflow.defn
class FinanceWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [finance]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(finance, prompt)).content


@workflow.defn
class ApprovalWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [finance_approval]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(finance_approval, prompt)).content


@workflow.defn
class CitedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [cited]

    @workflow.run
    async def run(self, prompt: str) -> list:
        response = await self.run_agent(cited, prompt)
        tool_message = next(m for m in response.messages if m.role == "tool")
        return [response.content, tool_message.content, tool_message.extra.get(TOOL_METADATA_KEY)]


@workflow.defn
class BrokenToolWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [broken]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(broken, prompt)).content


@workflow.defn
class ThinkerWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [thinker]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(thinker, prompt)).content


@workflow.defn
class LeadWorkflow:  # the agent is not declared: `worker_options()` cannot check it
    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await lead.arun(prompt)).content


@workflow.defn
class RejectedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [rejected]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(rejected, prompt)).content


@workflow.defn
class PatientWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [patient]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(patient, prompt)).content


failing_flow = Flow.from_dict(
    {
        "name": "failing",
        "nodes": [
            {
                "name": "down",
                "type": "temporal_test.Flaky",
                "parameters": {"key": "down", "failures": 99},
                "settings": {"retries": 0},
            }
        ],
    },
    durability=TemporalDurability(),
)


@workflow.defn
class FailingFlowWorkflow:
    @workflow.run
    async def run(self) -> dict:
        return await failing_flow.arun()


@workflow.defn
class CatchingFlowWorkflow:
    @workflow.run
    async def run(self) -> str:
        try:
            await failing_flow.arun()
        except FlowNodeError as e:
            return f"caught {e.node}"
        return "not raised"


FLOW = {
    "name": "demo",
    "nodes": [
        {"name": "a", "type": "temporal_test.Sleep", "parameters": {"seconds": 1.0, "value": "A"}},
        {"name": "b", "type": "temporal_test.Sleep", "parameters": {"seconds": 1.0, "value": "B"}},
        {
            "name": "flaky",
            "type": "temporal_test.Flaky",
            "parameters": {"key": "k", "failures": 2},
            "settings": {"retries": 3},
        },
        {"name": "big", "type": "temporal_test.Big", "credentials": {"token": "DEMO_TOKEN"}},
        {"name": "join", "type": "temporal_test.Join"},
    ],
    "connections": {n: [[{"node": "join"}]] for n in ("a", "b", "flaky", "big")},
}

BROKEN = {
    "name": "broken",
    "nodes": [
        {
            "name": "never",
            "type": "temporal_test.Flaky",
            "parameters": {"key": "n", "failures": 99},
            "settings": {"retries": 1},
        }
    ],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _env() -> WorkflowEnvironment:
    """A Temporal server for the workflow tests (see the module docstring)."""
    test_server = os.environ.get("TEMPORAL_TEST_SERVER_PATH")
    if test_server:
        return await WorkflowEnvironment.start_time_skipping(test_server_existing_path=test_server)
    cli = os.environ.get("TEMPORAL_CLI_PATH")
    if cli:
        return await WorkflowEnvironment.start_local(dev_server_existing_path=cli)
    try:
        return await WorkflowEnvironment.start_time_skipping()
    except RuntimeError as e:
        if os.environ.get("CI"):
            raise  # never skip silently in CI: these tests must run there
        pytest.skip(f"No Temporal server (set TEMPORAL_TEST_SERVER_PATH or TEMPORAL_CLI_PATH): {e}")


def _options(*workflow_classes, **kwargs):
    """`worker_options()`, with this module passed through the sandbox.

    Users' workflow modules are re-imported in the sandbox; here the test
    module is shared instead, so the counters checked below (and the node
    types registered at import) are the ones the activities update.
    """
    opts = worker_options(*workflow_classes, **kwargs)
    restrictions = opts["workflow_runner"].restrictions.with_passthrough_modules(__name__)
    opts["workflow_runner"] = SandboxedWorkflowRunner(restrictions=restrictions)
    return opts


async def _payload_bytes(history, converter) -> bytes:
    """Every payload recorded in `history`, decoded (claim checks resolved), concatenated."""
    fields = [
        ("workflow_execution_started_event_attributes", "input"),
        ("workflow_execution_completed_event_attributes", "result"),
        ("activity_task_scheduled_event_attributes", "input"),
        ("activity_task_completed_event_attributes", "result"),
    ]
    payloads = []
    for event in history.events:
        for attributes, name in fields:
            if event.HasField(attributes):
                payloads.extend(getattr(getattr(event, attributes), name).payloads)
    decoded = await converter.payload_codec.decode(payloads)
    return b"".join(p.data for p in decoded)


def _activity_types(history) -> list[str]:
    return [
        e.activity_task_scheduled_event_attributes.activity_type.name
        for e in history.events
        if e.HasField("activity_task_scheduled_event_attributes")
    ]


@pytest.fixture(autouse=True)
def reset_state():
    CALLS.clear()
    CALLS.update(llm=0, tool=0)
    ATTEMPTS.clear()
    SPANS.clear()
    yield
    for agent in (analyst, finance, finance_approval, cited, broken, thinker, rejected, throttled, patient):
        agent.history.reset()


# ---------------------------------------------------------------------------
# A durable agent and flow in an ordinary workflow
# ---------------------------------------------------------------------------


def test_durable_objects_run_normally_outside_a_workflow():
    async def go():
        return await brief_flow.arun(), await analyst.arun("Local check")

    flow_results, response = asyncio.run(go())

    assert flow_results == {"news": "rates are stable", "markets": "EUR/USD 1.08"}
    assert response.content == "turn 1: Local check -> 1.08"
    assert CALLS == {"llm": 2, "tool": 1}


def test_durable_agent_and_flow_in_a_workflow():
    async def go():
        async with await _env() as env:
            opts = _options(MorningBrief, agents=[analyst])
            async with Worker(env.client, task_queue="briefs", **opts):
                out = await env.client.execute_workflow(MorningBrief.run, "Brief me", id="brief-1", task_queue="briefs")
                history = await env.client.get_workflow_handle("brief-1").fetch_history()
                llm_calls = CALLS["llm"]
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                replay_llm_calls = CALLS["llm"] - llm_calls
                out2 = await env.client.execute_workflow(
                    MorningBrief.run, "Other run", id="brief-2", task_queue="briefs"
                )
                return out, history, replay_llm_calls, out2

    out, history, replay_llm_calls, out2 = asyncio.run(go())

    inputs, first, second = out
    assert inputs == {"news": "rates are stable", "markets": "EUR/USD 1.08"}
    assert first == "turn 1: Brief me (rates are stable) -> 1.08"
    # The second turn sees the first one: the per-run copy keeps its history.
    assert second == "turn 2: And tomorrow? -> 1.08"

    model, tool = "gwenflow__analyst__model_request", "gwenflow__analyst__call_tool"
    assert _activity_types(history) == [
        "gwenflow__flow_node",
        "gwenflow__flow_node",
        model,
        tool,
        model,
        model,
        tool,
        model,
    ]
    assert replay_llm_calls == 0  # replay reads results from history, no model call

    # Another run starts from an empty history.
    assert out2[1] == "turn 1: Other run (rates are stable) -> 1.08"
    assert out2[2] == "turn 2: And tomorrow? -> 1.08"
    # The module-level agent itself is untouched by the workflow runs.
    assert analyst.history.messages == []


# ---------------------------------------------------------------------------
# AgentWorkflow
# ---------------------------------------------------------------------------


def test_agent_workflow_runs_and_replays():
    async def go():
        async with await _env() as env:
            opts = _options(FinanceWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    FinanceWorkflow.run,
                    "Taux EUR ?",
                    id="wf-1",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle("wf-1").fetch_history()
                calls = dict(CALLS)
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, history, calls

    out, history, calls = asyncio.run(go())

    assert out == "1 EUR = 1.08 USD"
    assert calls == {"llm": 2, "tool": 1}
    assert _activity_types(history) == [
        "gwenflow__finance__model_request",
        "gwenflow__finance__call_tool",
        "gwenflow__finance__model_request",
    ]
    assert CALLS == calls  # deterministic replay: no new model or tool call


def test_tool_return_metadata_crosses_the_activity():
    async def go():
        async with await _env() as env:
            opts = _options(CitedWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    CitedWorkflow.run,
                    "Taux EUR ?",
                    id="wf-cited",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle("wf-cited").fetch_history()
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out

    content, tool_content, metadata = asyncio.run(go())

    # The model reads the value only; the metadata reaches the application.
    assert content == "1 EUR = 1.08 USD"
    assert tool_content == "1.08"
    assert metadata == {"source": "ECB", "currency": "EUR"}
    assert CALLS["tool"] == 1


def test_agent_workflow_tool_approval_by_query_and_signal():
    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="q2", **_options(ApprovalWorkflow)):
                handle = await env.client.start_workflow(ApprovalWorkflow.run, "Taux EUR ?", id="wf-2", task_queue="q2")
                pending = []
                for _ in range(100):
                    pending = await handle.query(ApprovalWorkflow.get_pending_approvals)
                    if pending:
                        break
                    await asyncio.sleep(0.1)
                tool_calls_before_approval = CALLS["tool"]
                await handle.signal(ApprovalWorkflow.approve, args=[pending[0]["tool_call_id"], True])
                return pending, tool_calls_before_approval, await handle.result()

    pending, tool_calls_before_approval, result = asyncio.run(go())

    assert len(pending) == 1
    assert pending[0]["tool_name"] == "get_currency_rate"
    assert tool_calls_before_approval == 0
    assert result == "1 EUR = 1.08 USD"
    assert CALLS["tool"] == 1


# ---------------------------------------------------------------------------
# DurableFlow
# ---------------------------------------------------------------------------


def test_durable_flow(monkeypatch):
    monkeypatch.setenv("DEMO_TOKEN", "s3cret")
    store = InMemoryBlobStore()
    converter = dataclasses.replace(DataConverter.default, payload_codec=ClaimCheckCodec(store))

    async def go():
        async with await _env() as env:
            client = await Client.connect(env.client.service_client.config.target_host, data_converter=converter)
            opts = _options(DurableFlow)
            async with Worker(client, task_queue="flows", **opts):
                handle = await client.start_workflow(DurableFlow.run, FLOW, id="flow-1", task_queue="flows")
                progress = await handle.query(DurableFlow.progress)
                result = await handle.result()
                history = await handle.fetch_history()
                await Replayer(
                    workflows=opts["workflows"], workflow_runner=opts["workflow_runner"], data_converter=converter
                ).replay_workflow(history)
                recorded = await _payload_bytes(history, converter)

                with pytest.raises(WorkflowFailureError) as failure:
                    await client.execute_workflow(DurableFlow.run, BROKEN, id="flow-2", task_queue="flows")
                return progress, result, history, recorded, failure.value

    progress, result, history, recorded, failure = asyncio.run(go())

    assert set(progress) == {"a", "b", "flaky", "big", "join"}
    assert result["join"] == {"a": "A", "b": "B", "big": 5000, "flaky": "ok after 3 attempts"}
    assert result["big"]["token_seen"] is True

    # Independent branches run in parallel.
    (a_start, a_end), (b_start, b_end) = SPANS["A"], SPANS["B"]
    assert a_start < b_end and b_start < a_end

    # Per-node retries: two failures, then success on the third attempt.
    assert ATTEMPTS["k"] == 3

    # Credentials are resolved on the worker, never recorded in history.
    assert b"DEMO_TOKEN" in recorded  # the variable name is recorded...
    assert b"s3cret" not in recorded  # ...never its value

    # Claim check: the ~500 KB payloads are offloaded, history events stay small.
    assert store.blobs
    assert max(e.ByteSize() for e in history.events) < 128 * 1024

    # A node that exhausts its attempts fails the run cleanly.
    assert ATTEMPTS["n"] == 2  # 1 + retries
    assert "Node 'never' failed" in failure.cause.message
    assert failure.cause.type == "FlowNodeError"


# ---------------------------------------------------------------------------
# A failing flow in a custom workflow
# ---------------------------------------------------------------------------


def test_failing_flow_fails_a_custom_workflow_run():
    """A node out of retries fails the run (no endless workflow task retries); workflow code can catch it."""

    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="custom", **_options(FailingFlowWorkflow, CatchingFlowWorkflow)):
                with pytest.raises(WorkflowFailureError) as failure:
                    await asyncio.wait_for(
                        env.client.execute_workflow(FailingFlowWorkflow.run, id="custom-1", task_queue="custom"),
                        timeout=30,
                    )
                caught = await asyncio.wait_for(
                    env.client.execute_workflow(CatchingFlowWorkflow.run, id="custom-2", task_queue="custom"),
                    timeout=30,
                )
                return failure.value, caught

    failure, caught = asyncio.run(go())

    assert failure.cause.type == "FlowNodeError"
    assert "Node 'down' failed" in failure.cause.message
    assert caught == "caught down"


# ---------------------------------------------------------------------------
# Bounded retries and unsupported options (no server)
# ---------------------------------------------------------------------------


def test_unsupported_options_are_refused_by_the_worker_not_at_construction():
    # `lead` and `auto_window` were built at import: a durability changes nothing outside a workflow.
    with pytest.raises(GwenflowDurabilityError, match="team"):
        worker_options(LeadWorkflow, agents=[lead])
    with pytest.raises(GwenflowDurabilityError, match="context_window='auto'"):
        worker_options(LeadWorkflow, agents=[auto_window])
    worker_options(FinanceWorkflow)  # a supported agent passes


def test_every_activity_has_bounded_retries():
    durability = finance.durability
    assert durability._config()["retry_policy"].maximum_attempts == 3
    assert durability._config_for_model()["retry_policy"].maximum_attempts == 10
    # A tool keeps its own attempt count; a tool that requires approval runs once.
    assert durability._config_for_tool("get_currency_rate")["retry_policy"].maximum_attempts == 3
    assert durability._config_for_tool("get_currency_rate", 2)["retry_policy"].maximum_attempts == 2
    assert finance_approval.durability._config_for_tool("get_currency_rate", 1)["retry_policy"].maximum_attempts == 1
    # An explicit policy still wins.
    custom = TemporalDurability(tool_activity_config={"search": {"retry_policy": RetryPolicy(maximum_attempts=7)}})
    assert custom._config_for_tool("search", 2)["retry_policy"].maximum_attempts == 7


def _model_request(agent):
    return next(a for a in agent.durability.activities if a.__name__ == "model_request")


def test_a_rejected_model_request_is_not_retried():
    request = {"messages": [{"role": "user", "content": "hi"}], "tool_names": [], "tool_choice": None}
    request["structured_output"] = False

    with pytest.raises(ApplicationError) as rejected_error:
        asyncio.run(_model_request(rejected)(request))
    assert rejected_error.value.non_retryable
    assert "400" in str(rejected_error.value)

    # 429 is transient: the provider error goes through, Temporal retries it.
    with pytest.raises(ProviderError):
        asyncio.run(_model_request(throttled)(request))

    # The provider adapters wrap the SDK error in a `RuntimeError`: its cause carries the status.
    with pytest.raises(ApplicationError) as wrapped_error:
        asyncio.run(_model_request(wrapped_rejected)(request))
    assert wrapped_error.value.non_retryable
    assert wrapped_error.value.type == "ProviderError"
    assert "401" in str(wrapped_error.value)
    with pytest.raises(RuntimeError) as transient_error:
        asyncio.run(_model_request(wrapped_throttled)(request))
    assert not isinstance(transient_error.value, ApplicationError)


def test_a_request_rejected_by_a_real_provider_client_is_not_retried():
    """Through `ChatOpenAI` and the openai SDK, against a local endpoint answering 401."""
    server = HTTPServer(("127.0.0.1", 0), _Unauthorized)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        agent = Agent(
            name="unauthorized",
            llm=ChatOpenAI(
                model="gpt-4o-mini",
                api_key="sk-test",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                context_window=128000,
            ),
            history=_history(),
            durability=TemporalDurability(),
        )
        request = {"messages": [{"role": "user", "content": "hi"}], "tool_names": [], "tool_choice": None}
        request["structured_output"] = False
        with pytest.raises(ApplicationError) as error:
            asyncio.run(_model_request(agent)(request))
    finally:
        server.shutdown()
        server.server_close()

    assert error.value.non_retryable
    assert error.value.type == "AuthenticationError"
    assert "401" in str(error.value)
    assert CALLS["http"] == 1


# One test per provider SDK, with the SDK's own exception classes: the attribute that
# carries the HTTP status differs (`status_code`, or `code` for google-genai), and the
# adapters hand the activity a `RuntimeError` whose cause is the SDK error.


def _http_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://provider.test/v1/chat"), json={})


def _through_the_activity(error: Exception) -> BaseException:
    """What the `model_request` activity raises when the adapter fails with `error`."""
    agent = Agent(
        name="sdk-error",
        llm=AdapterChat(model="gpt-5-mini", context_window=128000, error=error),
        history=_history(),
        durability=TemporalDurability(),
    )
    request = {"messages": [{"role": "user", "content": "hi"}], "tool_names": [], "tool_choice": None}
    request["structured_output"] = False
    with pytest.raises(Exception) as raised:  # noqa: PT011 - the type is what each test checks
        asyncio.run(_model_request(agent)(request))
    return raised.value


def _check_sdk_errors(rejected: dict, transient: list) -> None:
    for status, error in rejected.items():
        assert _non_retryable_status(error) == status
        failure = _through_the_activity(error)
        assert isinstance(failure, ApplicationError), error
        assert failure.non_retryable
        assert failure.type == type(error).__name__
        assert str(status) in str(failure)
    for error in transient:
        assert _non_retryable_status(error) is None
        failure = _through_the_activity(error)
        assert type(failure) is RuntimeError, error  # left to Temporal's retry policy
        assert failure.__cause__ is error


def test_openai_sdk_errors():
    import openai

    def error(cls, status):
        return cls(f"HTTP {status}", response=_http_response(status), body={"code": "some_string_code"})

    _check_sdk_errors(
        rejected={
            400: error(openai.BadRequestError, 400),
            401: error(openai.AuthenticationError, 401),
            403: error(openai.PermissionDeniedError, 403),
            404: error(openai.NotFoundError, 404),
            422: error(openai.UnprocessableEntityError, 422),
        },
        transient=[
            error(openai.ConflictError, 409),
            error(openai.RateLimitError, 429),
            error(openai.InternalServerError, 500),
            openai.APIConnectionError(request=httpx.Request("POST", "https://provider.test")),
            openai.APITimeoutError(request=httpx.Request("POST", "https://provider.test")),
        ],
    )


def test_anthropic_sdk_errors():
    import anthropic

    def error(cls, status):
        return cls(f"HTTP {status}", response=_http_response(status), body=None)

    _check_sdk_errors(
        rejected={
            400: error(anthropic.BadRequestError, 400),
            401: error(anthropic.AuthenticationError, 401),
            403: error(anthropic.PermissionDeniedError, 403),
            404: error(anthropic.NotFoundError, 404),
            413: error(anthropic.APIStatusError, 413),
        },
        transient=[
            error(anthropic.RateLimitError, 429),
            error(anthropic.InternalServerError, 500),
            error(anthropic.APIStatusError, 529),  # overloaded
            anthropic.APIConnectionError(request=httpx.Request("POST", "https://provider.test")),
        ],
    )


def test_mistral_sdk_errors():
    from mistralai.client.errors import HTTPValidationError, MistralError, SDKError

    def error(status):
        return SDKError("API error occurred", _http_response(status))

    # Every HTTP error of the SDK gets its `status_code` from `MistralError`.
    assert issubclass(SDKError, MistralError) and issubclass(HTTPValidationError, MistralError)
    _check_sdk_errors(
        rejected={400: error(400), 401: error(401), 404: error(404), 422: error(422)},
        transient=[error(408), error(429), error(500), error(503)],
    )


def test_google_genai_sdk_errors():
    from google.genai import errors

    def body(status):
        return {"error": {"code": status, "message": f"HTTP {status}", "status": "SOME_STATUS"}}

    _check_sdk_errors(
        rejected={
            400: errors.ClientError(400, body(400)),
            403: errors.ClientError(403, body(403)),
            404: errors.ClientError(404, body(404)),
        },
        transient=[
            errors.ClientError(429, body(429)),
            errors.ServerError(500, body(500)),
            errors.ServerError(503, body(503)),
        ],
    )


# ---------------------------------------------------------------------------
# Workflows in flight (no server)
# ---------------------------------------------------------------------------

# Histories recorded with the code of commit fb5436b, before the bounded retries, the
# `reasoning_request` activity and the heartbeats (`tests/fixtures/temporal_histories`).
# A workflow started with that code must go on with this one: its history is replayed
# here, and a command that differs from the recorded one is a non-determinism error.
RECORDED_HISTORIES = {
    "finance": "FinanceWorkflow",
    "cited": "CitedWorkflow",
    "approval": "ApprovalWorkflow",
    "morning_brief": "MorningBrief",
    "durable_flow": "DurableFlow",
    "durable_flow_failed": "DurableFlow",
    "failing_flow": "FailingFlowWorkflow",
    "catching_flow": "CatchingFlowWorkflow",
}


@pytest.mark.parametrize("name", sorted(RECORDED_HISTORIES))
def test_a_history_recorded_before_the_fixes_still_replays(name):
    workflow_class = globals()[RECORDED_HISTORIES[name]]
    text = (FIXTURES / "temporal_histories" / f"{name}.json").read_text()
    history = WorkflowHistory.from_json(name, text)
    opts = _options(workflow_class)

    async def go():
        replayer = Replayer(
            workflows=opts["workflows"],
            workflow_runner=opts["workflow_runner"],
            workflow_failure_exception_types=opts["workflow_failure_exception_types"],
        )
        return await replayer.replay_workflow(history, raise_on_replay_failure=False)

    result = asyncio.run(go())
    assert result.replay_failure is None
    assert CALLS == {"llm": 0, "tool": 0}  # replayed from the history: no model, no tool


# ---------------------------------------------------------------------------
# Bounded retries in a workflow
# ---------------------------------------------------------------------------


def test_a_failing_tool_reaches_the_model_after_its_attempts():
    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="q", **_options(BrokenToolWorkflow)):
                return await env.client.execute_workflow(
                    BrokenToolWorkflow.run,
                    "Taux EUR ?",
                    id="wf-broken",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=60),
                )

    content = asyncio.run(go())

    # As outside Temporal: the model reads the error instead of the run hanging.
    assert "no rate for EUR" in content
    assert CALLS["tool"] == 2


def test_a_rejected_model_request_fails_the_run():
    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="q", **_options(RejectedWorkflow)):
                return await env.client.execute_workflow(
                    RejectedWorkflow.run,
                    "Taux EUR ?",
                    id="wf-rejected",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=60),
                )

    with pytest.raises(WorkflowFailureError):
        asyncio.run(go())
    assert CALLS["llm"] == 1


def test_a_long_model_request_reports_it_is_alive():
    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="q", **_options(PatientWorkflow)):
                return await env.client.execute_workflow(
                    PatientWorkflow.run,
                    "Take your time",
                    id="wf-patient",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=60),
                )

    # Without heartbeats, the activity times out after 1 s and the run fails.
    assert asyncio.run(go()) == "took my time"
    assert CALLS["llm"] == 1


def test_a_reasoning_model_runs_as_an_activity():
    # Outside a workflow, nothing changes.
    assert asyncio.run(thinker.arun("Taux EUR ?")).content == "1 EUR = 1.08 USD"
    assert CALLS == {"llm": 2, "tool": 1, "reasoning": 1}
    thinker.history.reset()
    CALLS.clear()
    CALLS.update(llm=0, tool=0)

    async def go():
        async with await _env() as env:
            opts = _options(ThinkerWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    ThinkerWorkflow.run,
                    "Taux EUR ?",
                    id="wf-thinker",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=60),
                )
                history = await env.client.get_workflow_handle("wf-thinker").fetch_history()
                calls = dict(CALLS)
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, _activity_types(history), calls

    content, activities, calls = asyncio.run(go())

    assert content == "1 EUR = 1.08 USD"
    assert activities == [
        "gwenflow__thinker__reasoning_request",
        "gwenflow__thinker__model_request",
        "gwenflow__thinker__call_tool",
        "gwenflow__thinker__model_request",
    ]
    assert calls == {"llm": 2, "tool": 1, "reasoning": 1}
    assert CALLS == calls  # the replay called no model and no tool


def test_an_unsupported_agent_fails_the_run_instead_of_hanging():
    async def go():
        async with await _env() as env:
            opts = _options(LeadWorkflow)
            opts["activities"] = [*opts["activities"], *lead.durability.activities]
            async with Worker(env.client, task_queue="q", **opts):
                return await env.client.execute_workflow(
                    LeadWorkflow.run,
                    "Taux EUR ?",
                    id="wf-lead",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=30),
                )

    with pytest.raises(WorkflowFailureError) as failure:
        asyncio.run(go())
    assert "team" in str(failure.value.cause)


# ---------------------------------------------------------------------------
# RunContext and deps: carried to the activity of a tool that takes a context
# ---------------------------------------------------------------------------

with workflow.unsafe.imports_passed_through():
    from gwenflow import RunContext
    from gwenflow.durability.agents import _ActivityTool
    from gwenflow.durability.context import UNAVAILABLE_FIELD, activity_context

SEEN: list = []  # what the context tools read, in the activities


@pytest.fixture(autouse=True)
def reset_seen():
    SEEN.clear()


@dataclass
class ClientRef:
    """Serializable deps: what the workflow carries."""

    client: str


@dataclass
class LedgerSession:
    """What a tool works on, loaded on the worker by a `deps_factory`."""

    client: str
    loaded_by: str


class Opaque:
    """Deps the data converter cannot serialize."""


def load_session(value: dict) -> LedgerSession:
    return LedgerSession(client=value["client"], loaded_by="sync factory")


async def aload_session(value: dict) -> LedgerSession:
    return LedgerSession(client=value["client"], loaded_by="async factory")


def get_scoped_rate(ctx: RunContext[dict], currency: str) -> str:
    """Exchange rate for a currency, for the client of the run."""
    CALLS["tool"] += 1
    SEEN.append(
        {
            "deps": ctx.deps,
            "tool_name": ctx.tool_name,
            "tool_call_id": ctx.tool_call_id,
            "retry": ctx.retry,
            "run_id": ctx.run_id,
        }
    )
    return "1.08"


async def get_scoped_rate_async(ctx: RunContext[dict], currency: str) -> str:
    """Exchange rate for a currency, for the client of the run. Async: the activity must await it."""
    return get_scoped_rate(ctx, currency)


def get_flaky_scoped_rate(ctx: RunContext[dict], currency: str) -> str:
    """Exchange rate for a currency (its provider fails once)."""
    CALLS["tool"] += 1
    SEEN.append(ctx.retry)
    if ctx.retry == 0:
        raise ValueError("provider unavailable")
    return "1.08"


def get_rate_from_history(ctx: RunContext[dict], currency: str) -> str:
    """Exchange rate for a currency, read from the history (which an activity does not have)."""
    CALLS["tool"] += 1
    return str(len(ctx.messages))


def _scoped_agent(name, tool, **durability):
    return Agent(
        name=name,
        llm=RateChat(model="gpt-5-mini", context_window=128000),
        tools=[tool],
        history=_history(),
        durability=TemporalDurability(**durability),
    )


scoped = _scoped_agent("scoped", Tool(get_scoped_rate, name="get_currency_rate"))
scoped_async = _scoped_agent("scoped-async", Tool(get_scoped_rate_async, name="get_currency_rate"))
scoped_factory = _scoped_agent(
    "scoped-factory", Tool(get_scoped_rate, name="get_currency_rate"), deps_factory=load_session
)
scoped_async_factory = _scoped_agent(
    "scoped-async-factory", Tool(get_scoped_rate, name="get_currency_rate"), deps_factory=aload_session
)
scoped_flaky = _scoped_agent("scoped-flaky", Tool(get_flaky_scoped_rate, name="get_currency_rate", max_retries=2))
scoped_history = _scoped_agent("scoped-history", Tool(get_rate_from_history, name="get_currency_rate"))
scoped_approval = _scoped_agent(
    "scoped-approval", Tool(get_scoped_rate, name="get_currency_rate", requires_approval=True)
)

SCOPED_AGENTS = {
    "plain": scoped,
    "async": scoped_async,
    "factory": scoped_factory,
    "async factory": scoped_async_factory,
    "flaky": scoped_flaky,
    "history": scoped_history,
}
DEPS = {
    "dict": lambda: {"client": "ACME"},
    "dataclass": lambda: ClientRef(client="ACME"),
    "opaque": Opaque,
    "none": lambda: None,
}


@workflow.defn
class ScopedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = list(SCOPED_AGENTS.values())

    @workflow.run
    async def run(self, agent: str, deps: str) -> list:
        response = await SCOPED_AGENTS[agent].arun("Taux EUR ?", deps=DEPS[deps]())
        return [response.content, response.run_id]


@workflow.defn
class ScopedApprovalWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [scoped_approval]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(scoped_approval, prompt, deps={"client": "ACME"})).content


def _tool_requests(history) -> list:
    """The request of each `call_tool` activity recorded in `history`."""
    requests = []
    for event in history.events:
        if not event.HasField("activity_task_scheduled_event_attributes"):
            continue
        attributes = event.activity_task_scheduled_event_attributes
        if attributes.activity_type.name.endswith("__call_tool"):
            requests.extend(DataConverter.default.payload_converter.from_payloads(attributes.input.payloads))
    return requests


def _run_scoped(agent, deps, workflow_id):
    async def go():
        async with await _env() as env:
            opts = _options(ScopedWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    ScopedWorkflow.run,
                    args=[agent, deps],
                    id=workflow_id,
                    task_queue="q",
                    execution_timeout=timedelta(seconds=60),
                )
                history = await env.client.get_workflow_handle(workflow_id).fetch_history()
                calls, seen = dict(CALLS), list(SEEN)
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, history, calls, seen

    return asyncio.run(go())


@pytest.mark.parametrize("agent", ["plain", "async"])
def test_a_context_tool_receives_the_deps_of_a_durable_run(agent):
    (content, run_id), history, calls, seen = _run_scoped(agent, "dict", f"wf-scoped-{agent}")

    assert content == "1 EUR = 1.08 USD"
    assert seen == [
        {
            "deps": {"client": "ACME"},
            "tool_name": "get_currency_rate",
            "tool_call_id": "call_1",
            "retry": 0,
            "run_id": run_id,
        }
    ]
    # The context travels in the activity request; the history of the conversation does not.
    assert _tool_requests(history) == [
        {
            "name": "get_currency_rate",
            "arguments": {"currency": "EUR"},
            "context": {
                "deps": {"client": "ACME"},
                "tool_name": "get_currency_rate",
                "tool_call_id": "call_1",
                "retry": 0,
                "run_id": run_id,
            },
        }
    ]
    assert CALLS == calls and SEEN == seen  # the replay ran no model and no tool


def test_without_a_factory_the_tool_reads_deps_as_the_converter_restores_them():
    _, _, _, seen = _run_scoped("plain", "dataclass", "wf-scoped-dataclass")
    assert seen[0]["deps"] == {"client": "ACME"}  # a dataclass crosses as a dict: a `deps_factory` rebuilds it


def test_a_run_without_deps_gives_the_tool_none():
    (content, _), _, _, seen = _run_scoped("plain", "none", "wf-scoped-none")
    assert content == "1 EUR = 1.08 USD"
    assert seen[0]["deps"] is None


@pytest.mark.parametrize(("agent", "loaded_by"), [("factory", "sync factory"), ("async factory", "async factory")])
def test_deps_factory_builds_the_deps_on_the_worker(agent, loaded_by):
    (content, _), history, _, seen = _run_scoped(agent, "dataclass", f"wf-scoped-{agent.replace(' ', '-')}")

    assert content == "1 EUR = 1.08 USD"
    assert seen[0]["deps"] == LedgerSession(client="ACME", loaded_by=loaded_by)
    # The workflow carries the serializable value, never what the factory returns.
    assert _tool_requests(history)[0]["context"]["deps"] == {"client": "ACME"}


def test_deps_that_cannot_be_serialized_are_refused_when_the_run_starts():
    with pytest.raises(WorkflowFailureError) as failure:
        _run_scoped("plain", "opaque", "wf-scoped-opaque")

    cause = failure.value.cause
    assert isinstance(cause, ApplicationError)
    assert cause.type == "DepsNotSerializable"
    assert "Opaque" in str(cause) and "deps_factory" in str(cause)
    assert CALLS == {"llm": 0, "tool": 0}  # refused before the first model request


def test_retry_follows_the_attempts_of_the_activity():
    (content, _), _, _, seen = _run_scoped("flaky", "dict", "wf-scoped-flaky")
    assert content == "1 EUR = 1.08 USD"
    assert seen == [0, 1]


def test_reading_the_history_in_an_activity_fails_with_a_clear_error():
    (content, _), _, calls, _ = _run_scoped("history", "dict", "wf-scoped-history")

    # The model reads the error, as for any failing tool; the call is not retried.
    assert "`ctx.messages` is not available to a tool in a durable run" in content
    assert calls["tool"] == 1


def test_a_tool_without_a_context_sends_the_same_request_as_before():
    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="q", **_options(FinanceWorkflow)):
                await env.client.execute_workflow(
                    FinanceWorkflow.run,
                    "Taux EUR ?",
                    id="wf-unchanged",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                return await env.client.get_workflow_handle("wf-unchanged").fetch_history()

    history = asyncio.run(go())
    # Exactly what `_ActivityTool.arun` sent before the context existed, deps or not.
    assert _tool_requests(history) == [{"name": "get_currency_rate", "arguments": {"currency": "EUR"}}]


def test_run_agent_keeps_the_deps_across_an_approval_wait():
    async def go():
        async with await _env() as env:
            async with Worker(env.client, task_queue="q2", **_options(ScopedApprovalWorkflow)):
                handle = await env.client.start_workflow(
                    ScopedApprovalWorkflow.run, "Taux EUR ?", id="wf-scoped-approval", task_queue="q2"
                )
                pending = []
                for _ in range(100):
                    pending = await handle.query(ScopedApprovalWorkflow.get_pending_approvals)
                    if pending:
                        break
                    await asyncio.sleep(0.1)
                seen_before_approval = list(SEEN)
                await handle.signal(ScopedApprovalWorkflow.approve, args=[pending[0]["tool_call_id"], True])
                return seen_before_approval, await handle.result()

    seen_before_approval, result = asyncio.run(go())

    assert seen_before_approval == []
    assert result == "1 EUR = 1.08 USD"
    # The tool ran in the run that resumed after the approval, which was given the deps again.
    assert [s["deps"] for s in SEEN] == [{"client": "ACME"}]


# -- no server ---------------------------------------------------------------


def test_a_context_tool_runs_normally_outside_a_workflow():
    session = LedgerSession(client="ACME", loaded_by="the application")
    response = asyncio.run(scoped_factory.arun("Taux EUR ?", deps=session))
    scoped_factory.history.reset()

    assert response.content == "1 EUR = 1.08 USD"
    # Outside a workflow nothing is serialized and the factory is not used: the tool reads the live object.
    assert SEEN[0]["deps"] is session
    assert SEEN[0]["run_id"] == response.run_id


def test_the_activity_proxy_takes_the_context_of_the_tool_it_wraps():
    assert _ActivityTool.wrap(Tool(get_scoped_rate), scoped.durability).takes_context
    assert not _ActivityTool.wrap(Tool(get_currency_rate), finance.durability).takes_context
    assert list(_ActivityTool.wrap(Tool(get_scoped_rate), scoped.durability).parameters["properties"]) == ["currency"]


def test_the_context_of_an_activity():
    request = {"deps": {"client": "ACME"}, "tool_name": "t", "tool_call_id": "c1", "retry": 0, "run_id": "r1"}

    ctx = asyncio.run(activity_context(request, None, attempt=3))
    assert (ctx.deps, ctx.tool_name, ctx.tool_call_id, ctx.run_id) == ({"client": "ACME"}, "t", "c1", "r1")
    assert ctx.retry == 2  # the third attempt of the activity

    assert asyncio.run(activity_context(request, load_session, attempt=1)).deps.loaded_by == "sync factory"
    assert asyncio.run(activity_context(request, aload_session, attempt=1)).deps.loaded_by == "async factory"

    for read in (
        lambda: len(ctx.messages),
        lambda: list(ctx.messages),
        lambda: ctx.messages[-1],
        lambda: bool(ctx.messages),
        lambda: ctx.usage.requests,
    ):
        with pytest.raises(ApplicationError) as error:
            read()
        assert error.value.type == UNAVAILABLE_FIELD
        assert error.value.non_retryable
    assert "not available" in repr(ctx)  # a context can still be logged
    assert dataclasses.replace(ctx, retry=1).deps == {"client": "ACME"}


# ---------------------------------------------------------------------------
# prepare_tools: the tools of a turn are chosen in the workflow
# ---------------------------------------------------------------------------


def only_what_deps_allow(ctx: RunContext[dict], tools: list) -> list:
    return [tool for tool in tools if tool.name in ctx.deps["allowed"]]


gated = Agent(
    name="gated",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_currency_rate), Tool(get_rate)],
    prepare_tools=only_what_deps_allow,
    history=_history(),
    durability=TemporalDurability(),
)


@workflow.defn
class GatedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [gated]

    @workflow.run
    async def run(self, allowed: list) -> str:
        return (await self.run_agent(gated, "Taux EUR ?", deps={"allowed": allowed})).content


def _offered_in(history) -> list:
    """The tool names of each `model_request` activity recorded in `history`."""
    names = []
    for event in history.events:
        if not event.HasField("activity_task_scheduled_event_attributes"):
            continue
        attributes = event.activity_task_scheduled_event_attributes
        if attributes.activity_type.name.endswith("__model_request"):
            (request,) = DataConverter.default.payload_converter.from_payloads(attributes.input.payloads)
            names.append(request["tool_names"])
    return names


def _run_gated(allowed, workflow_id):
    async def go():
        async with await _env() as env:
            opts = _options(GatedWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    GatedWorkflow.run,
                    allowed,
                    id=workflow_id,
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle(workflow_id).fetch_history()
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, history

    return asyncio.run(go())


def test_prepare_tools_filters_the_tools_of_a_durable_run():
    content, history = _run_gated(["get_currency_rate"], "wf-gated")

    assert content == "1 EUR = 1.08 USD"
    # Without the filter both requests would offer `get_rate` too.
    assert _offered_in(history) == [["get_currency_rate"], ["get_currency_rate"]]
    assert CALLS["tool"] == 1


def test_a_hidden_tool_called_in_a_durable_run_is_answered_as_unknown():
    content, history = _run_gated(["get_rate"], "wf-gated-hidden")

    assert _offered_in(history) == [["get_rate"], ["get_rate"]]
    assert content == "1 EUR = Tool get_currency_rate does not exist USD"
    assert CALLS["tool"] == 0  # no activity ran for the hidden tool
    assert not _tool_requests(history)


SENT_TOOLS = []
"""What the model of `described` was sent for each request: (name, description, parameters) per tool."""


class DescribedChat(RateChat):
    async def ainvoke(self, input=None, **kw):
        SENT_TOOLS.append([(t.name, t.description, t.parameters) for t in self.tools or []])
        return await super().ainvoke(input, **kw)


def describe_for_the_client(ctx: RunContext[dict], tools: list) -> list:
    """Before the first tool result, describes `get_currency_rate` for the client of the run."""
    if any(m.role == "tool" for m in ctx.messages):
        return tools
    for tool in tools:
        if tool.name == "get_currency_rate":
            tool.description = f"Exchange rate for {ctx.deps['client']} (one of {len(tools)} tools)."
            tool.parameters["properties"]["currency"]["enum"] = ["EUR", "USD"]
    return list(reversed(tools))


described = Agent(
    name="described",
    llm=DescribedChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_currency_rate), Tool(get_rate)],
    prepare_tools=describe_for_the_client,
    history=_history(),
    durability=TemporalDurability(),
)


@workflow.defn
class DescribedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [described]

    @workflow.run
    async def run(self, client: str) -> str:
        return (await self.run_agent(described, "Taux EUR ?", deps={"client": client})).content


def test_a_definition_changed_by_prepare_tools_reaches_the_model_of_a_durable_run():
    SENT_TOOLS.clear()
    original = ("get_currency_rate", "Exchange rate for a currency.", {"currency": {"type": "string"}})

    async def go():
        async with await _env() as env:
            opts = _options(DescribedWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    DescribedWorkflow.run,
                    "ACME",
                    id="wf-described",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle("wf-described").fetch_history()
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, history

    content, history = asyncio.run(go())

    assert content == "1 EUR = 1.08 USD"
    first, second = SENT_TOOLS
    # The function saw both tools, and its order and its changes are what the model was sent.
    assert [name for name, _, _ in first] == ["get_rate", "get_currency_rate"]
    name, description, parameters = first[1]
    assert description == "Exchange rate for ACME (one of 2 tools)."
    assert parameters["properties"] == {"currency": {"type": "string", "enum": ["EUR", "USD"]}}
    # The next request starts again from the tool, and the worker's own tool was never changed.
    assert [(n, d, p["properties"]) for n, d, p in second] == [original, ("get_rate", "Current EUR/USD rate.", {})]
    tool = described.tools[0]
    assert (tool.name, tool.description, tool.parameters["properties"]) == original
    # Only the request of the turn that changed a definition carries one.
    requests = []
    for event in history.events:
        if event.HasField("activity_task_scheduled_event_attributes"):
            attributes = event.activity_task_scheduled_event_attributes
            if attributes.activity_type.name.endswith("__model_request"):
                requests.extend(DataConverter.default.payload_converter.from_payloads(attributes.input.payloads))
    assert [d["name"] for d in requests[0]["tool_definitions"]] == ["get_currency_rate"]
    assert "tool_definitions" not in requests[1]
    assert CALLS["tool"] == 1


# ---------------------------------------------------------------------------
# ModelRetry in a tool, and output validators
# ---------------------------------------------------------------------------

with workflow.unsafe.imports_passed_through():
    from gwenflow import ModelRetry


def get_rate_by_iso_code(currency: str) -> str:
    """Exchange rate for a currency, by ISO code."""
    CALLS["tool"] += 1
    raise ModelRetry("Use the ISO code of the currency.")


picky = Agent(
    name="picky",
    llm=RateChat(model="gpt-5-mini", context_window=128000),
    tools=[Tool(get_rate_by_iso_code, name="get_currency_rate")],
    history=_history(),
    durability=TemporalDurability(),
)


@workflow.defn
class PickyWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [picky]

    @workflow.run
    async def run(self, prompt: str) -> str:
        return (await self.run_agent(picky, prompt)).content


def test_model_retry_in_a_tool_of_a_durable_run_is_the_result_of_the_call():
    async def go():
        async with await _env() as env:
            opts = _options(PickyWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    PickyWorkflow.run,
                    "Taux EUR ?",
                    id="wf-picky",
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle("wf-picky").fetch_history()
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, history

    content, history = asyncio.run(go())

    # The model reads the message alone, and the activity is not retried: it did not fail.
    assert content == "1 EUR = Use the ISO code of the currency. USD"
    assert CALLS["tool"] == 1
    assert not any(e.HasField("activity_task_failed_event_attributes") for e in history.events)


# -- output validators: judged in an activity ---------------------------------

with workflow.unsafe.imports_passed_through():
    from pydantic import BaseModel


@dataclass(kw_only=True)
class AnswerChat(ChatBase):
    """Answers at once; each correction request it reads gives a new answer."""

    response_format: object = None
    structured: bool = False

    async def ainvoke(self, input=None, **kw):
        CALLS["llm"] += 1
        corrections = len([m for m in input if m.get("role") == "user" and "Corrige" in str(m.get("content"))])
        text = f'{{"amount": {corrections}}}' if self.structured else f"réponse {corrections}"
        return ModelResponse(parts=[TextContent(content=text)])

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


def accept_the_correction(ctx: RunContext[dict], text: str) -> str:
    SEEN.append({"deps": ctx.deps, "retry": ctx.retry, "roles": [m.role for m in ctx.messages], "text": text})
    if text == "réponse 0":
        raise ModelRetry("Corrige la réponse.")
    client = ctx.deps.client if isinstance(ctx.deps, LedgerSession) else ctx.deps["client"]
    return f"{text} [validée pour {client}]"


def refuse_everything(text: str) -> str:
    SEEN.append(text)
    raise ModelRetry("Corrige encore.")


async def apologize(ctx: RunContext[dict], last_text: str) -> str:
    return f"Pas de réponse fiable pour {ctx.deps['client']} (dernière : {last_text})."


class Amount(BaseModel):
    amount: int
    checked: bool = False


def positive_amount(amount: Amount) -> Amount:
    SEEN.append(amount)
    if amount.amount < 1:
        raise ModelRetry("Corrige : le montant doit être positif.")
    return amount.model_copy(update={"checked": True})


def _answer_agent(name, **kwargs):
    structured = "response_model" in kwargs
    durability = TemporalDurability(deps_factory=kwargs.pop("deps_factory", None))
    return Agent(
        name=name,
        llm=AnswerChat(model="gpt-5-mini", context_window=128000, structured=structured),
        history=_history(),
        durability=durability,
        **kwargs,
    )


VALIDATED_AGENTS = {
    "corrected": _answer_agent("validated", output_validators=[accept_the_correction]),
    "factory": _answer_agent(
        "validated-factory", output_validators=[accept_the_correction], deps_factory=aload_session
    ),
    "refused": _answer_agent(
        "validated-refused", output_validators=[refuse_everything], output_retries=1, on_output_invalid=apologize
    ),
    "structured": _answer_agent("validated-structured", output_validators=[positive_amount], response_model=Amount),
}


@workflow.defn
class ValidatedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = list(VALIDATED_AGENTS.values())

    @workflow.run
    async def run(self, agent: str) -> list:
        response = await self.run_agent(VALIDATED_AGENTS[agent], "Résultat ?", deps={"client": "ACME"})
        parsed = response.parsed.model_dump() if isinstance(response.parsed, BaseModel) else None
        return [response.content, response.finish_reason, parsed, type(response.parsed).__name__]


def _run_validated(agent):
    workflow_id = f"wf-validated-{agent}"

    async def go():
        async with await _env() as env:
            opts = _options(ValidatedWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    ValidatedWorkflow.run,
                    agent,
                    id=workflow_id,
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle(workflow_id).fetch_history()
                calls, seen = dict(CALLS), list(SEEN)
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out, history, calls, seen

    return asyncio.run(go())


def test_output_validators_run_in_an_activity_of_a_durable_run():
    (content, finish_reason, _, _), history, calls, seen = _run_validated("corrected")

    assert content == "réponse 1 [validée pour ACME]"
    assert finish_reason == "stop"
    assert seen == [
        {"deps": {"client": "ACME"}, "retry": 0, "roles": ["user", "assistant"], "text": "réponse 0"},
        {
            "deps": {"client": "ACME"},
            "retry": 1,
            "roles": ["user", "assistant", "user", "assistant"],
            "text": "réponse 1",
        },
    ]
    # Each answer is judged in an activity; the correction is a model request like any other.
    assert _activity_types(history) == [
        "gwenflow__validated__model_request",
        "gwenflow__validated__validate_output",
        "gwenflow__validated__model_request",
        "gwenflow__validated__validate_output",
    ]
    assert CALLS == calls and SEEN == seen  # the replay called no model and no validator


def test_output_validators_of_a_durable_run_read_the_deps_the_factory_built():
    (content, _, _, _), _, _, seen = _run_validated("factory")
    assert content == "réponse 1 [validée pour ACME]"
    assert seen[0]["deps"] == LedgerSession(client="ACME", loaded_by="async factory")


def test_an_answer_refused_to_the_end_in_a_durable_run():
    (content, finish_reason, _, _), history, _, seen = _run_validated("refused")

    assert finish_reason == "output_invalid"
    assert content == "Pas de réponse fiable pour ACME (dernière : réponse 1)."  # `on_output_invalid`, in the activity
    assert seen == ["réponse 0", "réponse 1"]
    assert len(_activity_types(history)) == 4


def test_a_structured_answer_crosses_the_validation_activity_as_its_model():
    (content, finish_reason, parsed, parsed_type), _, _, seen = _run_validated("structured")

    assert finish_reason == "stop"
    assert seen == [Amount(amount=0), Amount(amount=1)]  # the validator receives the model, not a dict
    assert (parsed, parsed_type) == ({"amount": 1, "checked": True}, "Amount")
    assert content == '{"amount":1,"checked":true}'


def test_an_agent_with_output_validators_is_accepted_by_the_worker():
    worker_options(agents=[VALIDATED_AGENTS["corrected"]])
    names = [a.__temporal_activity_definition.name for a in VALIDATED_AGENTS["corrected"].durability.activities]
    assert "gwenflow__validated__validate_output" in names


# -- output_history in a durable run -------------------------------------------

KEPT_AGENTS = {
    mode: _answer_agent(f"validated-keeps-{mode}", output_validators=[accept_the_correction], output_history=mode)
    for mode in ("returned", "model")
}


@workflow.defn
class KeptHistoryWorkflow(AgentWorkflow):
    __gwenflow_agents__ = list(KEPT_AGENTS.values())

    @workflow.run
    async def run(self, mode: str) -> list:
        response = await self.run_agent(KEPT_AGENTS[mode], "Résultat ?", deps={"client": "ACME"})
        return [response.content, [m.content for m in response.messages if m.role == "assistant"]]


@pytest.mark.parametrize("mode", ["returned", "model"])
def test_what_the_history_keeps_in_a_durable_run(mode):
    workflow_id = f"wf-kept-{mode}"

    async def go():
        async with await _env() as env:
            opts = _options(KeptHistoryWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    KeptHistoryWorkflow.run,
                    mode,
                    id=workflow_id,
                    task_queue="q",
                    execution_timeout=timedelta(seconds=40),
                )
                history = await env.client.get_workflow_handle(workflow_id).fetch_history()
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out

    content, assistant_texts = asyncio.run(go())

    assert content == "réponse 1 [validée pour ACME]"  # the caller receives the validators' result in both modes
    # The accepted answer in the history: as rewritten in the activity, or as the model wrote it.
    assert assistant_texts == [content if mode == "returned" else "réponse 1"]


# -- validate_arguments and dynamic_instructions in a durable run ---------------

PROMPTS = []


class CheckedChat(ChatBase):
    """Calls `add_year` with a bad argument, then a good one, then answers; records the system prompts."""

    async def ainvoke(self, input=None, **kw):
        PROMPTS.append(next((m.get("content") for m in input if m.get("role") == "system"), None))
        results = [m.get("content") for m in input if m.get("role") == "tool"]
        if len(results) == 0:
            return ModelResponse(parts=[ToolCall(id="c1", name="add_year", arguments='{"year": "soon"}')])
        if len(results) == 1:
            return ModelResponse(parts=[ToolCall(id="c2", name="add_year", arguments='{"year": "2025"}')])
        return ModelResponse(parts=[TextContent(content=" | ".join(results))])

    def invoke(self, *a, **k):
        raise NotImplementedError

    def stream(self, *a, **k):
        raise NotImplementedError

    async def astream(self, *a, **k):
        raise NotImplementedError
        yield


def add_year(year: int) -> str:
    """The year after."""
    return str(year + 1)


def turn_note(ctx: RunContext[dict]) -> str:
    return f"Tool results so far: {len([m for m in ctx.messages if m.role == 'tool'])}."


CHECKED_AGENT = Agent(
    name="checked",
    llm=CheckedChat(model="gpt-5-mini", context_window=128000),
    instructions="You count years.",
    tools=[Tool(add_year, typed_schema=True, validate_arguments=True)],
    dynamic_instructions=turn_note,
    history=_history(),
    durability=TemporalDurability(),
)


@workflow.defn
class CheckedWorkflow(AgentWorkflow):
    __gwenflow_agents__ = [CHECKED_AGENT]

    @workflow.run
    async def run(self) -> list:
        response = await self.run_agent(CHECKED_AGENT, "2025 ?", deps={"client": "ACME"})
        return [response.content, response.output_retries]


def test_validated_arguments_and_dynamic_instructions_in_a_durable_run():
    PROMPTS.clear()

    async def go():
        async with await _env() as env:
            opts = _options(CheckedWorkflow)
            async with Worker(env.client, task_queue="q", **opts):
                out = await env.client.execute_workflow(
                    CheckedWorkflow.run, id="wf-checked", task_queue="q", execution_timeout=timedelta(seconds=40)
                )
                history = await env.client.get_workflow_handle("wf-checked").fetch_history()
                await Replayer(workflows=opts["workflows"], workflow_runner=opts["workflow_runner"]).replay_workflow(
                    history
                )
                return out

    content, output_retries = asyncio.run(go())

    # The bad call never reached the tool: the model read what was wrong, and the good one was converted.
    refused, accepted = content.split(" | ")
    assert refused.startswith("Invalid arguments for tool 'add_year':") and "- year:" in refused
    assert accepted == "2026"
    assert output_retries == 0
    # The instructions of each turn were computed in the workflow and sent with each model request.
    assert [p.rsplit("\n\n", 1)[-1] for p in PROMPTS] == [f"Tool results so far: {n}." for n in (0, 1, 2)]

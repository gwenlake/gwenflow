import asyncio
import contextvars
import copy
import inspect
import json
import math
import queue
import re
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Type,
    Union,
)

from pydantic import BaseModel, ValidationError

from gwenflow.agents.subagents import (
    FAST_MODEL,
    SPAWN_AGENT_TOOL,
    SUBAGENT_ABANDONED,
    SUBAGENT_EVENT_POLL_SECONDS,
    SUBAGENT_INSTRUCTIONS,
    SUBAGENT_MODELS,
    SUBAGENT_NAME,
    SUBAGENT_NAME_MAX_CHARS,
    spawn_agent_description,
    spawn_agent_parameters,
)
from gwenflow.exceptions import ModelRetry
from gwenflow.llms import ChatBase, ChatOpenAI
from gwenflow.llms.base import CONTEXT_SAFETY_RATIO, FINISH_CONTENT_FILTER, FINISH_LENGTH
from gwenflow.logger import logger
from gwenflow.memory import ChatMemoryBuffer, ChatSummaryMemoryBuffer, MemoryToolset
from gwenflow.memory.chat_memory_buffer import DEFAULT_MAX_FRACTION
from gwenflow.memory.compaction import PINNED_KEY, pin
from gwenflow.retriever import Retriever
from gwenflow.skills import Skill, SkillsToolset
from gwenflow.telemetry import tracer
from gwenflow.telemetry._semconv import (
    DELEGATION_FINISH_REASON,
    SUBAGENT_DESCRIPTION,
    SUBAGENT_MODEL,
    SUBAGENT_MODEL_NAME,
    SUBAGENT_SKILLS,
    SUBAGENT_STRUCTURED,
    SUBAGENT_TOOLS,
)
from gwenflow.tools import BaseTool, MCPServer, Tool, ToolDefinition, ToolReturn
from gwenflow.tools.tool import bind_run_context
from gwenflow.types import (
    AgentEventCompleted,
    AgentEventContent,
    AgentEventStarted,
    AgentEventSubagentCompleted,
    AgentEventSubagentStarted,
    AgentEventThinking,
    AgentEventToolApprovalRequired,
    AgentEventToolCompleted,
    AgentEventToolStarted,
    AgentResponse,
    AgentResponseEvent,
    AgentUsage,
    ContextUsage,
    ContextWindowInfo,
    Message,
    ModelResponse,
    RequestUsage,
    RunContext,
    TextContent,
    ToolApprovalRequest,
    ToolCall,
    ToolDenied,
    ToolResponse,
)
from gwenflow.types.response import TOOL_METADATA_KEY
from gwenflow.types.run_context import context_parameter
from gwenflow.utils import extract_json_str
from gwenflow.utils.durable import in_sandbox, in_workflow, new_id
from gwenflow.utils.tokens import keep_tokens_from_text

try:
    from temporalio.exceptions import ActivityError
except ImportError:  # temporal is optional

    class ActivityError(Exception):  # type: ignore[no-redef]
        pass


_CURRENT_TOOL_CALL_ID: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "gwenflow_current_tool_call_id", default=None
)


def _warn_same_name_tools(tools: List[BaseTool]) -> None:
    names = [tool.name for tool in tools]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        logger.warning(
            f"Several tools are named {twice}: the last one of each name is the one called. "
            "Give an MCP server a `tool_prefix` to tell its tools apart."
        )


def _in_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


# One tool catalog per run, shared with that run's worker threads.
_RUN_TOOLS: contextvars.ContextVar[Optional[tuple["Agent", List[BaseTool]]]] = contextvars.ContextVar(
    "gwenflow_run_tools", default=None
)

FINAL_RESULT_TOOL = "final_result"
READ_TOOL_OUTPUT = "read_tool_output"
MAX_STORED_TOOL_OUTPUTS = 50

PROMPT_KNOWLEDGE = """\
## Use the following references from the knowledge base if it helps:

<references>
{references}
</references>
"""

PROMPT_CONTEXT = """\
## Use the following context if it helps:

<context>
{context}
</context>
"""

PROMPT_JSON_SCHEMA = """\
## Provide your output using the following JSON schema:

<json_schema>
{json_schema}
</json_schema>
"""


@dataclass(kw_only=True)
class FinalResultTool(BaseTool):
    """The `response_model` exposed as a tool (pydantic-ai's `final_result`).

    When an agent has both tools and a `response_model`, the schema is offered
    to the model as one more function. Calling it *is* the final answer: the
    agent validates the arguments and ends the run instead of executing
    anything. Tool-capable models end their tool loop with a tool call far
    more reliably than they switch to writing raw JSON text, and no native
    `response_format` is needed while tools are on offer (see
    `Agent._configure_llm_for_turn`).
    """

    name: str = FINAL_RESULT_TOOL
    description: str = (
        "Return your final answer. Call this once you have gathered everything you need: "
        "its arguments are the complete, final answer."
    )

    def _run(self, **kwargs: Any) -> Any:  # never executed: see Agent._answer_from_tool_calls
        return kwargs


MAX_VALIDATION_RETRIES = 3

FINISH_OUTPUT_INVALID = "output_invalid"
OUTPUT_HISTORY_RETURNED = "returned"
OUTPUT_HISTORY_MODEL = "model"
"""`finish_reason` of a run whose final answer the output validators refused to the end."""
"""How many times an invalid structured (`response_model`) answer is sent
back to the model for correction before giving up (parsed=None, raw
content kept)."""

CUT_SHORT_REASONS = (FINISH_LENGTH, FINISH_CONTENT_FILTER)
"""Finish reasons of a model turn whose answer was cut short; a run whose final
answer was cut short ends with the same reason instead of "stop"."""

MAX_CUT_SHORT_TOOL_TURNS = 2
"""Consecutive turns whose tool calls the output token limit cut before the run
gives up with `finish_reason="length"`: one retry covers a model that can
shorten its arguments, a second cut means the limit is too low for the task."""

CUT_SHORT_TOOL_CALL = (
    "The call to `{name}` was cut off by the output token limit before its arguments were complete, "
    "so it was not run. Make the call again with shorter arguments, or split the work into several calls."
)

FILTERED_TOOL_CALL = (
    "The call to `{name}` was stopped by the provider's content filter before its arguments were complete, "
    "so it was not run."
)


CUT_SHORT_ARGUMENTS = "{}"
"""Arguments the history keeps for a tool call the output token limit cut:
half-written JSON would be refused by the servers that parse the arguments of
past calls."""


def _complete_arguments(arguments: Any) -> bool:
    """Whether tool-call arguments are whole: a dict, nothing, or a JSON object."""
    if not isinstance(arguments, str) or not arguments.strip():
        return True
    try:
        return isinstance(json.loads(arguments), dict)
    except json.JSONDecodeError:
        return False


def _cut_tool_calls(tool_calls: List[ToolCall]) -> List[ToolCall]:
    """The calls of a turn stopped by the output token limit that the limit cut.

    Arguments left as incomplete JSON were cut. So was the last call, the one
    being written when the limit fell, unless its arguments are text holding a
    whole JSON object: with none, the limit fell before their first byte; as a
    dict (Anthropic outside streaming), the provider parsed what it had and
    nothing tells a whole call from a cut one.
    """
    last = len(tool_calls) - 1
    return [
        t
        for i, t in enumerate(tool_calls)
        if not _complete_arguments(t.arguments)
        or (i == last and not (isinstance(t.arguments, str) and t.arguments.strip()))
    ]


def _model_messages(messages: List[Message]) -> List[Dict[str, Any]]:
    """The messages of a model request, without the tool metadata kept for the application."""
    dicts = []
    for message in messages:
        message_dict = message.to_dict()
        if TOOL_METADATA_KEY in message.extra:
            extra = {key: value for key, value in message.extra.items() if key != TOOL_METADATA_KEY}
            message_dict.pop("extra")
            if extra:
                message_dict["extra"] = extra
        dicts.append(message_dict)
    return dicts


ToolApprovals = Dict[str, Union[bool, ToolDenied]]
"""The user's decisions on the tool calls a run paused on, by tool call id:
True runs the call, False or a `ToolDenied` (with the reason the model reads)
refuses it. Only an explicit True approves."""


@dataclass
class _OutputVerdict:
    """What the output validators decided about a final answer."""

    content: Optional[str] = None
    """The text of the answer: validated, or the text given in place of a refused answer."""
    parsed: Any = None
    correction: Optional[str] = None
    """Sent back to the model, which answers again."""
    refused: bool = False
    """No correction is left: the run ends without a valid answer."""


class _SubagentPausedError(Exception):
    pass


@dataclass
class _PausedSubagent:
    worker: "Agent"
    description: str
    requests: List[ToolApprovalRequest]
    elapsed: float


UNANSWERED_APPROVAL = "The user did not answer this approval request and sent a new message instead."
"""Tool result of a pending call left without a decision when the next run starts."""


@dataclass
class Agent:
    id: str | None = None
    """The unique id of the agent."""

    name: str | None = None
    """The name of the agent."""

    description: str | None = None
    """A description of the agent, used as a handoff, so that the manager knows what it does."""

    system_prompt: str | None = None
    """System prompt."""

    instructions: str | List[str] | None = None
    """The instructions for the agent."""

    response_model: Optional[Union[Dict[str, Any], Type[BaseModel]]] = None
    """Response model."""

    llm: Optional[ChatBase] = None
    """The model implementation to use when invoking the LLM."""

    tools: List[BaseTool] = field(default_factory=list)
    """A list of tools that the agent can use."""

    prepare_tools: Optional[Callable[[RunContext, List[ToolDefinition]], Any]] = field(default=None, kw_only=True)
    """Chooses the tools offered to the model on each turn: `prepare_tools(ctx, tools) -> tools`.

    Called before every model request with the run's `RunContext` and a `ToolDefinition`
    (name, description, parameters) for each of the agent's tools; returns the definitions
    to offer on that turn, in the order it wants (an empty list offers none). Sync or async.
    The definitions are copies made for that request: the function never reaches the
    agent's tools, and a `description` or `parameters` it changes is what the model is sent
    for that request only. A name it was not given is refused (a tool cannot be renamed);
    the same name twice keeps the first. Arguments are still validated against the
    function's annotations (`validate_arguments`), not against changed `parameters`. A call
    to a tool that was not offered is answered as a call to a tool that does not exist."""

    dynamic_instructions: Optional[Callable[[RunContext], Any]] = field(default=None, kw_only=True)
    """Instructions that follow the state of the run: `dynamic_instructions(ctx) -> str | None`.

    Called before every model request with the run's `RunContext`; the text it returns is
    added to the end of the system prompt for that request only (None or an empty text adds
    nothing). The rest of the prompt is unchanged. Sync or async."""

    mcp_servers: List[MCPServer] = field(default_factory=list)
    """A list of MCP servers that the agent can use."""

    typed_tool_schemas: bool = field(default=False, kw_only=True)
    """The default `typed_schema` of the tools this agent wraps itself, with `@agent.tool`.
    A tool built elsewhere (`Tool(function)`, a `BaseTool`, the tools of a skill or of a
    harness) carries its own setting. `validate_tool_arguments=True` implies it."""

    validate_tool_arguments: bool = field(default=False, kw_only=True)
    """Default of `validate_arguments` for the tools registered with `@agent.tool`: the
    arguments the model sends are validated against the annotations, and the model is told
    what is wrong instead of the tool running on them. Their schema then follows the
    annotations (`typed_schema`), whatever `typed_tool_schemas` says. The tools the agent is
    given keep their own setting."""

    tool_choice: Literal["auto", "required", "none"] | str | None = None
    """The tool choice to use when calling the model."""

    reasoning_model: Optional[ChatBase] = None
    """Reasoning model."""

    history: ChatMemoryBuffer | None = None
    """Conversation memory. None: a `ChatSummaryMemoryBuffer` on `max_fraction`
    0.85 of the model's window, summarizing with `summarizer` or a copy of `llm`."""

    summarizer: Optional[ChatBase] = None
    """LLM used to summarize the history when it is compacted; a cheaper model
    than `llm` is a good choice. None: a copy of `llm` without tools. Ignored
    when `history` is given."""
    """Historical messages for the agent."""

    retriever: Optional[Retriever] = None
    """Retriever for the agent."""

    team: List["Agent"] | None = None
    """Team of agents. Each member is exposed to the model as an
    `ask_<name>` tool. Every handoff runs on a fresh clone of the member
    (same configuration, empty history): delegated tasks must therefore be
    self-contained — the member never sees the parent conversation."""

    subagents: bool = False

    subagent_llm: Optional[ChatBase] = None

    subagent_max_turns: Optional[int] = 25

    subagent_max_concurrency: Optional[int] = 4

    subagent_timeout: Optional[float] = None

    max_turns: Optional[int] = 100
    """Maximum turn (tool calls, llm calls) an agent can do."""

    commands: Any = None
    """Deprecated and ignored: slash commands were removed in 1.6.0."""

    warn_near_limits: bool = False
    """Tell the model, in the system prompt of the request, when the run is
    close to a limit: `warning_threshold` of the context budget or of
    `max_turns` (URGENT), compaction imminent or `critical_remaining_turns`
    left (CRITICAL). Request-scoped: nothing is written in the history."""

    warning_threshold: float = 0.7
    critical_remaining_turns: int = 3

    on_context_usage: Optional[Callable[[ContextUsage], None]] = None
    """Called before every request with the size of the history against the
    model's window (see `ContextUsage`)."""

    max_tool_output_tokens: Optional[int] = None
    """Cap on a single tool result. A longer result is stored aside: the model
    gets its beginning plus a reference, and a `read_tool_output` tool to page
    through the rest — instead of one grep or file read filling the context.
    None (default) keeps results whole."""

    _tool_outputs: Dict[str, str] = field(default_factory=dict, init=False, repr=False)
    """Full tool results set aside by `max_tool_output_tokens`, by reference.
    Shared with clones, so a handoff's references stay readable."""

    skills: List[Skill] = field(default_factory=list)

    skill_script_tools: bool = True
    """Register the tools defined in the skills' `scripts/` files. False when the
    application creates those tools itself (they need its connections, its
    state): the skills then only bring their instructions."""

    memory: Optional[MemoryToolset] = None
    """Long-term markdown memory: a `## Memory` block in the system prompt plus
    the editing tools (`read_memory`, `memory_edit`, ...). Load it with
    `await memory.aload()` before the run and persist with `await memory.aflush()`
    after; the block is not rendered when `system_prompt` is set."""
    """Skills that extend the agent's instructions."""

    total_usage: AgentUsage = field(default_factory=AgentUsage)
    """Cumulative usage across every run of this agent, team delegations
    included."""

    pricing: Optional[Dict[str, float]] = None
    """Optional price grid in dollars per MILLION tokens, e.g.
    {"input": 3.0, "output": 15.0} (optional keys: "cache_read",
    "cache_write"), the format of `lookup_model_info(model)["pricing"]`. Not
    used by gwenflow itself since slash commands were removed; kept for
    callers that estimate costs from `total_usage`."""

    delegation_usage: AgentUsage = field(default_factory=AgentUsage)
    """Cumulative usage of team handoffs (sub-agent runs). Informational
    breakdown: this spend is already folded into `total_usage`."""

    _pending_delegation_usage: AgentUsage = field(default_factory=AgentUsage, init=False, repr=False)
    """Delegation usage accumulated since the last drain. Guarded by
    `_delegation_lock` because handoffs may run in parallel threads
    (`aexecute_tool_calls`); the run loops drain it after each tool round."""

    _delegation_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)

    _handoff_tools: List[BaseTool] = field(default_factory=list, init=False, repr=False)
    """The subset of `tools` that wraps team members, kept separate so
    `clone()` can rebuild them bound to the clone."""

    _spawn_tools: List[BaseTool] = field(default_factory=list, init=False, repr=False)

    _subagent_slots: Optional[threading.BoundedSemaphore] = field(default=None, init=False, repr=False)

    _stop_requested: threading.Event = field(default_factory=threading.Event, init=False, repr=False)

    _paused_subagents: Dict[str, _PausedSubagent] = field(default_factory=dict, init=False, repr=False)

    _subagent_approvals: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    _subagent_events: Optional[queue.SimpleQueue] = field(default=None, init=False, repr=False)

    _stream_subagent_events: bool = field(default=False, init=False, repr=False)

    _subagent_run_id: Optional[str] = field(default=None, init=False, repr=False)

    _run_context: Optional[RunContext] = field(default=None, init=False, repr=False)
    """What the current run shares with its tools (`deps`, usage, run id), from its start to its end."""

    output_validators: List[Callable[..., Any]] = field(default_factory=list, kw_only=True)
    """Checks on the final answer: `validator(ctx, output) -> output` (or `validator(output)`).

    Each one receives the answer (the text, or the parsed object with a `response_model`)
    and returns it, rewritten or not. Raising `ModelRetry(message)` refuses the answer and
    sends the message to the model, which answers again. Sync or async. Never run on a turn
    that calls tools. Add one with `@agent.output_validator`."""

    output_retries: int = field(default=1, kw_only=True)
    """How many corrections the output validators may ask for in a run. When the answer is
    still refused after them, the run ends with `finish_reason == "output_invalid"`."""

    on_output_invalid: Optional[Callable[[RunContext, Optional[str]], Any]] = field(default=None, kw_only=True)
    """`on_output_invalid(ctx, last_text) -> str`: the text returned to the user when the
    answer is refused to the end. Without it the response has no content."""

    output_history: Literal["returned", "model"] = field(default=OUTPUT_HISTORY_RETURNED, kw_only=True)
    """Which text of an answer the output validators accepted the conversation history keeps.
    `"returned"`: what the caller is given, as rewritten by the validators (a redaction, a fix).
    `"model"`: what the model wrote, when the validators render it for the user (placeholders
    replaced by values) and the model must keep reading its own form on the next turns. The
    caller receives the validators' result either way. The text of `on_output_invalid` is
    always kept, so the history never shows a refused answer as the one that was given."""

    _tool_retries: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    """Per tool name, the calls that ended with `ModelRetry` since the tool last succeeded in this run."""

    _turn_instructions: Optional[str] = field(default=None, init=False, repr=False)
    """What `dynamic_instructions` returned for the current turn."""

    _offered_tools: Optional[set] = field(default=None, init=False, repr=False)
    """Names of the tools `prepare_tools` offered on the current turn; None when every tool is on offer."""

    durability: Optional[Any] = None
    """Durable execution backend, e.g. `TemporalDurability()`. None: plain in-process runs.
    Last field on purpose: existing positional arguments keep their meaning."""

    def __post_init__(self) -> None:
        if self.id is None:
            self.id = new_id()
        if self.output_history not in (OUTPUT_HISTORY_RETURNED, OUTPUT_HISTORY_MODEL):
            raise ValueError(
                f"`output_history` is {self.output_history!r}: it is "
                f"{OUTPUT_HISTORY_RETURNED!r} (the default) or {OUTPUT_HISTORY_MODEL!r}."
            )
        if self.commands is not None:
            warnings.warn(
                "Agent(commands=...) is deprecated and ignored: slash commands were removed in gwenflow 1.6.0.",
                DeprecationWarning,
                stacklevel=3,
            )
        if self.llm is None:
            self.llm = ChatOpenAI()
        else:
            self.llm = copy.copy(self.llm)
        if self.history is None:
            summarizer = copy.copy(self.summarizer if self.summarizer is not None else self.llm)
            summarizer.tools = []
            summarizer.tool_choice = None
            summarizer.response_format = None
            self.history = ChatSummaryMemoryBuffer(
                max_fraction=DEFAULT_MAX_FRACTION,
                llm=summarizer,
            )
            self._sync_context_window()
        if self.response_model:
            self.llm.response_format = self.response_model
        if self.skills:
            self.tools = list(self.tools) + SkillsToolset(self.skills).get_tools()
            if self.skill_script_tools:
                self.tools = list(self.tools) + self._skill_script_tools()
        if self.max_tool_output_tokens and not any(t.name == READ_TOOL_OUTPUT for t in self.tools):
            self.tools = list(self.tools) + [self._tool_output_reader()]
        if self.memory:
            self.tools = list(self.tools) + self.memory.get_tools()
        if self.team:
            self._handoff_tools = self._build_handoff_tools()
            self.tools = list(self.tools) + self._handoff_tools
        if self.subagents:
            self._check_subagent_limits()
            self._subagent_slots = self._new_subagent_slots()
            self._spawn_tools = self._build_spawn_tools()
            self.tools = list(self.tools) + self._spawn_tools
        if self.tools or self.mcp_servers:
            self.llm.tools = self._llm_tools(self.tools)
            self.llm.tool_choice = self.tool_choice
        else:
            self.llm.tools = None
            self.llm.tool_choice = None
        if self.durability is not None:
            self.durability.bind(self)

    @classmethod
    def from_harness(cls, path: Union[str, Path], **kwargs: Any) -> "Agent":
        """An agent from a harness directory (see `gwenflow.harness`).

        ``kwargs`` are those of `Harness.build_agent`: ``variables``, ``model``, ``llm``,
        ``model_settings`` and any `Agent` argument. To build several agents from the same
        files, load them once with `Harness.load` and call `build_agent` for each.
        """
        from gwenflow.harness import Harness

        return Harness.load(path).build_agent(**kwargs)

    @classmethod
    def from_file(cls, path: Union[str, Path], **kwargs: Any) -> "Agent":
        """An agent from one file: a Pydantic AI agent spec (``agent.yaml``, ``.json``) or a markdown file.

        A markdown file's frontmatter is the definition and its body is its ``instructions``.

        ``kwargs`` are those of `Harness.build_agent` (see `from_harness`).
        """
        from gwenflow.harness import Harness

        return Harness.from_file(path).build_agent(**kwargs)

    def _build_handoff_tools(self) -> List[BaseTool]:
        """Expose each team member as a callable tool the orchestrator can invoke.

        Each handoff runs on a fresh `clone()` of the member: concurrent
        delegations in one turn (parallelized by `aexecute_tool_calls`) never
        share history or per-run state, and every task starts from a clean
        slate. The clone's spend (LLM calls and compaction) is recorded on
        this agent and folded into the current run's usage by the run loops.
        """

        def make_handoff(member: "Agent") -> Callable[[str], str]:
            def _handoff(task: str) -> str:
                """Send a task to a teammate agent and return its final answer.

                Args:
                    task: The full task or question to delegate to the teammate.
                """
                worker = member.clone()
                response = worker.run(task, **self._deps_argument(self._run_deps()))
                self._record_delegation_usage(worker, response)
                return self._delegation_result("handoff", member.name or "agent", response)

            return _handoff

        tools: List[BaseTool] = []
        used_names: set[str] = set()
        for member in self.team or []:
            slug = re.sub(r"\W+", "_", (member.name or "agent").strip().lower()).strip("_") or "agent"
            tool_name = f"ask_{slug}"
            n = 2
            while tool_name in used_names:
                tool_name = f"ask_{slug}_{n}"
                n += 1
            used_names.add(tool_name)

            desc = member.description or f"Delegate a task to the '{member.name or slug}' agent."
            tools.append(Tool(make_handoff(member), name=tool_name, description=desc))
        return tools

    @staticmethod
    def _delegation_result(kind: str, agent_name: str, response: AgentResponse) -> str:
        tracer.set_attributes({DELEGATION_FINISH_REASON: response.finish_reason})
        if response.finish_reason == "max_turns":
            tracer.mark_error(message=f"{agent_name} reached max_turns", error_type="delegation_max_turns")
            return (
                f"[{kind} failed] The '{agent_name}' agent stopped "
                f"after reaching its max_turns limit without a final answer."
            )
        if response.finish_reason == "approval_required":
            tools = ", ".join(r.tool_name for r in response.pending_approvals)
            tracer.mark_error(
                message=f"{agent_name} needs approval to run {tools}", error_type="delegation_approval_required"
            )
            return (
                f"[{kind} failed] The '{agent_name}' agent needs the user's "
                f"approval to run {tools}, which a delegated task cannot ask for."
            )
        if response.finish_reason in CUT_SHORT_REASONS and not response.content and response.parsed is None:
            cause = "output token limit" if response.finish_reason == FINISH_LENGTH else "provider's content filter"
            tracer.mark_error(
                message=f"{agent_name} was stopped by the {cause}", error_type=f"delegation_{response.finish_reason}"
            )
            return f"[{kind} failed] The '{agent_name}' agent was stopped by the {cause} without a final answer."
        if response.finish_reason == FINISH_OUTPUT_INVALID and not response.content:
            tracer.mark_error(
                message=f"{agent_name}'s answer was refused by its output validators",
                error_type="delegation_output_invalid",
            )
            return f"[{kind} failed] The '{agent_name}' agent's answer was refused by its output validation."
        if isinstance(response.parsed, BaseModel):
            return response.parsed.model_dump_json()
        if isinstance(response.parsed, (dict, list)):
            return json.dumps(response.parsed, ensure_ascii=False)
        if response.finish_reason == FINISH_LENGTH:
            return (response.content or "") + (
                f"\n\n[The '{agent_name}' agent's answer was cut off by the output token limit: it is incomplete.]"
            )
        if response.finish_reason == FINISH_CONTENT_FILTER:
            return (response.content or "") + (
                f"\n\n[The '{agent_name}' agent's answer was stopped by the provider's content filter.]"
            )
        return response.content or ""

    def _build_spawn_tools(self) -> List[BaseTool]:
        def spawn_agent(
            description: str,
            prompt: str,
            tools: Optional[List[str]] = None,
            skills: Optional[List[str]] = None,
            model: str = FAST_MODEL,
            output_schema: Optional[Dict[str, Any]] = None,
        ) -> str:
            return self._spawn_subagent(description, prompt, tools or [], skills or [], model, output_schema)

        tool = Tool(spawn_agent, name=SPAWN_AGENT_TOOL, max_retries=1)
        self._describe_spawn_tool(tool, self.tools)
        return [tool]

    def _describe_spawn_tool(self, tool: BaseTool, tools: Optional[List[BaseTool]] = None) -> None:
        with_model = self.subagent_llm is not None
        skill_names = list(dict.fromkeys(s.name for s in self.skills))
        tool.description = spawn_agent_description(with_model, with_skills=bool(skill_names))
        tool.parameters = spawn_agent_parameters(
            [t.name for t in self._delegable_tools(tools)], skill_names, with_model
        )

    def _spawn_subagent(
        self,
        description: str,
        prompt: str,
        tool_names: List[str],
        skill_names: List[str],
        model: str,
        output_schema: Optional[Dict[str, Any]],
    ) -> str:
        call_id = _CURRENT_TOOL_CALL_ID.get()
        paused = self._paused_subagents.pop(call_id, None) if call_id else None
        if paused is not None:
            worker, description, elapsed = paused.worker, paused.description, paused.elapsed
            approvals = {
                r.tool_call_id: self._subagent_approvals[r.tool_call_id]
                for r in paused.requests
                if r.tool_call_id in self._subagent_approvals
            }
            response, elapsed = self._run_subagent(worker, None, approvals, call_id, elapsed)
        else:
            tracer.set_attributes(
                {
                    SUBAGENT_DESCRIPTION: description,
                    SUBAGENT_TOOLS: tool_names,
                    SUBAGENT_SKILLS: skill_names,
                    SUBAGENT_MODEL: model,
                    SUBAGENT_STRUCTURED: output_schema is not None,
                }
            )
            error = self._subagent_request_error(tool_names, skill_names, model, output_schema)
            if error:
                tracer.mark_error(message=error, error_type="invalid_subagent_request")
                return f"[sub-agent failed] {error}"
            available = {t.name: t for t in self._delegable_tools()}
            available_skills = {skill.name: skill for skill in self.skills}
            llm = self.subagent_llm if model == FAST_MODEL and self.subagent_llm is not None else self.llm
            tools = [available[name] for name in dict.fromkeys(tool_names)]
            skills = [available_skills[name] for name in dict.fromkeys(skill_names)]
            worker = self._build_subagent(description, tools, skills, llm, output_schema)
            tracer.set_attributes({SUBAGENT_MODEL_NAME: getattr(llm, "model", None)})
            logger.info(
                f"[Sub-agent] {description} (tools: {', '.join(t.name for t in tools) or 'none'}; "
                f"skills: {', '.join(s.name for s in skills) or 'none'})"
            )
            self._emit_subagent_event(
                AgentEventSubagentStarted(
                    agent_id=self.id,
                    run_id=self._subagent_run_id or "",
                    tool_call_id=call_id,
                    subagent_id=worker.id,
                    description=description,
                    tools=[t.name for t in tools],
                    skills=[s.name for s in skills],
                    model=getattr(llm, "model", None),
                )
            )
            response, elapsed = self._run_subagent(worker, prompt, None, call_id, 0.0)

        if response is None:
            reason = f"The sub-agent did not finish within {self.subagent_timeout:g}s and was stopped."
            tracer.set_attributes({DELEGATION_FINISH_REASON: "timeout"})
            tracer.mark_error(message=reason, error_type="delegation_timeout")
            self._emit_subagent_completed(call_id, worker, description, "timeout", None, elapsed)
            return f"[sub-agent failed] {reason} Do the task yourself, or split it into smaller tasks."
        if response.finish_reason == "approval_required" and call_id:
            requests = [replace(r, subagent_call_id=call_id) for r in response.pending_approvals]
            self._paused_subagents[call_id] = _PausedSubagent(worker, description, requests, elapsed)
            tracer.set_attributes({DELEGATION_FINISH_REASON: "approval_required"})
            raise _SubagentPausedError()
        self._emit_subagent_completed(call_id, worker, description, response.finish_reason, response.usage, elapsed)
        return self._delegation_result("sub-agent", worker.name, response)

    def _run_subagent(
        self,
        worker: "Agent",
        prompt: Optional[str],
        approvals: Optional[ToolApprovals],
        call_id: Optional[str],
        elapsed: float,
    ) -> tuple[Optional[AgentResponse], float]:
        deps = self._deps_argument(self._run_deps())

        def execute() -> AgentResponse:
            if not self._stream_subagent_events:
                return worker.run(prompt, approvals=approvals, **deps)
            response = None
            for item in worker.run_stream(prompt, approvals=approvals, **deps):
                if isinstance(item, AgentResponse):
                    response = item
                elif not worker._stop_requested.is_set():
                    item.metadata["subagent_call_id"] = call_id
                    self._emit_subagent_event(item)
            return response

        def work() -> AgentResponse:
            response = execute()
            self._record_delegation_usage(worker, response)
            return response

        if self._subagent_slots is not None:
            self._subagent_slots.acquire()
        started = time.monotonic()
        if self.subagent_timeout is None:
            try:
                return work(), elapsed + time.monotonic() - started
            finally:
                if self._subagent_slots is not None:
                    self._subagent_slots.release()

        done = threading.Event()
        outcome: Dict[str, Any] = {}

        def target() -> None:
            try:
                outcome["response"] = work()
            except BaseException as e:
                outcome["error"] = e
            finally:
                if self._subagent_slots is not None:
                    self._subagent_slots.release()
                done.set()

        threading.Thread(target=contextvars.copy_context().run, args=(target,), daemon=True).start()
        finished = done.wait(self.subagent_timeout)
        elapsed += time.monotonic() - started
        if not finished:
            worker._stop_requested.set()
            return None, elapsed
        if "error" in outcome:
            raise outcome["error"]
        return outcome["response"], elapsed

    def _emit_subagent_event(self, event: AgentResponseEvent) -> None:
        if self._subagent_events is not None:
            self._subagent_events.put(event)

    def _emit_subagent_completed(
        self,
        call_id: Optional[str],
        worker: "Agent",
        description: str,
        finish_reason: Optional[str],
        usage: Optional[AgentUsage],
        elapsed: float,
    ) -> None:
        self._emit_subagent_event(
            AgentEventSubagentCompleted(
                agent_id=self.id,
                run_id=self._subagent_run_id or "",
                tool_call_id=call_id,
                subagent_id=worker.id,
                description=description,
                finish_reason=finish_reason,
                usage=usage,
                duration_seconds=round(elapsed, 3),
            )
        )

    def _subagent_request_error(
        self,
        tool_names: List[str],
        skill_names: List[str],
        model: str,
        output_schema: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        delegable = [t.name for t in self._delegable_tools()]
        unknown = [name for name in tool_names if name not in delegable]
        if unknown:
            return f"Unknown or non-delegable tools: {', '.join(unknown)}. Delegable tools: {', '.join(delegable) or 'none'}."
        skills = [skill.name for skill in self.skills]
        unknown = [name for name in skill_names if name not in skills]
        if unknown:
            return f"Unknown skills: {', '.join(unknown)}. Available skills: {', '.join(skills) or 'none'}."
        if model not in SUBAGENT_MODELS:
            return f"Unknown model '{model}'. Use one of: {', '.join(SUBAGENT_MODELS)}."
        if output_schema is not None and not (
            isinstance(output_schema, dict) and ("type" in output_schema or "properties" in output_schema)
        ):
            return "output_schema must be a JSON Schema object, with a 'type' or 'properties' key."
        return None

    def _check_subagent_limits(self) -> None:
        value = self.subagent_max_concurrency
        if value is not None and value < 1:
            raise ValueError(f"`subagent_max_concurrency` must be at least 1, or None for no limit (got {value}).")
        if self.subagent_timeout is not None and self.subagent_timeout <= 0:
            raise ValueError(
                f"`subagent_timeout` must be positive, or None for no limit (got {self.subagent_timeout})."
            )

    def _new_subagent_slots(self) -> Optional[threading.BoundedSemaphore]:
        if not self.subagents or self.subagent_max_concurrency is None:
            return None
        return threading.BoundedSemaphore(self.subagent_max_concurrency)

    def _build_subagent(
        self,
        description: str,
        tools: List[BaseTool],
        skills: List[Skill],
        llm: ChatBase,
        output_schema: Optional[Dict[str, Any]] = None,
    ) -> "Agent":
        llm = copy.copy(llm)
        llm.tools = None
        llm.tool_choice = None
        llm.response_format = None
        label = " ".join(description.split())[:SUBAGENT_NAME_MAX_CHARS]
        return Agent(
            name=f"{SUBAGENT_NAME}: {label}" if label else SUBAGENT_NAME,
            instructions=list(SUBAGENT_INSTRUCTIONS),
            llm=llm,
            tools=tools,
            skills=skills,
            skill_script_tools=self.skill_script_tools,
            response_model=output_schema,
            max_turns=self.subagent_max_turns,
            max_tool_output_tokens=self.max_tool_output_tokens,
            pricing=self.pricing,
        )

    def _delegable_tools(self, tools: Optional[List[BaseTool]] = None) -> List[BaseTool]:
        excluded = {SPAWN_AGENT_TOOL, READ_TOOL_OUTPUT}
        if self.skills:
            excluded |= {t.name for t in SkillsToolset(self.skills).get_tools()}
        if self.memory:
            excluded |= {t.name for t in self.memory.get_tools()}
        delegation_ids = {id(t) for t in self._handoff_tools + self._spawn_tools}
        if tools is None:
            tools = self.get_all_tools()
        return [t for t in tools if t.name not in excluded and id(t) not in delegation_ids]

    def _skill_script_tools(self) -> List[BaseTool]:
        """Tools defined in the skills' `scripts/` files, deduplicated by name.

        A user passing `tools=sd.get_tools()` explicitly keeps working
        without duplicates.
        """
        known = {t.name for t in self.tools}
        tools: List[BaseTool] = []
        for skill in self.skills:
            for tool in skill.get_tools():
                if tool.name in known:
                    continue
                known.add(tool.name)
                tools.append(tool)
        return tools

    def clone(self) -> "Agent":
        """A new agent with this agent's configuration and a fresh, empty history.

        Configuration (prompts, tools, skills, team, retriever, pricing) is
        shared by reference; per-run mutable state is not: the clone gets its
        own history, its own llm copy (the run loop may downgrade
        `tool_choice` on it), fresh usage counters, and — when it has a team —
        handoff tools rebound to the clone so nested delegation spend is
        recorded on the right instance. Used by handoffs; also handy to run
        the same agent concurrently by hand.
        """
        worker = copy.copy(self)
        worker.id = new_id()
        worker.llm = copy.copy(self.llm)
        worker.history = self._fresh_history()
        worker.total_usage = AgentUsage()
        worker.delegation_usage = AgentUsage()
        worker._pending_delegation_usage = AgentUsage()
        worker._delegation_lock = threading.Lock()
        worker._stop_requested = threading.Event()
        if self.team or self.subagents:
            delegation_ids = {id(t) for t in self._handoff_tools + self._spawn_tools}
            base_tools = [t for t in self.tools if id(t) not in delegation_ids]
            worker._handoff_tools = worker._build_handoff_tools() if self.team else []
            worker._spawn_tools = []
            worker.tools = base_tools + worker._handoff_tools
            worker._subagent_slots = worker._new_subagent_slots()
            worker._paused_subagents = {}
            worker._subagent_approvals = {}
            worker._subagent_events = None
            worker._spawn_tools = worker._build_spawn_tools() if self.subagents else []
            worker.tools = worker.tools + worker._spawn_tools
            worker.llm.tools = list(worker.tools)
        if self.mcp_servers:
            worker.llm.tools = worker._llm_tools(worker.tools)
        return worker

    def _fresh_history(self) -> ChatMemoryBuffer:
        """A new, empty buffer with the same configuration as `self.history`."""
        kwargs: Dict[str, Any] = {
            "token_limit": self.history.token_limit,
            "max_fraction": self.history.max_fraction,
            "context_window": self.history.context_window,
            "context_window_resolved": self.history.context_window_resolved,
            "tokenizer_fn": self.history.tokenizer_fn,
        }
        summarizer = getattr(self.history, "llm", None)
        if summarizer is not None:
            kwargs["llm"] = summarizer
        return type(self.history)(**kwargs)

    def _record_delegation_usage(self, worker: "Agent", response: AgentResponse) -> None:
        """Fold a finished handoff's spend into this agent's accounting.

        Thread-safe: handoffs may run in parallel threads. The pending bucket
        is drained into the current run's usage after each tool round; the
        cumulative `delegation_usage` keeps the breakdown.
        """
        usage = AgentUsage()
        usage.add(response.usage)  # the worker's compaction spend is already inside
        with self._delegation_lock:
            self._pending_delegation_usage.add(usage)
            self.delegation_usage.add(usage)

    def _fold_delegation_usage(self, agent_response: AgentResponse) -> None:
        drained = self._drain_delegation_usage()
        agent_response.usage.add(drained)
        agent_response.delegation_usage.add(drained)

    def _open_run_context(self, agent_response: AgentResponse) -> None:
        """Complete the context the entry point opened with the run's `deps`."""
        self._offered_tools = None  # the calls a run resumes were offered by the run that paused
        self._turn_instructions = None
        self._tool_retries = {}
        self._run_context = RunContext(deps=self._run_deps(), usage=agent_response.usage, run_id=agent_response.run_id)

    @staticmethod
    def _deps_argument(deps: Any) -> Dict[str, Any]:
        """`deps` as a keyword argument of another agent's run, left out when the run has none."""
        return {} if deps is None else {"deps": deps}

    def _run_deps(self) -> Any:
        """The `deps` of the current run, which a teammate or a sub-agent it starts receives too."""
        return self._run_context.deps if self._run_context is not None else None

    def _tool_context(self, tool_call: ToolCall) -> RunContext:
        """The context of one tool call: the run's, with the history as it is now."""
        context = self._run_context or RunContext()
        return replace(
            context,
            messages=list(self.history.messages),
            tool_name=tool_call.name,
            tool_call_id=tool_call.id,
            retry=self._tool_retries.get(tool_call.name, 0),
        )

    def _tool_definitions(self, catalog: List[BaseTool]) -> List[ToolDefinition]:
        """What `prepare_tools` is given: a fresh description of each tool, with nothing of the tool itself."""
        return [
            ToolDefinition(name=tool.name, description=tool.description, parameters=copy.deepcopy(tool.parameters))
            for tool in catalog
        ]

    def _turn_tools(self, offered: Any, catalog: List[BaseTool]) -> None:
        """Put on the wire the tools `prepare_tools` returned for this turn."""
        if not isinstance(offered, (list, tuple)) or not all(isinstance(d, ToolDefinition) for d in offered):
            got = type(offered).__name__
            if isinstance(offered, (list, tuple)):
                got = f"a list with {sorted({type(d).__name__ for d in offered if not isinstance(d, ToolDefinition)})}"
            raise TypeError(
                "`prepare_tools` must return the list of the tools to offer, as the `ToolDefinition` objects "
                f"it was given (an empty list offers none), got {got}."
            )
        by_name: Dict[str, BaseTool] = {}
        for tool in catalog:
            by_name.setdefault(tool.name, tool)
        foreign = [definition.name for definition in offered if definition.name not in by_name]
        if foreign:
            raise ValueError(
                f"`prepare_tools` returned tools it was not given: {foreign}. "
                "It can filter, reorder and describe the agent's tools, not add or rename one."
            )
        chosen: Dict[str, ToolDefinition] = {}
        for definition in offered:
            chosen.setdefault(definition.name, definition)
        tools = [self._described(by_name[name], definition) for name, definition in chosen.items()]
        self._offered_tools = set(chosen)
        if catalog and self.response_model is not None:
            # As in `_llm_tools`, and also when no tool is offered: the turn is
            # configured for an agent that has tools (see `_configure_llm_for_turn`).
            tools.append(self._final_result_tool())
        self.llm.tools = tools or None
        self.history.reserved_tokens = self._tools_token_count()

    @staticmethod
    def _described(tool: BaseTool, definition: ToolDefinition) -> BaseTool:
        """What goes on the wire for `tool` on this turn: the tool, or a copy that carries a changed definition.

        The agent's tool is never changed: the copy lives for one model request,
        and the call the model makes is run by the agent's own tool.
        """
        if definition.description == tool.description and definition.parameters == tool.parameters:
            return tool
        described = copy.copy(tool)
        described.description = definition.description
        described.parameters = definition.parameters
        described.function_schema = {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": definition.description or "",
                "parameters": definition.parameters,
            },
        }
        described._turn_definition = True  # read by the durable model proxy, to send it with the request
        return described

    def _turn_context(self) -> RunContext:
        """The context of the run before a model request, with the history as it is now."""
        return replace(self._run_context or RunContext(), messages=list(self.history.messages))

    def _offer_tools(self) -> None:
        """Ask `prepare_tools` which tools this turn offers. Nothing changes without it."""
        if self.prepare_tools is None:
            return
        catalog = self.get_all_tools()
        offered = self.prepare_tools(self._turn_context(), self._tool_definitions(catalog))
        if inspect.isawaitable(offered):
            if _in_event_loop():
                if inspect.iscoroutine(offered):
                    offered.close()
                raise RuntimeError(
                    "An event loop is running: an agent with an async `prepare_tools` runs with "
                    "`await agent.arun(...)` or `agent.arun_stream(...)`."
                )

            async def resolve(awaitable: Any = offered) -> Any:
                return await awaitable

            offered = asyncio.run(resolve())
        self._turn_tools(offered, catalog)

    async def _aoffer_tools(self) -> None:
        """Async twin of `_offer_tools`: an async `prepare_tools` is awaited on the caller's loop."""
        if self.prepare_tools is None:
            return
        catalog = await self.aget_all_tools()
        offered = self.prepare_tools(self._turn_context(), self._tool_definitions(catalog))
        if inspect.isawaitable(offered):
            offered = await offered
        self._turn_tools(offered, catalog)

    def _set_turn_instructions(self, text: Any) -> None:
        if text is not None and not isinstance(text, str):
            raise TypeError(f"`dynamic_instructions` must return a text or None, got {type(text).__name__}.")
        self._turn_instructions = (text or "").strip() or None

    def _prepare_instructions(self) -> None:
        """Ask `dynamic_instructions` for the instructions of this turn. Nothing changes without it."""
        if self.dynamic_instructions is None:
            return
        text = self.dynamic_instructions(self._turn_context())
        if inspect.isawaitable(text):
            if _in_event_loop():
                if inspect.iscoroutine(text):
                    text.close()
                raise RuntimeError(
                    "An event loop is running: an agent with an async `dynamic_instructions` runs with "
                    "`await agent.arun(...)` or `agent.arun_stream(...)`."
                )

            async def resolve(awaitable: Any = text) -> Any:
                return await awaitable

            text = asyncio.run(resolve())
        self._set_turn_instructions(text)

    async def _aprepare_instructions(self) -> None:
        """Async twin of `_prepare_instructions`."""
        if self.dynamic_instructions is None:
            return
        text = self.dynamic_instructions(self._turn_context())
        if inspect.isawaitable(text):
            text = await text
        self._set_turn_instructions(text)

    def _hidden(self, tool_name: str) -> bool:
        """Whether `prepare_tools` left this tool out of the current turn."""
        return self._offered_tools is not None and tool_name not in self._offered_tools

    def _close_run(self, llm_tools: Any) -> None:
        """Leave the agent as the run found it: no run context, every tool on offer."""
        self._run_context = None
        if self.prepare_tools is not None:
            self.llm.tools = llm_tools
        self._offered_tools = None

    def _finish_run(self, agent_response: AgentResponse, finish_reason: str) -> None:
        agent_response.finish_reason = finish_reason
        drain = getattr(self.history, "drain_usage", None)
        if drain is not None:
            agent_response.usage.add(drain())
        self.total_usage.add(agent_response.usage)

    def _interrupt_run(self, agent_response: AgentResponse) -> None:
        if agent_response.finish_reason is not None:
            return
        if self.team or self.subagents:
            self._fold_delegation_usage(agent_response)
        self._finish_run(agent_response, "interrupted")
        tracer.record_agent_result(agent_response)

    def _drain_delegation_usage(self) -> AgentUsage:
        """Take and reset the delegation usage accumulated by handoffs."""
        with self._delegation_lock:
            drained = self._pending_delegation_usage
            self._pending_delegation_usage = AgentUsage()
        return drained

    def tool(
        self,
        func: Optional[Callable] = None,
        *,
        requires_approval: bool = False,
        typed_schema: Optional[bool] = None,
        validate_arguments: Optional[bool] = None,
    ) -> Callable:
        """Decorator that registers a function as a tool on this agent instance.

        Use it bare (`@agent.tool`) or with options (`@agent.tool(requires_approval=True)`).
        `typed_schema` is the one of `Tool`; left out, it is the agent's `typed_tool_schemas`.
        `validate_arguments` likewise; left out, it is the agent's `validate_tool_arguments`.
        A tool that validates its arguments has a typed schema: `typed_schema=False` on a
        tool that validates is refused.
        """
        typed = (self.typed_tool_schemas or None) if typed_schema is None else typed_schema
        validate = self.validate_tool_arguments if validate_arguments is None else validate_arguments

        def register(func: Callable) -> Callable:
            self.tools = list(self.tools) + [
                Tool(func, requires_approval=requires_approval, typed_schema=typed, validate_arguments=validate)
            ]
            self.llm.tools = self._llm_tools(self.tools)
            self.llm.tool_choice = self.tool_choice
            return func

        if func is None:
            return register
        return register(func)

    def _record_answer(self, message: Message, answer: str, refused: bool) -> None:
        """Put in the history the text of a final answer the output validators judged.

        `message` is the assistant message of the turn, already in the history
        with the text the model wrote. An accepted answer replaces it unless
        `output_history` is `"model"`; the text given for a refused answer
        always does.
        """
        if refused or self.output_history == OUTPUT_HISTORY_RETURNED:
            message.content = answer

    def output_validator(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """Decorator that registers a check on the final answer (see `output_validators`)."""
        self.output_validators = list(self.output_validators) + [func]
        return func

    @staticmethod
    def _output_call(function: Callable[..., Any], context: RunContext, output: Any) -> Any:
        """Call a validator or `on_output_invalid`, with the context when it takes one.

        It takes one when its first parameter is annotated `RunContext`, or when it
        has two parameters (`lambda ctx, text: ...`).
        """
        takes_context = context_parameter(function) is not None
        if not takes_context:
            try:
                parameters = inspect.signature(function).parameters.values()
            except (TypeError, ValueError):
                parameters = []
            positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            takes_context = len([p for p in parameters if p.kind in positional and p.default is p.empty]) >= 2
        return function(context, output) if takes_context else function(output)

    @staticmethod
    def _resolve_sync(value: Any, what: str) -> Any:
        """The result of an output hook in a synchronous run."""
        if not inspect.isawaitable(value):
            return value
        if _in_event_loop():
            if inspect.iscoroutine(value):
                value.close()
            raise RuntimeError(
                f"An event loop is running: an agent with an async {what} runs with "
                "`await agent.arun(...)` or `agent.arun_stream(...)`."
            )

        async def resolve() -> Any:
            return await value

        return asyncio.run(resolve())

    def _output_checks(
        self, content: Optional[str], parsed: Any, valid: bool, retries_used: int, context: Optional[RunContext] = None
    ):
        """The steps of judging a final answer, shared by the sync and async paths.

        A generator: it yields each call whose result may have to be awaited,
        is sent the result back, and returns the `_OutputVerdict`. `context`
        is given when the answer is judged away from the run (in an activity).
        """
        context = replace(context or self._turn_context(), retry=retries_used)
        structured = self.response_model is not None
        correction = None
        if not valid:
            # The answer still does not match `response_model`: nothing to give the validators.
            correction = "The answer does not match the expected schema."
            retries_used = self.output_retries  # the schema retries are already spent
        else:
            output = parsed if structured else content
            try:
                for validator in self.output_validators:
                    output = yield (self._output_call, validator, context, output)
            except ModelRetry as retry:
                correction = retry.message
        if correction is None:
            if structured:
                if output is not parsed:
                    content = self._structured_text(output)
                return _OutputVerdict(content=content, parsed=output)
            if output is not None and not isinstance(output, str):
                raise TypeError(f"An output validator of a text answer must return text, got {type(output).__name__}.")
            return _OutputVerdict(content=output, parsed=output)
        if retries_used < self.output_retries:
            return _OutputVerdict(correction=correction)
        logger.warning(f"Final answer refused by the output validators after {retries_used} correction(s).")
        fallback = None
        if self.on_output_invalid is not None:
            fallback = yield (self._output_call, self.on_output_invalid, context, content)
        return _OutputVerdict(content=fallback, refused=True)

    @staticmethod
    def _structured_text(output: Any) -> Optional[str]:
        if isinstance(output, BaseModel):
            return output.model_dump_json()
        return None if output is None else json.dumps(output, ensure_ascii=False, default=str)

    def _judge_output(
        self, content: Optional[str], parsed: Any, valid: bool, retries_used: int, context: Optional[RunContext] = None
    ) -> _OutputVerdict:
        """Run the output validators on a final answer (synchronous runs)."""
        steps = self._output_checks(content, parsed, valid, retries_used, context)
        try:
            call = next(steps)
            while True:
                function, *args = call
                try:
                    result = self._resolve_sync(function(*args), "output validator")
                except ModelRetry as retry:
                    call = steps.throw(retry)
                else:
                    call = steps.send(result)
        except StopIteration as done:
            return done.value

    async def _ajudge_output(
        self, content: Optional[str], parsed: Any, valid: bool, retries_used: int
    ) -> _OutputVerdict:
        """Async twin of `_judge_output`: async validators are awaited on the caller's loop."""
        if in_workflow() and self.durability is not None:
            # Validators read the state of the conversation, often from a store: they run
            # in an activity, never in workflow code, which is replayed and cannot do I/O.
            return _OutputVerdict(
                **await self.durability.judge_output(self, content, parsed, valid, retries_used, self._turn_context())
            )
        steps = self._output_checks(content, parsed, valid, retries_used)
        try:
            call = next(steps)
            while True:
                function, *args = call
                try:
                    result = function(*args)
                    if inspect.isawaitable(result):
                        result = await result
                except ModelRetry as retry:
                    call = steps.throw(retry)
                else:
                    call = steps.send(result)
        except StopIteration as done:
            return done.value

    def _content_event(self, agent_response: AgentResponse, content: str) -> AgentEventContent:
        """Record text that was held back while the output validators had not judged it."""
        event = AgentEventContent(agent_id=self.id, run_id=agent_response.run_id, content=content)
        agent_response.events.append(event)
        return event

    def _format_context(self, context: Optional[Union[str, Dict[str, str]]]) -> str:
        text = ""
        if isinstance(context, str):
            text = f"<context>\n{context}\n</context>\n\n"
        elif isinstance(context, dict):
            for key in context.keys():
                text += f"<{key}>\n"
                text += context.get(key) + "\n"
                text += f"</{key}>\n\n"
        return text

    def _parse_tool_args(self, tool_call: ToolCall) -> Dict[str, Any]:
        """Best-effort parse of tool-call arguments for event payloads.

        Malformed JSON emitted by the model must not crash the run: the
        failure is surfaced to the model by `run_tool` itself, so here we
        degrade to a raw payload instead of raising.
        """
        args = tool_call.arguments
        if isinstance(args, dict):
            return args
        if not (isinstance(args, str) and args.strip()):
            return {}
        try:
            parsed = json.loads(args)
        except (json.JSONDecodeError, TypeError):
            return {"raw": args}
        return parsed if isinstance(parsed, dict) else {"raw": args}

    def _configure_llm_for_turn(self, structured: bool) -> None:
        """Decide whether this turn asks the provider for native structured output.

        Sending `response_format` (JSON schema) *and* `tools` in the same request
        works with OpenAI, but many OpenAI-compatible servers (vLLM, DeepSeek,
        Scaleway, Ollama...) apply the JSON grammar from the first token, which
        makes a tool call impossible: the model answers in JSON right away and
        hallucinates the data it should have fetched with its tools.

        So, when the agent has tools, `response_format` is withheld while tools
        are on offer. The schema is exposed as the `final_result` tool instead
        (see `FinalResultTool`) and is also in the system prompt, so the final
        answer normally arrives as a `final_result` call or as valid JSON
        text. If a text answer fails validation, the retry turn
        (`structured=True`) forces a `final_result` call through a named
        `tool_choice`: on vLLM/Ollama-style servers a forced tool call is
        honoured more reliably than a `response_format` grammar, and the
        arguments go through the same validation. `response_format` is never
        sent together with tools.

        Without tools the behaviour is unchanged: native structured output on
        every turn.
        """
        if self.response_model is None:
            return
        if not self.get_all_tools():
            self.llm.response_format = self.response_model
            return
        if structured:
            self.llm.response_format = None
            self.llm.tool_choice = {"type": "function", "function": {"name": FINAL_RESULT_TOOL}}
        else:
            self.llm.response_format = None
            self.llm.tool_choice = self.tool_choice

    def _final_result_tool(self) -> FinalResultTool:
        if isinstance(self.response_model, type) and issubclass(self.response_model, BaseModel):
            schema = self.response_model.model_json_schema()
        else:
            schema = dict(self.response_model)
        return FinalResultTool(parameters=schema)

    def _llm_tools(self, tools: Optional[List[BaseTool]] = None) -> List[BaseTool]:
        """Tools to put on the wire.

        The agent's own tools, plus `final_result` when a `response_model`
        has to coexist with them (see `FinalResultTool`). Without `tools`,
        the whole catalog is used, MCP tools included.
        """
        if tools is None:
            tools = self.get_all_tools()
        if tools and self.response_model is not None:
            tools = tools + [self._final_result_tool()]
        return tools

    def _answer_from_tool_calls(self, tool_calls: List[ToolCall], cut_short: Optional[str] = None) -> Optional[str]:
        """Return the final JSON answer when the turn's tool call *is* the answer.

        Two cases qualify, both only with a `response_model`:

        - a call to `final_result` (the schema exposed as a tool);
        - a call to a tool that does not exist whose arguments validate
          against the schema: Qwen, Llama and friends sometimes "call" the
          schema by its own title (`Answer({...})`) instead of `final_result`.

        Like pydantic-ai, a valid final result ends the run even if the same
        turn carries other tool calls: those are not executed. Invalid
        arguments return None so that `run_tool` can feed the validation
        error back to the model as the tool result.

        A call the turn's end cut (`cut_short`, see `_cut_tool_calls`) is never
        the answer, even when what was written of it validates.

        Returns the canonical JSON text to record as the assistant's final
        content, or None when the turn is a normal tool turn.
        """
        if self.response_model is None or not tool_calls:
            return None
        known = {t.name for t in self.get_all_tools()}
        cut_ids = {id(t) for t in _cut_tool_calls(tool_calls)} if cut_short else set()
        for tool_call in tool_calls:
            if tool_call.name in known or id(tool_call) in cut_ids:
                continue
            args = self._parse_tool_args(tool_call)
            if "raw" in args and len(args) == 1:
                continue
            is_valid, parsed, _ = self._validate_final_response(args)
            if not is_valid:
                continue
            skipped = [t.name for t in tool_calls if t is not tool_call]
            if skipped:
                logger.warning(f"Final result received: tool calls {skipped} not executed")
            if tool_call.name != FINAL_RESULT_TOOL:
                logger.debug(f"Tool call '{tool_call.name}' matches the response schema: treated as the final answer")
            if isinstance(parsed, BaseModel):
                return parsed.model_dump_json()
            return json.dumps(parsed)
        return None

    def _absorb_answer_tool_call(self, response: ModelResponse, cut_short: Optional[str] = None) -> bool:
        """Rewrite in place a response whose tool call is really the final answer.

        See `_answer_from_tool_calls`. The tool calls are replaced by a text
        part so that the history records a plain assistant message (no
        orphan tool call waiting for a tool result) and the normal
        validation path runs. Returns whether the response was rewritten.
        """
        answer = self._answer_from_tool_calls(response.tool_calls, cut_short)
        if answer is None:
            return False
        response.parts = [p for p in response.parts if not isinstance(p, ToolCall)] + [TextContent(content=answer)]
        return True

    def _validate_final_response(
        self, content_to_parse: str | Dict[str, Any] | List[Any] | None
    ) -> tuple[bool, Any, Optional[str]]:
        """Validate the final content against `response_model`.

        Single code path shared by run/arun/run_stream/arun_stream. Pydantic
        models are validated; plain dict schemas are parsed to JSON (fenced
        JSON accepted via `extract_json_str`) without schema validation; no
        `response_model` means passthrough.
        """
        if self.response_model is None:
            return True, content_to_parse, None

        is_pydantic_model = isinstance(self.response_model, type) and issubclass(self.response_model, BaseModel)

        try:
            if isinstance(content_to_parse, str):
                content_to_parse = json.loads(extract_json_str(content_to_parse))
            if is_pydantic_model:
                return True, self.response_model.model_validate(content_to_parse), None
            return True, content_to_parse, None
        except (ValidationError, json.JSONDecodeError, TypeError, ValueError) as e:
            error_msg = (
                f"Your final response failed validation against the required schema. "
                f"Error details:\n{str(e)}\n"
                f"Please correct the errors and return ONLY the valid JSON."
            )
            return False, None, error_msg

    def _tools_token_count(self) -> int:
        """Tokens the tool schemas cost on the wire.

        Every provider sends the same three fields per tool (name, description,
        JSON-schema parameters), so a single neutral estimate covers them all.
        These tokens never appear in the message list, so the memory buffer has
        to be told to reserve them — a large MCP server can otherwise eat the
        whole context margin without the buffer noticing.
        """
        tools = self.llm.tools or []
        tokenizer_fn = self.history.tokenizer_fn
        total = 0
        for tool in tools:
            schema = {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.parameters,
            }
            total += tokenizer_fn(json.dumps(schema, default=str))
        return total

    def _prepare_history(
        self,
        task: str,
        context: Optional[Union[str, Dict[str, str]]] = None,
    ) -> None:
        """Refresh the parts of the memory budget that are settled per run.

        The system prompt and the tool schemas sent alongside every request.
        """
        self._base_system_prompt = self.get_system_prompt(task=task, context=context)
        self.history.system_prompt = self._base_system_prompt
        for tool in self._spawn_tools:
            self._describe_spawn_tool(tool)
        self.history.reserved_tokens = self._tools_token_count()
        self._sync_context_window()

    _base_system_prompt: str = field(default="", init=False, repr=False)

    def _limit_warning(self, usage: ContextUsage, turns_left: int) -> Optional[str]:
        """The context notice for this request, or None when nothing is close."""
        if not self.warn_near_limits:
            return None
        lines: list[str] = []
        budget_fraction = usage.used_tokens / usage.limit_tokens if usage.limit_tokens else 0.0
        if budget_fraction >= 1.0:
            lines.append(
                f"[CRITICAL] The context budget is exhausted ({usage.fraction:.0%} of the window): older messages "
                "are being compacted. Conclude: give your final answer now."
            )
        elif budget_fraction >= self.warning_threshold:
            lines.append(
                f"[URGENT] {usage.fraction:.0%} of the context window is used; older messages will be compacted "
                "soon. Wrap up the task and give your final answer."
            )
        if self.max_turns:
            if turns_left <= self.critical_remaining_turns:
                lines.append(
                    f"[CRITICAL] {turns_left} turn(s) left before the run stops without an answer. "
                    "Give your final answer now."
                )
            elif 1 - turns_left / self.max_turns >= self.warning_threshold:
                lines.append(f"[URGENT] {turns_left} of {self.max_turns} turns left. Wrap up and answer.")
        if not lines:
            return None
        return "## Context notice\n\n" + "\n".join(lines)

    def _before_request(self, turns_left: int) -> None:
        """Per-request bookkeeping: window sync, usage report, limit notice."""
        if self.durability is not None and in_workflow():
            self.durability.before_model_request(self)
        self._sync_context_window()
        usage = self.history.context_usage()
        if self.on_context_usage is not None:
            self.on_context_usage(usage)
        warning = self._limit_warning(usage, turns_left)
        if self.dynamic_instructions is not None:
            # The prompt of the run, never the one of the previous turn: its instructions are not kept.
            base = self._base_system_prompt or ""
            if self._turn_instructions:
                base = f"{base}\n\n{self._turn_instructions}".strip()
        else:
            base = self._base_system_prompt or self.history.system_prompt or ""
        self.history.system_prompt = f"{base}\n\n{warning}".strip() if warning else base

    def _pin_task(self, messages: List[Message]) -> None:
        """Pin the task of this run so that no compaction removes it.

        The pin of the previous run's task is released: the first user message
        of the history is protected on its own, and the running summary
        covers the rest.
        """
        for message in self.history.messages:
            if message.extra.get("pinned_by") == "agent":
                message.extra.pop(PINNED_KEY, None)
                message.extra.pop("pinned_by", None)
        for message in reversed(messages):
            if message.role == "user":
                pin(message).extra["pinned_by"] = "agent"
                break

    def _sync_context_window(self) -> None:
        """Tell the history the context window of the LLM about to be called.

        Resolved on every request, so replacing `agent.llm` moves the budget.
        An LLM without `context_window_info` (a stub) is read through
        `get_context_size()`, which is `CONTEXT_SAFETY_RATIO` of its window.
        """
        info = None
        info_fn = getattr(self.llm, "context_window_info", None)
        if callable(info_fn):
            info = info_fn()
        if isinstance(info, ContextWindowInfo):
            window, resolved = info.tokens, info.resolved
        else:
            fraction = self.history.max_fraction or CONTEXT_SAFETY_RATIO
            window, resolved = math.ceil(self.llm.get_context_size() / fraction), True
        self.history.context_window = window
        self.history.context_window_resolved = resolved

    def context_usage(self) -> ContextUsage:
        """Size of the next request against the model's window (see `ContextUsage`)."""
        self._sync_context_window()
        return self.history.context_usage()

    def get_system_prompt(
        self,
        task: str,
        context: Optional[Union[str, Dict[str, str]]] = None,
    ) -> str:
        """Get the system prompt for the agent."""
        if self.system_prompt:
            return self.system_prompt.strip()

        system_prompt_parts = []

        if self.instructions:
            instructions = "## Instructions:\n\n"
            if isinstance(self.instructions, str):
                instructions += self.instructions.strip()
            elif isinstance(self.instructions, list):
                instructions += "\n".join([f"- {i}" for i in self.instructions])
            system_prompt_parts.append(instructions)

        if self.skills:
            skills = "## Skills:\n\n"
            skills += SkillsToolset(self.skills).get_instructions()
            system_prompt_parts.append(skills)

        if self.response_model:
            if isinstance(self.response_model, type) and issubclass(self.response_model, BaseModel):
                schema_str = json.dumps(self.response_model.model_json_schema(), indent=4)
            else:
                schema_str = json.dumps(self.response_model, indent=4)
            prompt_schema = PROMPT_JSON_SCHEMA.format(json_schema=schema_str).strip()
            system_prompt_parts.append(prompt_schema)

        if self.memory:
            system_prompt_parts.append("## Memory:\n\n" + self.memory.get_instructions())

        if self.retriever:
            references = self.retriever.search(query=task)
            if len(references) > 0:
                references = [r.content for r in references]
                prompt_references = PROMPT_KNOWLEDGE.format(references="\n\n".join(references)).strip()
                system_prompt_parts.append(prompt_references)

        if context is not None:
            prompt_context = PROMPT_CONTEXT.format(context=self._format_context(context)).strip()
            system_prompt_parts.append(prompt_context)

        return "\n\n".join(system_prompt_parts).strip()

    def _reasoning_instructions(self) -> List[str]:
        """Instructions for the planning sub-agent used by `reason()`.

        The planner gets NO executable tools: with a team, calling a handoff
        during planning would trigger a real delegation (side effects) before
        the plan even exists. It receives the tool list as text instead, so
        the plan can still reference the capabilities available.
        """
        instructions = [
            "You are a meticulous and thoughtful assistant that solves a problem by thinking through it step-by-step.",
            "Carefully analyze the task by spelling it out loud.",
            "Then break down the problem by thinking through it step by step and develop multiple strategies to solve the problem.",
            "Your task is to provide a step-by-step plan, not to solve the problem yourself.",
        ]
        tools = self.get_all_tools()
        if tools:
            described = []
            for tool in tools:
                first_line = (tool.description or "").strip().split("\n")[0]
                described.append(f"{tool.name}: {first_line}" if first_line else tool.name)
            instructions.append(
                "The agent executing your plan has access to the following tools; reference them in the plan "
                "but do not try to call them yourself: " + "; ".join(described)
            )
        return instructions

    def reason(
        self,
        input: Union[str, List[Message], List[Dict[str, str]]],
    ) -> AgentResponse:
        if self.reasoning_model is None:
            return None

        logger.debug("Reasoning...")

        reasoning_agent = Agent(
            name="ReasoningAgent",
            instructions=self._reasoning_instructions(),
            llm=self.reasoning_model,
        )

        response = reasoning_agent.run(input)

        plan = (response.content or "").strip()
        if not plan:
            return None

        self.history.add_message(
            Message(
                role="assistant",
                content=f"I have worked through this problem in-depth and my reasoning is summarized below.\n\n{plan}",
            )
        )

        logger.debug("Thought:\n" + plan)

        return response

    async def areason(
        self,
        input: Union[str, List[Message], List[Dict[str, str]]],
    ) -> AgentResponse:
        if self.reasoning_model is None:
            return None

        logger.debug("Reasoning...")

        reasoning_agent = Agent(
            name="ReasoningAgent",
            instructions=self._reasoning_instructions(),
            llm=self.reasoning_model,
        )
        if in_workflow() and self.durability is not None:
            # `reasoning_model` is this run's activity proxy: the step runs as an activity.
            self.durability.adopt(reasoning_agent)

        response = await reasoning_agent.arun(input)

        plan = (response.content or "").strip()
        if not plan:
            return None

        self.history.add_message(
            Message(
                role="assistant",
                content=f"I have worked through this problem in-depth and my reasoning is summarized below.\n\n{plan}",
            )
        )

        logger.debug("Thought:\n" + plan)

        return response

    def get_all_tools(self) -> list[BaseTool]:
        """All agent tools, including MCP tools and function tools."""
        current = _RUN_TOOLS.get()
        if current is not None and current[0] is self:
            return list(current[1])
        tools = list(self.tools)
        if in_sandbox():
            return tools
        if any(hasattr(server, "aget_tools") for server in self.mcp_servers) and _in_event_loop():
            # `server.get_tools()` would say to await the server: the caller holds an agent.
            raise RuntimeError(
                "An event loop is running: an agent with MCP servers runs with "
                "`await agent.arun(...)` or `agent.arun_stream(...)`."
            )
        for server in self.mcp_servers:
            tools += server.get_tools()
        _warn_same_name_tools(tools)
        return tools

    async def aget_all_tools(self) -> list[BaseTool]:
        """Discover MCP tools on the caller's event loop."""
        current = _RUN_TOOLS.get()
        if current is not None and current[0] is self:
            return list(current[1])
        tools = list(self.tools)
        if in_sandbox():
            return tools
        for server in self.mcp_servers:
            discover = getattr(server, "aget_tools", None)
            if discover is None:
                tools.extend(await asyncio.to_thread(server.get_tools))
            else:
                tools.extend(await discover())
        _warn_same_name_tools(tools)
        return tools

    async def _open_mcp_sessions(self) -> List[tuple[Any, Any]]:
        """One session per MCP server for an async run: its discovery and its tool calls share it.

        Without it every operation opens its own connection (a handshake and a
        listing per tool call, a new process for a stdio server). A server
        that cannot be reached fails the run, with an error that names it.
        """
        sessions: List[tuple[Any, Any]] = []
        if in_sandbox():
            return sessions
        try:
            for server in self.mcp_servers:
                open_session = getattr(server, "open_session", None)
                if open_session is not None:
                    sessions.append((server, await open_session()))
        except BaseException:
            await self._close_mcp_sessions(sessions)
            raise
        return sessions

    @staticmethod
    async def _close_mcp_sessions(sessions: List[tuple[Any, Any]]) -> None:
        await asyncio.gather(*(session.close() for _, session in sessions), return_exceptions=True)

    @staticmethod
    @contextmanager
    def _mcp_sessions_bound(sessions: List[tuple[Any, Any]]) -> Iterator[None]:
        with ExitStack() as stack:
            for server, session in sessions:
                stack.enter_context(server.bind_session(session))
            yield

    def _run_tool_scope(self, tools: Optional[list[BaseTool]], sessions: Optional[List[tuple[Any, Any]]] = None):
        """Bind one catalog, and the run's MCP sessions, while the run executes or advances a stream."""
        if tools is None:
            return nullcontext
        llm_tools = self._llm_tools(tools)

        @contextmanager
        def scope():
            previous = self.llm.tools
            token = _RUN_TOOLS.set((self, tools))
            try:
                self.llm.tools = llm_tools
                with self._mcp_sessions_bound(sessions or []):
                    yield
            finally:
                self.llm.tools = previous
                _RUN_TOOLS.reset(token)

        return scope

    def _calibrate_history(self, window: List[Message], usage: Any) -> None:
        """Anchor the memory buffer on the provider's reported usage.

        Called once the reply is stored, so the anchor covers the request and
        its reply (see `ChatMemoryBuffer.observe_usage`).
        """
        observe = getattr(self.history, "observe_usage", None)
        input_tokens = getattr(usage, "input_tokens", 0) if usage is not None else 0
        output_tokens = getattr(usage, "output_tokens", 0) if usage is not None else 0
        if observe is not None and input_tokens:
            observe(window, input_tokens, output_tokens)

    def _tool_output_reader(self) -> Tool:
        store = self._tool_outputs
        default_length = (self.max_tool_output_tokens or 1000) * 4

        def read_tool_output(ref: str, offset: int = 0, length: int = default_length) -> str:
            """Read part of a long tool result that was set aside.

            Args:
                ref: The reference given in the truncated result.
                offset: Character offset to start reading from.
                length: Number of characters to read.
            """
            text = store.get(ref)
            if text is None:
                return f"Unknown reference '{ref}'."
            offset = max(int(offset or 0), 0)
            length = min(max(int(length or default_length), 1), default_length)
            chunk = text[offset : offset + length]
            end = offset + len(chunk)
            if end < len(text):
                chunk += f"\n[{end} of {len(text)} characters read; continue with offset={end}]"
            else:
                chunk += f"\n[end of output, {len(text)} characters]"
            return chunk

        return Tool(read_tool_output)

    def _set_aside_long_output(self, tool_name: str, content: str) -> str:
        """Apply `max_tool_output_tokens` to one tool result."""
        limit = self.max_tool_output_tokens
        if not limit or tool_name == READ_TOOL_OUTPUT or not content:
            return content
        tokenizer_fn = self.history.tokenizer_fn
        total = tokenizer_fn(content)
        if total <= limit:
            return content
        ref = f"out_{new_id().replace('-', '')[-8:]}"  # random tail: a uuid7 starts with the clock
        self._tool_outputs[ref] = content
        while len(self._tool_outputs) > MAX_STORED_TOOL_OUTPUTS:
            self._tool_outputs.pop(next(iter(self._tool_outputs)))
        head = keep_tokens_from_text(content, token_limit=limit, tokenizer_fn=tokenizer_fn)
        return (
            f"{head}\n[Output truncated: {total} tokens in total, {len(content)} characters. "
            f"Read the rest with {READ_TOOL_OUTPUT}(ref='{ref}', offset={len(head)}).]"
        )

    @contextmanager
    def _tool_execution(self, tool_call: ToolCall) -> Iterator[ToolResponse]:
        """The response of one tool call; a failure becomes the text the model reads."""
        response = ToolResponse(tool_call_id=tool_call.id, tool_name=tool_call.name)
        token = _CURRENT_TOOL_CALL_ID.set(tool_call.id)
        try:
            yield response
            self._tool_retries.pop(tool_call.name, None)
        except _SubagentPausedError:
            pass
        except ModelRetry as retry:
            # The tool sends the model back to work: its message is the result of the call.
            logger.info(f"[Tool Call] '{tool_call.name}' asks the model to retry: {retry.message}")
            self._tool_retries[tool_call.name] = self._tool_retries.get(tool_call.name, 0) + 1
            response.content = retry.message
        except Exception as e:
            if in_workflow() and not isinstance(e, ActivityError):
                raise  # a bug in workflow code must fail the task, not be shown to the model
            logger.error(f"Error executing tool '{tool_call.name}': {e}")
            cause = None
            if in_workflow():
                cause = getattr(e, "cause", None)
            else:
                tracer.mark_error(e)
            response.content = f"Error executing tool '{tool_call.name}': {cause or e}"
        finally:
            _CURRENT_TOOL_CALL_ID.reset(token)

    def _resolve_tool_call(
        self, tool_call: ToolCall, tool_execution: ToolResponse, tools: list[BaseTool]
    ) -> Optional[BaseTool]:
        """The tool to execute, or None when the response is already settled (error, skill)."""
        tool_map = {tool.name: tool for tool in tools}

        if tool_call.name == FINAL_RESULT_TOOL and self.response_model is not None:
            _, _, error_msg = self._validate_final_response(self._parse_tool_args(tool_call))
            logger.warning(f"final_result arguments failed validation: {error_msg}")
            tool_execution.content = error_msg or "Invalid final_result arguments"
            tracer.mark_error(message=tool_execution.content, error_type="invalid_final_result")
            return None

        if tool_call.name not in tool_map.keys() or self._hidden(tool_call.name):
            # A tool `prepare_tools` did not offer on this turn is, for the model, a tool that does not exist.
            logger.error(f"Tool {tool_call.name} does not exist")
            tracer.mark_error(message=f"Tool {tool_call.name} does not exist", error_type="unknown_tool")
            tool_execution.content = f"Tool {tool_call.name} does not exist"
            if self.response_model is not None:
                tool_execution.content += f". To give your final answer, call the `{FINAL_RESULT_TOOL}` tool."
            return None

        if self.skills and tool_call.name == "load_skill":
            try:
                args = self._parse_tool_args(tool_call)
                skill_name = args.get("skill_name")
                logger.debug(f"[SKILL CALL] Loading skill '{skill_name}'")
                skill = next((s for s in self.skills if s.name == skill_name), None)
                if skill:
                    tool_execution.content = skill.to_prompt()
                    return None
            except Exception as e:
                logger.error(f"Error loading skill '{tool_call.name}': {e}")

        arguments = tool_call.arguments
        if not isinstance(arguments, dict):
            arguments = json.loads(arguments) if arguments and arguments.strip() else {}
        tool_execution.tool_args = arguments
        logger.info(f"[Tool Call] '{tool_call.name}'({arguments})")
        return tool_map[tool_call.name]

    def _set_tool_result(self, tool_execution: ToolResponse, tool: BaseTool, result: Any) -> None:
        if isinstance(result, ToolReturn):
            tool_execution.metadata = result.metadata
            result = result.return_value
        tool_execution.content = self._set_aside_long_output(tool.name, "" if result is None else str(result))

    @tracer.tool(name="Tool Call")
    def run_tool(self, tool_call: ToolCall) -> Optional[Message]:
        tools = self.get_all_tools()
        with self._tool_execution(tool_call) as response:
            tool = self._resolve_tool_call(tool_call, response, tools)
            if tool is not None:
                with bind_run_context(self._tool_context(tool_call) if tool.takes_context else None):
                    result = tool.run(**response.tool_args)
                self._set_tool_result(response, tool, result)
        return response.to_message() if response.content is not None else None

    @tracer.tool(name="Tool Call")
    async def arun_tool(self, tool_call: ToolCall) -> Optional[Message]:
        """Async twin of `run_tool`: an async tool (MCP, durable proxy) runs on the caller's event loop."""
        tools = await self.aget_all_tools()
        with self._tool_execution(tool_call) as response:
            tool = self._resolve_tool_call(tool_call, response, tools)
            if tool is not None:
                with bind_run_context(self._tool_context(tool_call) if tool.takes_context else None):
                    result = await tool.arun(**response.tool_args)
                self._set_tool_result(response, tool, result)
        return response.to_message() if response.content is not None else None

    def execute_tool_calls(self, tool_calls: List[ToolCall]) -> List[Message]:
        delegation_names = {t.name for t in self._handoff_tools + self._spawn_tools}
        concurrent = [i for i, tool_call in enumerate(tool_calls) if tool_call.name in delegation_names]
        if len(concurrent) < 2:
            return [result for result in (self.run_tool(tool_call) for tool_call in tool_calls) if result]

        with ThreadPoolExecutor(max_workers=len(concurrent)) as pool:
            futures: Dict[int, Future] = {
                i: pool.submit(contextvars.copy_context().run, self.run_tool, tool_calls[i]) for i in concurrent
            }
            results = []
            for i, tool_call in enumerate(tool_calls):
                result = futures[i].result() if i in futures else self.run_tool(tool_call)
                if result:
                    results.append(result)
        return results

    async def aexecute_tool_calls(self, tool_calls: List[ToolCall]) -> List[Message]:
        # Async tools run on this loop, synchronous ones in threads (see `BaseTool.arun`).
        results = await asyncio.gather(*(self.arun_tool(tool_call) for tool_call in tool_calls))
        return [result for result in results if result]

    def _pending_tool_calls(self) -> List[ToolCall]:
        """Tool calls of the last assistant turn that have no result yet.

        Read from the history alone: a run paused on approvals keeps no other
        state, so it can be resumed from a restored history or in another process.
        """
        answered: set[str] = set()
        for message in reversed(self.history.messages):
            if message.role == "tool":
                answered.add(message.tool_call_id)
                continue
            if message.role != "assistant" or not message.tool_calls:
                return []
            return [
                ToolCall(id=call["id"], name=call["function"]["name"], arguments=call["function"]["arguments"])
                for call in message.tool_calls
                if call["id"] not in answered
            ]
        return []

    def _approval_request(self, tool_call: ToolCall) -> ToolApprovalRequest:
        return ToolApprovalRequest(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            tool_args=self._parse_tool_args(tool_call),
        )

    def get_pending_approvals(self) -> List[ToolApprovalRequest]:
        """The tool calls waiting for the user's approval, e.g. to ask again after reloading a session."""
        requests: List[ToolApprovalRequest] = []
        for tool_call in self._pending_tool_calls():
            paused = self._paused_subagents.get(tool_call.id)
            requests.extend(paused.requests if paused else [self._approval_request(tool_call)])
        return requests

    def _split_tool_calls(self, tool_calls: List[ToolCall]) -> tuple[List[ToolCall], List[ToolCall]]:
        """Separate the tool calls to run now from those that wait for the user's approval."""
        gated = {tool.name for tool in self.get_all_tools() if tool.requires_approval and not self._hidden(tool.name)}
        return [t for t in tool_calls if t.name not in gated], [t for t in tool_calls if t.name in gated]

    def _settle_cut_short_calls(
        self, tool_calls: List[ToolCall], cut_short: Optional[str], agent_response: AgentResponse
    ) -> tuple[List[ToolCall], List[AgentResponseEvent]]:
        """Answer, without running them, the tool calls the end of the turn cut.

        The output token limit or the content filter stopped the turn: see
        `_cut_tool_calls`. The model is told the call was cut and, for the
        limit, that it can make it again with shorter arguments. Returns the
        other calls and the events of the answered ones (already in `agent_response`).
        """
        if cut_short not in CUT_SHORT_REASONS:
            return tool_calls, []
        cut = _cut_tool_calls(tool_calls)
        if not cut:
            return tool_calls, []
        logger.warning(f"Tool call(s) cut short ({cut_short}): {[t.name for t in cut]}")
        notice = CUT_SHORT_TOOL_CALL if cut_short == FINISH_LENGTH else FILTERED_TOOL_CALL
        cut_ids = {id(t) for t in cut}
        turn = next((m for m in reversed(self.history.messages) if m.role == "assistant" and m.tool_calls), None)
        if turn is not None and len(turn.tool_calls) == len(tool_calls):
            for call, tool_call in zip(turn.tool_calls, tool_calls, strict=True):
                if id(tool_call) in cut_ids:
                    call["function"]["arguments"] = CUT_SHORT_ARGUMENTS
        messages = [
            ToolResponse(
                tool_call_id=t.id,
                tool_name=t.name,
                tool_call_error=True,
                content=notice.format(name=t.name),
            ).to_message()
            for t in cut
        ]
        events = list(self._start_tool_calls(cut, agent_response))
        events += list(self._record_tool_results(messages, agent_response, cut))
        return [t for t in tool_calls if id(t) not in cut_ids], events

    def _decide_pending(
        self, approvals: Optional[ToolApprovals], resuming: bool = True
    ) -> tuple[List[ToolCall], List[Message]]:
        """Apply the user's decisions to the pending tool calls.

        Returns the approved calls, to execute, and the tool results of the
        denied ones. A pending call left without a decision is denied too: the
        user moved on without answering, and the providers reject a history
        where a tool call has no result.
        """
        approvals = approvals or {}
        pending = self._pending_tool_calls()
        pending_ids = {tool_call.id for tool_call in pending}
        for call_id in [key for key in self._paused_subagents if key not in pending_ids]:
            self._paused_subagents.pop(call_id)
        subagent_ids = {r.tool_call_id for paused in self._paused_subagents.values() for r in paused.requests}
        self._subagent_approvals = {key: value for key, value in approvals.items() if key in subagent_ids}
        unknown = set(approvals) - pending_ids - subagent_ids
        if unknown:
            logger.warning(f"Ignoring approvals for tool calls that are not pending: {sorted(unknown)}")

        approved: List[ToolCall] = []
        denials: List[Message] = []
        for tool_call in pending:
            if tool_call.id in self._paused_subagents:
                if resuming:
                    approved.append(tool_call)
                    continue
                self._paused_subagents.pop(tool_call.id)
                denials.append(
                    ToolResponse(
                        tool_call_id=tool_call.id, tool_name=tool_call.name, content=SUBAGENT_ABANDONED
                    ).to_message()
                )
                continue
            decision = approvals.get(tool_call.id)
            if decision is True:
                approved.append(tool_call)
                continue
            if isinstance(decision, ToolDenied):
                reason = decision.message
            elif decision is False:
                reason = ToolDenied().message
            else:
                reason = UNANSWERED_APPROVAL
            logger.info(f"[Tool Call] '{tool_call.name}' denied: {reason}")
            denials.append(
                ToolResponse(tool_call_id=tool_call.id, tool_name=tool_call.name, content=reason).to_message()
            )
        return approved, denials

    def _start_tool_calls(
        self, tool_calls: List[ToolCall], agent_response: AgentResponse
    ) -> Iterator[AgentResponseEvent]:
        for tool_call in tool_calls:
            event = AgentEventToolStarted(
                agent_id=self.id,
                run_id=agent_response.run_id,
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                tool_args=self._parse_tool_args(tool_call),
            )
            agent_response.events.append(event)
            yield event

    def _latest_tool_calls(self) -> List[ToolCall]:
        """The calls of the latest assistant turn that made some."""
        for message in reversed(self.history.messages):
            if message.role == "assistant" and message.tool_calls:
                functions = [(call, call.get("function") or {}) for call in message.tool_calls]
                return [
                    ToolCall(id=call.get("id"), name=function.get("name") or "", arguments=function.get("arguments"))
                    for call, function in functions
                ]
        return []

    def _record_tool_results(
        self,
        tool_messages: List[Message],
        agent_response: AgentResponse,
        tool_calls: Optional[List[ToolCall]] = None,
    ) -> Iterator[AgentResponseEvent]:
        """Record tool results, each with the name and arguments of the call it answers.

        `tool_calls` are the calls the results answer, in order; without them
        the calls are read from the history. Calls that share an id (a provider
        that sends none) are matched in order.
        """
        if not tool_messages:
            return
        calls: Dict[str, List[ToolCall]] = {}
        for tool_call in self._latest_tool_calls() if tool_calls is None else tool_calls:
            calls.setdefault(str(tool_call.id), []).append(tool_call)
        for m in tool_messages:
            self.history.add_message(m)
            agent_response.messages.append(m)
            same_id = calls.get(str(m.tool_call_id)) or [None]
            tool_call = same_id.pop(0) if len(same_id) > 1 else same_id[0]
            event = AgentEventToolCompleted(
                agent_id=self.id,
                run_id=agent_response.run_id,
                tool_call_id=m.tool_call_id,
                tool_name=tool_call.name if tool_call else None,
                tool_args=self._parse_tool_args(tool_call) if tool_call else {},
                tool_metadata=m.extra.get(TOOL_METADATA_KEY),
                content=m.content,
            )
            agent_response.events.append(event)
            yield event

    def _run_tool_round(
        self, tool_calls: List[ToolCall], agent_response: AgentResponse
    ) -> Iterator[AgentResponseEvent]:
        """Execute `tool_calls` and record their results in the history and the response.

        A generator so the streaming paths can yield each event as it happens;
        the other paths just exhaust it.
        """
        if not tool_calls:
            return
        yield from self._start_tool_calls(tool_calls, agent_response)
        tool_messages = yield from self._execute_with_subagent_events(tool_calls, agent_response)
        agent_response.usage.tool_calls += len(tool_messages)
        yield from self._record_tool_results(tool_messages, agent_response, tool_calls)
        if self.team or self.subagents:
            # Fold the sub-agents' spend into this run's usage.
            self._fold_delegation_usage(agent_response)
        yield from self._request_subagent_approvals(tool_calls, agent_response)

    def _execute_with_subagent_events(self, tool_calls: List[ToolCall], agent_response: AgentResponse):
        live = self._stream_subagent_events and any(t.name == SPAWN_AGENT_TOOL for t in tool_calls)
        if not live:
            tool_messages = self.execute_tool_calls(tool_calls=tool_calls)
            yield from self._drain_subagent_events(agent_response)
            return tool_messages
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(contextvars.copy_context().run, self.execute_tool_calls, tool_calls)
            while not future.done():
                try:
                    event = self._subagent_events.get(timeout=SUBAGENT_EVENT_POLL_SECONDS)
                except queue.Empty:
                    continue
                agent_response.events.append(event)
                yield event
            tool_messages = future.result()
        finally:
            pool.shutdown(wait=False)
        yield from self._drain_subagent_events(agent_response)
        return tool_messages

    def _drain_subagent_events(self, agent_response: AgentResponse) -> Iterator[AgentResponseEvent]:
        if self._subagent_events is None:
            return
        while True:
            try:
                event = self._subagent_events.get_nowait()
            except queue.Empty:
                return
            agent_response.events.append(event)
            yield event

    def _request_subagent_approvals(
        self, tool_calls: List[ToolCall], agent_response: AgentResponse
    ) -> Iterator[AgentResponseEvent]:
        for tool_call in tool_calls:
            paused = self._paused_subagents.get(tool_call.id)
            if paused is None:
                continue
            for request in paused.requests:
                agent_response.pending_approvals.append(request)
                event = AgentEventToolApprovalRequired(
                    agent_id=self.id,
                    run_id=agent_response.run_id,
                    tool_call_id=request.tool_call_id,
                    tool_name=request.tool_name,
                    tool_args=request.tool_args,
                    metadata={"subagent_call_id": tool_call.id},
                )
                agent_response.events.append(event)
                yield event

    def _open_subagent_events(self, agent_response: AgentResponse, stream: bool) -> None:
        self._subagent_events = queue.SimpleQueue() if self.subagents else None
        self._stream_subagent_events = stream and bool(self.subagents)
        self._subagent_run_id = agent_response.run_id

    def _can_continue(self, agent_response: AgentResponse) -> bool:
        return not agent_response.pending_approvals and not self._stop_requested.is_set()

    def _end_reason(
        self,
        completed: bool,
        paused: bool,
        cut_short: Optional[str] = None,
        cut_off: bool = False,
        refused: bool = False,
    ) -> str:
        if refused:
            # The output validators refused the final answer and no correction is left.
            return FINISH_OUTPUT_INVALID
        if completed:
            # The final answer was cut by the output token limit or the content filter.
            return cut_short or "stop"
        if paused:
            return "approval_required"
        if cut_off:
            # The model kept writing tool calls that the limit (or the filter) cut.
            return cut_short or FINISH_LENGTH
        return "interrupted" if self._stop_requested.is_set() else "max_turns"

    async def _arun_tool_round(
        self, tool_calls: List[ToolCall], agent_response: AgentResponse
    ) -> AsyncIterator[AgentResponseEvent]:
        """Async twin of `_run_tool_round`: the calls of the round run in parallel."""
        if not tool_calls:
            return
        for event in self._start_tool_calls(tool_calls, agent_response):
            yield event
        task = asyncio.ensure_future(self.aexecute_tool_calls(tool_calls=tool_calls))
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=SUBAGENT_EVENT_POLL_SECONDS)
                for event in self._drain_subagent_events(agent_response):
                    yield event
        except BaseException:
            task.cancel()
            raise
        tool_messages = task.result()
        for event in self._drain_subagent_events(agent_response):
            yield event
        agent_response.usage.tool_calls += len(tool_messages)
        for event in self._record_tool_results(tool_messages, agent_response, tool_calls):
            yield event
        if self.team or self.subagents:
            self._fold_delegation_usage(agent_response)
        for event in self._request_subagent_approvals(tool_calls, agent_response):
            yield event

    def _request_approvals(
        self, tool_calls: List[ToolCall], agent_response: AgentResponse
    ) -> Iterator[AgentResponseEvent]:
        """Register the tool calls the run pauses on, one event per call."""
        for tool_call in tool_calls:
            request = self._approval_request(tool_call)
            agent_response.pending_approvals.append(request)
            event = AgentEventToolApprovalRequired(
                agent_id=self.id,
                run_id=agent_response.run_id,
                tool_call_id=request.tool_call_id,
                tool_name=request.tool_name,
                tool_args=request.tool_args,
            )
            agent_response.events.append(event)
            yield event

    def _resume_tool_calls(
        self, approvals: Optional[ToolApprovals], agent_response: AgentResponse, resuming: bool = True
    ) -> Iterator[AgentResponseEvent]:
        """Settle the tool calls a previous run paused on, before new input reaches the history."""
        approved, denials = self._decide_pending(approvals, resuming)
        yield from self._run_tool_round(approved, agent_response)
        yield from self._record_tool_results(denials, agent_response)

    async def _aresume_tool_calls(
        self, approvals: Optional[ToolApprovals], agent_response: AgentResponse, resuming: bool = True
    ) -> AsyncIterator[AgentResponseEvent]:
        approved, denials = self._decide_pending(approvals, resuming)
        async for event in self._arun_tool_round(approved, agent_response):
            yield event
        for event in self._record_tool_results(denials, agent_response):
            yield event

    def _run_input(self, input: Union[str, List[Message], List[Dict[str, str]], None]) -> tuple[List[Message], Any]:
        """The new messages of a run and its task.

        Without `input`, the run resumes the tool calls waiting for approval
        and the task (used for retrieval) is the last user message.
        """
        if input is not None:
            messages = self.llm.input_to_message_list(input)
            return messages, messages[-1].content
        if not self._pending_tool_calls():
            raise ValueError("`input` is required: no tool call is waiting for approval.")
        task = next((m.content for m in reversed(self.history.messages) if m.role == "user"), None)
        return [], task

    @tracer.agent(name="Agent Run")
    def run(
        self,
        input: Union[str, List[Message], List[Dict[str, str]], None] = None,
        context: Optional[Union[str, Dict[str, str]]] = None,
        approvals: Optional[ToolApprovals] = None,
        deps: Any = None,
    ) -> AgentResponse:
        if in_workflow():
            raise RuntimeError(
                "Inside a workflow, use `await agent.arun(...)`: synchronous and streaming runs are not durable."
            )
        messages, task = self._run_input(input)
        tools = self.get_all_tools() if self.mcp_servers else None
        scope = self._run_tool_scope(tools)
        llm_tools = self.llm.tools
        self._run_context = RunContext(deps=deps)
        try:
            with scope():
                return self._run(messages, task, context, approvals)
        finally:
            self._close_run(llm_tools)

    def _run(
        self,
        messages: List[Message],
        task: Any,
        context: Optional[Union[str, Dict[str, str]]],
        approvals: Optional[ToolApprovals],
    ) -> AgentResponse:
        # init agent response
        agent_response = AgentResponse(agent_id=self.id)
        agent_response.events.append(
            AgentEventStarted(
                agent_id=self.id,
                run_id=agent_response.run_id,
            )
        )

        # history
        self._prepare_history(task=task, context=context)
        self._open_run_context(agent_response)
        self._open_subagent_events(agent_response, stream=False)
        if messages:
            self._pin_task(messages)
        for _ in self._resume_tool_calls(approvals, agent_response, resuming=not messages):
            pass
        self.history.add_messages(messages)

        if self.reasoning_model and messages:
            self.history.compact()
            messages_for_reasoning_model = _model_messages(self.history.get())
            response = self.reason(messages_for_reasoning_model)
            if response is not None:
                agent_response.reasoning_content = response.reasoning_content
                agent_response.usage.add(response.usage)
                if response.reasoning_content:
                    agent_response.events.append(
                        AgentEventThinking(
                            agent_id=self.id,
                            run_id=agent_response.run_id,
                            content=response.reasoning_content,
                        )
                    )

        num_turns_available = self.max_turns
        validation_retries_left = MAX_VALIDATION_RETRIES
        output_retries_used = 0
        refused = False
        force_structured = False
        completed = False
        response = None
        cut_short = None
        cut_turns = 0
        cut_off = False

        while num_turns_available > 0 and self._can_continue(agent_response):
            num_turns_available -= 1
            self._configure_llm_for_turn(structured=force_structured)
            self._offer_tools()
            self._prepare_instructions()
            self._before_request(num_turns_available)

            # format messages
            self.history.compact()
            window = self.history.get()
            messages_for_model = _model_messages(window)

            # call llm and tool
            response = self.llm.invoke(input=messages_for_model)
            cut_short = response.finish_reason if response.finish_reason in CUT_SHORT_REASONS else None
            if self._absorb_answer_tool_call(response, cut_short):
                cut_short = None  # the answer is whole: the limit cut another call of the turn

            # usage
            agent_response.usage.add(response.usage)

            # native thinking from the main LLM call
            if response.thinking:
                if agent_response.reasoning_content:
                    agent_response.reasoning_content += "\n\n" + response.thinking
                else:
                    agent_response.reasoning_content = response.thinking
                agent_response.events.append(
                    AgentEventThinking(
                        agent_id=self.id,
                        run_id=agent_response.run_id,
                        content=response.thinking,
                    )
                )

            if response.content and not self.output_validators:  # with validators: held until judged
                agent_response.events.append(
                    AgentEventContent(
                        agent_id=self.id,
                        run_id=agent_response.run_id,
                        content=response.content,
                    )
                )

            # keep answer in memory (with provider-shaped thinking blocks for echo-back)
            tool_calls = [t.to_message_dict() for t in response.tool_calls]
            _message = Message(role="assistant", content=response.content, tool_calls=tool_calls)
            _message.thinking_parts = self.llm.get_thinking_parts(response)
            self.history.add_message(_message)
            self._calibrate_history(window, response.usage)

            # stop if not tool call
            if not response.tool_calls:
                cut_turns = 0
                content_to_check = response.parsed if response.parsed else response.content
                is_valid, parsed_data, error_msg = self._validate_final_response(content_to_check)

                if not is_valid and validation_retries_left > 0:
                    validation_retries_left -= 1
                    force_structured = True
                    retry_message = Message(role="user", content=error_msg)
                    self.history.add_message(retry_message)
                    continue

                if not is_valid:
                    logger.error(
                        f"Final response still fails schema validation after "
                        f"{MAX_VALIDATION_RETRIES} retries: {error_msg}"
                    )
                answer = response.content
                if self.output_validators:
                    verdict = self._judge_output(answer, parsed_data, is_valid, output_retries_used)
                    if verdict.correction is not None:
                        output_retries_used += 1
                        agent_response.output_retries = output_retries_used
                        self.history.add_message(Message(role="user", content=verdict.correction))
                        continue
                    answer, parsed_data, refused = verdict.content, verdict.parsed, verdict.refused
                    if answer is not None:
                        self._record_answer(_message, answer, refused)
                        self._content_event(agent_response, answer)
                agent_response.content = answer
                agent_response.parsed = parsed_data
                agent_response.messages.append(_message)
                completed = True
                break

            if self.output_validators and response.content:
                # Text of a turn that calls tools: not an answer, nothing to judge.
                self._content_event(agent_response, response.content)

            if response.tool_calls and self.get_all_tools():
                calls, cut_events = self._settle_cut_short_calls(response.tool_calls, cut_short, agent_response)
                cut_turns = cut_turns + 1 if cut_events else 0
                to_run, to_approve = self._split_tool_calls(calls)
                for _ in self._run_tool_round(to_run, agent_response):
                    pass
                for _ in self._request_approvals(to_approve, agent_response):
                    pass

            if self.tool_choice == "required":
                self.tool_choice = "auto"
                self.llm.tool_choice = "auto"

            if agent_response.pending_approvals:
                break

            if cut_turns >= MAX_CUT_SHORT_TOOL_TURNS:
                cut_off = True
                logger.warning(f"Agent stopped: its tool calls were cut short {cut_turns} turns in a row.")
                break

        paused = bool(agent_response.pending_approvals)
        if paused:
            agent_response.content = (response.content or None) if response is not None else None
        elif not completed and not cut_off:
            agent_response.content = None
            logger.warning(f"Agent stopped after max_turns={self.max_turns} without a final answer.")
        elif not completed:
            agent_response.content = None

        agent_response.events.append(
            AgentEventCompleted(
                agent_id=self.id,
                run_id=agent_response.run_id,
            )
        )

        self._finish_run(agent_response, self._end_reason(completed, paused, cut_short, cut_off, refused))

        return agent_response

    @tracer.agent(name="Agent Arun")
    async def arun(
        self,
        input: Union[str, List[Message], List[Dict[str, str]], None] = None,
        context: Optional[Union[str, Dict[str, str]]] = None,
        approvals: Optional[ToolApprovals] = None,
        deps: Any = None,
    ) -> AgentResponse:
        if in_workflow():
            if self.durability is None:
                raise RuntimeError(
                    f"Agent '{self.name}' runs inside a workflow without durability: "
                    "give it `durability=TemporalDurability()` so its I/O runs in activities."
                )
            if not getattr(self, "_workflow_copy", False):
                # Each workflow run gets its own copy (own history), rebuilt identically on replay.
                return await self.durability.workflow_agent(self).arun(
                    input, context=context, approvals=approvals, **self._deps_argument(deps)
                )
            check_deps = getattr(self.durability, "check_deps", None)
            if check_deps is not None:
                check_deps(deps)  # refused now, not in the middle of the run
            await self.durability.before_run(self, input)
        messages, task = self._run_input(input)
        sessions = await self._open_mcp_sessions() if self.mcp_servers else []
        llm_tools = self.llm.tools
        self._run_context = RunContext(deps=deps)
        try:
            with self._mcp_sessions_bound(sessions):
                tools = await self.aget_all_tools() if self.mcp_servers else None
            scope = self._run_tool_scope(tools, sessions)
            with scope():
                return await self._arun(messages, task, context, approvals)
        finally:
            self._close_run(llm_tools)
            await self._close_mcp_sessions(sessions)

    async def _arun(
        self,
        messages: List[Message],
        task: Any,
        context: Optional[Union[str, Dict[str, str]]],
        approvals: Optional[ToolApprovals],
    ) -> AgentResponse:
        agent_response = AgentResponse(agent_id=self.id)
        agent_response.events.append(
            AgentEventStarted(
                agent_id=self.id,
                run_id=agent_response.run_id,
            )
        )

        self._prepare_history(task=task, context=context)
        self._open_run_context(agent_response)
        self._open_subagent_events(agent_response, stream=False)
        if messages:
            self._pin_task(messages)
        async for _ in self._aresume_tool_calls(approvals, agent_response, resuming=not messages):
            pass
        self.history.add_messages(messages)

        if self.reasoning_model and messages:
            await self.history.acompact()
            messages_for_reasoning_model = _model_messages(self.history.get())
            reasoning_agent_response = await self.areason(messages_for_reasoning_model)
            if reasoning_agent_response is not None:
                agent_response.reasoning_content = reasoning_agent_response.reasoning_content
                agent_response.usage.add(reasoning_agent_response.usage)
                if reasoning_agent_response.reasoning_content:
                    agent_response.events.append(
                        AgentEventThinking(
                            agent_id=self.id,
                            run_id=agent_response.run_id,
                            content=reasoning_agent_response.reasoning_content,
                        )
                    )

        num_turns_available = self.max_turns
        validation_retries_left = MAX_VALIDATION_RETRIES
        output_retries_used = 0
        refused = False
        force_structured = False
        completed = False
        response = None
        cut_short = None
        cut_turns = 0
        cut_off = False

        while num_turns_available > 0 and self._can_continue(agent_response):
            num_turns_available -= 1
            self._configure_llm_for_turn(structured=force_structured)
            await self._aoffer_tools()
            await self._aprepare_instructions()
            self._before_request(num_turns_available)

            await self.history.acompact()
            window = self.history.get()
            messages_for_model = _model_messages(window)

            response = await self.llm.ainvoke(input=messages_for_model)
            cut_short = response.finish_reason if response.finish_reason in CUT_SHORT_REASONS else None
            if self._absorb_answer_tool_call(response, cut_short):
                cut_short = None  # the answer is whole: the limit cut another call of the turn

            # usage
            agent_response.usage.add(response.usage)

            if response.thinking:
                if agent_response.reasoning_content:
                    agent_response.reasoning_content += "\n\n" + response.thinking
                else:
                    agent_response.reasoning_content = response.thinking
                agent_response.events.append(
                    AgentEventThinking(
                        agent_id=self.id,
                        run_id=agent_response.run_id,
                        content=response.thinking,
                    )
                )

            if response.content and not self.output_validators:  # with validators: held until judged
                agent_response.events.append(
                    AgentEventContent(
                        agent_id=self.id,
                        run_id=agent_response.run_id,
                        content=response.content,
                    )
                )

            tool_calls = [t.to_message_dict() for t in response.tool_calls]
            _message = Message(role="assistant", content=response.content, tool_calls=tool_calls)
            _message.thinking_parts = self.llm.get_thinking_parts(response)
            self.history.add_message(_message)
            self._calibrate_history(window, response.usage)

            if not response.tool_calls:
                cut_turns = 0
                content_to_check = response.parsed if response.parsed else response.content
                is_valid, parsed_data, error_msg = self._validate_final_response(content_to_check)

                if not is_valid and validation_retries_left > 0:
                    validation_retries_left -= 1
                    force_structured = True
                    retry_message = Message(role="user", content=error_msg)
                    self.history.add_message(retry_message)
                    continue

                if not is_valid:
                    logger.error(
                        f"Final response still fails schema validation after "
                        f"{MAX_VALIDATION_RETRIES} retries: {error_msg}"
                    )
                answer = response.content
                if self.output_validators:
                    verdict = await self._ajudge_output(answer, parsed_data, is_valid, output_retries_used)
                    if verdict.correction is not None:
                        output_retries_used += 1
                        agent_response.output_retries = output_retries_used
                        self.history.add_message(Message(role="user", content=verdict.correction))
                        continue
                    answer, parsed_data, refused = verdict.content, verdict.parsed, verdict.refused
                    if answer is not None:
                        self._record_answer(_message, answer, refused)
                        self._content_event(agent_response, answer)
                agent_response.content = answer
                agent_response.parsed = parsed_data
                agent_response.messages.append(_message)
                completed = True
                break

            if self.output_validators and response.content:
                # Text of a turn that calls tools: not an answer, nothing to judge.
                self._content_event(agent_response, response.content)

            if response.tool_calls and self.get_all_tools():
                calls, cut_events = self._settle_cut_short_calls(response.tool_calls, cut_short, agent_response)
                cut_turns = cut_turns + 1 if cut_events else 0
                to_run, to_approve = self._split_tool_calls(calls)
                async for _ in self._arun_tool_round(to_run, agent_response):
                    pass
                for _ in self._request_approvals(to_approve, agent_response):
                    pass

            if self.tool_choice == "required":
                self.tool_choice = "auto"
                self.llm.tool_choice = "auto"

            if agent_response.pending_approvals:
                break

            if cut_turns >= MAX_CUT_SHORT_TOOL_TURNS:
                cut_off = True
                logger.warning(f"Agent stopped: its tool calls were cut short {cut_turns} turns in a row.")
                break

        paused = bool(agent_response.pending_approvals)
        if paused:
            agent_response.content = (response.content or None) if response is not None else None
        elif not completed and not cut_off:
            agent_response.content = None
            logger.warning(f"Agent stopped after max_turns={self.max_turns} without a final answer.")
        elif not completed:
            agent_response.content = None

        agent_response.events.append(
            AgentEventCompleted(
                agent_id=self.id,
                run_id=agent_response.run_id,
            )
        )

        self._finish_run(agent_response, self._end_reason(completed, paused, cut_short, cut_off, refused))
        if in_workflow() and self.durability is not None:
            await self.durability.after_run(self)

        return agent_response

    @tracer.agent(name="Agent Stream")
    def run_stream(
        self,
        input: Union[str, List[Message], List[Dict[str, str]], None] = None,
        context: Optional[Union[str, Dict[str, str]]] = None,
        approvals: Optional[ToolApprovals] = None,
        deps: Any = None,
    ) -> Iterator[AgentResponse]:
        if in_workflow():
            raise RuntimeError(
                "Inside a workflow, use `await agent.arun(...)`: synchronous and streaming runs are not durable."
            )
        agent_response = AgentResponse(agent_id=self.id)
        messages, task = self._run_input(input)
        tools = self.get_all_tools() if self.mcp_servers else None
        scope = self._run_tool_scope(tools)
        events = self._run_stream(agent_response, messages, task, context, approvals)
        llm_tools = self.llm.tools
        self._run_context = RunContext(deps=deps)
        try:
            # The catalog is bound only while the stream advances, never across a yield.
            while True:
                with scope():
                    event = next(events, None)
                if event is None:
                    break
                yield event
        except GeneratorExit:
            self._interrupt_run(agent_response)
            raise
        finally:
            events.close()
            self._close_run(llm_tools)

    def _run_stream(
        self,
        agent_response: AgentResponse,
        messages: List[Message],
        task: Any,
        context: Optional[Union[str, Dict[str, str]]],
        approvals: Optional[ToolApprovals],
    ) -> Iterator[AgentResponse]:
        event = AgentEventStarted(
            agent_id=self.id,
            run_id=agent_response.run_id,
        )
        agent_response.events.append(event)
        yield event

        self._prepare_history(task=task, context=context)
        self._open_run_context(agent_response)
        self._open_subagent_events(agent_response, stream=True)
        if messages:
            self._pin_task(messages)
        yield from self._resume_tool_calls(approvals, agent_response, resuming=not messages)
        self.history.add_messages(messages)

        if self.reasoning_model and messages:
            self.history.compact()
            messages_for_reasoning_model = _model_messages(self.history.get())
            reasoning_response = self.reason(messages_for_reasoning_model)
            if reasoning_response is not None and reasoning_response.reasoning_content:
                agent_response.reasoning_content = reasoning_response.reasoning_content
                agent_response.usage.add(reasoning_response.usage)
                event = AgentEventThinking(
                    agent_id=self.id, run_id=agent_response.run_id, content=reasoning_response.reasoning_content
                )
                agent_response.events.append(event)
                yield event

        num_turns_available = self.max_turns
        validation_retries_left = MAX_VALIDATION_RETRIES
        output_retries_used = 0
        refused = False
        force_structured = False
        completed = False
        full_content = ""
        cut_short = None
        cut_turns = 0
        cut_off = False

        while num_turns_available > 0 and self._can_continue(agent_response):
            num_turns_available -= 1
            self._configure_llm_for_turn(structured=force_structured)
            self._offer_tools()
            self._prepare_instructions()
            self._before_request(num_turns_available)

            self.history.compact()
            window = self.history.get()
            messages_for_model = _model_messages(window)

            full_content = ""
            full_thinking = ""
            final_tool_calls: List[ToolCall] = []
            turn_usage = RequestUsage()
            turn_response = ModelResponse()
            cut_short = None

            for chunk in self.llm.stream(input=messages_for_model):
                if chunk.usage:
                    turn_usage += chunk.usage

                agent_response.content = None

                if chunk.thinking:
                    full_thinking += chunk.thinking
                    event = AgentEventThinking(
                        agent_id=self.id,
                        run_id=agent_response.run_id,
                        content=chunk.thinking,
                    )
                    agent_response.events.append(event)
                    yield event

                if chunk.content:
                    full_content += chunk.content
                    if not self.output_validators:  # with validators: held until the answer is judged
                        agent_response.content = chunk.content
                        event = AgentEventContent(agent_id=self.id, run_id=agent_response.run_id, content=chunk.content)
                        agent_response.events.append(event)
                        yield event

                if chunk.tool_calls:
                    final_tool_calls = chunk.tool_calls

                if chunk.finish_reason in CUT_SHORT_REASONS:
                    cut_short = chunk.finish_reason

                turn_response.parts.extend(chunk.parts)

            agent_response.usage.add(turn_usage)

            answer = self._answer_from_tool_calls(final_tool_calls, cut_short)
            if answer is not None:
                cut_short = None  # the answer is whole: the limit cut another call of the turn
                full_content, final_tool_calls = answer, []
                if not self.output_validators:
                    event = AgentEventContent(agent_id=self.id, run_id=agent_response.run_id, content=answer)
                    agent_response.events.append(event)
                    yield event

            if full_thinking:
                if agent_response.reasoning_content:
                    agent_response.reasoning_content += "\n\n" + full_thinking
                else:
                    agent_response.reasoning_content = full_thinking

            tool_calls_dicts = [t.to_message_dict() for t in final_tool_calls]
            _message = Message(role="assistant", content=full_content, tool_calls=tool_calls_dicts)
            _message.thinking_parts = self.llm.get_thinking_parts(turn_response)
            self.history.add_message(_message)
            self._calibrate_history(window, turn_usage)

            if not final_tool_calls:
                cut_turns = 0
                if self.response_model:
                    is_valid, parsed_data, error_msg = self._validate_final_response(full_content)
                    if not is_valid and validation_retries_left > 0:
                        validation_retries_left -= 1
                        force_structured = True
                        self.history.add_message(Message(role="user", content=error_msg))
                        continue
                    if not is_valid:
                        logger.error(
                            f"Final response still fails schema validation after "
                            f"{MAX_VALIDATION_RETRIES} retries: {error_msg}"
                        )
                    agent_response.parsed = parsed_data
                if self.output_validators:
                    valid = self.response_model is None or is_valid
                    verdict = self._judge_output(full_content, agent_response.parsed, valid, output_retries_used)
                    if verdict.correction is not None:
                        agent_response.parsed = None
                        output_retries_used += 1
                        agent_response.output_retries = output_retries_used
                        self.history.add_message(Message(role="user", content=verdict.correction))
                        continue
                    full_content, refused = verdict.content, verdict.refused
                    if self.response_model is not None:
                        agent_response.parsed = verdict.parsed
                    if full_content is not None:
                        self._record_answer(_message, full_content, refused)
                        yield self._content_event(agent_response, full_content)
                agent_response.content = full_content
                agent_response.messages.append(_message)
                completed = True
                break

            if self.output_validators and full_content:
                # Text of a turn that calls tools: not an answer, nothing to judge.
                yield self._content_event(agent_response, full_content)

            if final_tool_calls and self.get_all_tools():
                final_tool_calls, events = self._settle_cut_short_calls(final_tool_calls, cut_short, agent_response)
                cut_turns = cut_turns + 1 if events else 0
                yield from events
                to_run, to_approve = self._split_tool_calls(final_tool_calls)
                yield from self._run_tool_round(to_run, agent_response)
                yield from self._request_approvals(to_approve, agent_response)

            if self.tool_choice == "required":
                self.tool_choice = "auto"
                self.llm.tool_choice = "auto"

            if agent_response.pending_approvals:
                break

            if cut_turns >= MAX_CUT_SHORT_TOOL_TURNS:
                cut_off = True
                logger.warning(f"Agent stopped: its tool calls were cut short {cut_turns} turns in a row.")
                break

        paused = bool(agent_response.pending_approvals)
        if paused:
            agent_response.content = full_content or None
        elif not completed and not cut_off:
            agent_response.content = None
            logger.warning(f"Agent stopped after max_turns={self.max_turns} without a final answer.")
        elif not completed:
            agent_response.content = None

        self._finish_run(agent_response, self._end_reason(completed, paused, cut_short, cut_off, refused))
        tracer.record_agent_result(agent_response)
        event = AgentEventCompleted(
            agent_id=self.id,
            run_id=agent_response.run_id,
        )
        agent_response.events.append(event)
        yield event

        yield agent_response

    @tracer.agent(name="Agent Astream")
    async def arun_stream(
        self,
        input: Union[str, List[Message], List[Dict[str, str]], None] = None,
        context: Optional[Union[str, Dict[str, str]]] = None,
        approvals: Optional[ToolApprovals] = None,
        deps: Any = None,
    ) -> AsyncIterator[AgentResponse]:
        if in_workflow():
            raise RuntimeError(
                "Inside a workflow, use `await agent.arun(...)`: synchronous and streaming runs are not durable."
            )
        agent_response = AgentResponse(agent_id=self.id)
        messages, task = self._run_input(input)
        sessions = await self._open_mcp_sessions() if self.mcp_servers else []
        events = None
        llm_tools = self.llm.tools
        self._run_context = RunContext(deps=deps)
        try:
            # The sessions live in tasks of their own: closing them here is safe even
            # when a dropped stream is finalized by another task than its consumer's.
            with self._mcp_sessions_bound(sessions):
                tools = await self.aget_all_tools() if self.mcp_servers else None
            scope = self._run_tool_scope(tools, sessions)
            events = self._arun_stream(agent_response, messages, task, context, approvals)
            while True:
                with scope():
                    event = await anext(events, None)
                if event is None:
                    break
                yield event
        except (GeneratorExit, asyncio.CancelledError):
            self._interrupt_run(agent_response)
            raise
        finally:
            if events is not None:
                await events.aclose()
            self._close_run(llm_tools)
            await self._close_mcp_sessions(sessions)

    async def _arun_stream(
        self,
        agent_response: AgentResponse,
        messages: List[Message],
        task: Any,
        context: Optional[Union[str, Dict[str, str]]],
        approvals: Optional[ToolApprovals],
    ) -> AsyncIterator[AgentResponse]:
        event = AgentEventStarted(
            agent_id=self.id,
            run_id=agent_response.run_id,
        )
        agent_response.events.append(event)
        yield event

        self._prepare_history(task=task, context=context)
        self._open_run_context(agent_response)
        self._open_subagent_events(agent_response, stream=True)
        if messages:
            self._pin_task(messages)
        async for event in self._aresume_tool_calls(approvals, agent_response, resuming=not messages):
            yield event
        self.history.add_messages(messages)

        if self.reasoning_model and messages:
            await self.history.acompact()
            messages_for_reasoning_model = _model_messages(self.history.get())
            reasoning_response = await self.areason(messages_for_reasoning_model)
            if reasoning_response is not None and reasoning_response.reasoning_content:
                agent_response.reasoning_content = reasoning_response.reasoning_content
                agent_response.usage.add(reasoning_response.usage)
                event = AgentEventThinking(
                    agent_id=self.id, run_id=agent_response.run_id, content=reasoning_response.reasoning_content
                )
                agent_response.events.append(event)
                yield event

        num_turns_available = self.max_turns
        validation_retries_left = MAX_VALIDATION_RETRIES
        output_retries_used = 0
        refused = False
        force_structured = False
        completed = False
        full_content = ""
        cut_short = None
        cut_turns = 0
        cut_off = False

        while num_turns_available > 0 and self._can_continue(agent_response):
            num_turns_available -= 1
            self._configure_llm_for_turn(structured=force_structured)
            await self._aoffer_tools()
            await self._aprepare_instructions()
            self._before_request(num_turns_available)

            await self.history.acompact()
            window = self.history.get()
            messages_for_model = _model_messages(window)

            full_content = ""
            full_thinking = ""
            final_tool_calls: List[ToolCall] = []
            turn_usage = RequestUsage()
            turn_response = ModelResponse()
            cut_short = None

            async for chunk in self.llm.astream(input=messages_for_model):
                if chunk.usage:
                    turn_usage += chunk.usage

                agent_response.content = None

                if chunk.thinking:
                    full_thinking += chunk.thinking
                    event = AgentEventThinking(
                        agent_id=self.id,
                        run_id=agent_response.run_id,
                        content=chunk.thinking,
                    )
                    agent_response.events.append(event)
                    yield event

                if chunk.content:
                    full_content += chunk.content
                    if not self.output_validators:  # with validators: held until the answer is judged
                        agent_response.content = chunk.content
                        event = AgentEventContent(agent_id=self.id, run_id=agent_response.run_id, content=chunk.content)
                        agent_response.events.append(event)
                        yield event

                if chunk.tool_calls:
                    final_tool_calls = chunk.tool_calls

                if chunk.finish_reason in CUT_SHORT_REASONS:
                    cut_short = chunk.finish_reason

                turn_response.parts.extend(chunk.parts)

            agent_response.usage.add(turn_usage)

            answer = self._answer_from_tool_calls(final_tool_calls, cut_short)
            if answer is not None:
                cut_short = None  # the answer is whole: the limit cut another call of the turn
                full_content, final_tool_calls = answer, []
                if not self.output_validators:
                    event = AgentEventContent(agent_id=self.id, run_id=agent_response.run_id, content=answer)
                    agent_response.events.append(event)
                    yield event

            if full_thinking:
                if agent_response.reasoning_content:
                    agent_response.reasoning_content += "\n\n" + full_thinking
                else:
                    agent_response.reasoning_content = full_thinking

            tool_calls_dicts = [t.to_message_dict() for t in final_tool_calls]
            _message = Message(role="assistant", content=full_content, tool_calls=tool_calls_dicts)
            _message.thinking_parts = self.llm.get_thinking_parts(turn_response)
            self.history.add_message(_message)
            self._calibrate_history(window, turn_usage)

            if not final_tool_calls:
                cut_turns = 0
                if self.response_model:
                    is_valid, parsed_data, error_msg = self._validate_final_response(full_content)
                    if not is_valid and validation_retries_left > 0:
                        validation_retries_left -= 1
                        force_structured = True
                        self.history.add_message(Message(role="user", content=error_msg))
                        continue
                    if not is_valid:
                        logger.error(
                            f"Final response still fails schema validation after "
                            f"{MAX_VALIDATION_RETRIES} retries: {error_msg}"
                        )
                    agent_response.parsed = parsed_data
                if self.output_validators:
                    valid = self.response_model is None or is_valid
                    verdict = await self._ajudge_output(full_content, agent_response.parsed, valid, output_retries_used)
                    if verdict.correction is not None:
                        agent_response.parsed = None
                        output_retries_used += 1
                        agent_response.output_retries = output_retries_used
                        self.history.add_message(Message(role="user", content=verdict.correction))
                        continue
                    full_content, refused = verdict.content, verdict.refused
                    if self.response_model is not None:
                        agent_response.parsed = verdict.parsed
                    if full_content is not None:
                        self._record_answer(_message, full_content, refused)
                        yield self._content_event(agent_response, full_content)
                agent_response.content = full_content
                agent_response.messages.append(_message)
                completed = True
                break

            if self.output_validators and full_content:
                # Text of a turn that calls tools: not an answer, nothing to judge.
                yield self._content_event(agent_response, full_content)

            if final_tool_calls and self.get_all_tools():
                final_tool_calls, events = self._settle_cut_short_calls(final_tool_calls, cut_short, agent_response)
                cut_turns = cut_turns + 1 if events else 0
                for event in events:
                    yield event
                to_run, to_approve = self._split_tool_calls(final_tool_calls)
                async for event in self._arun_tool_round(to_run, agent_response):
                    yield event
                for event in self._request_approvals(to_approve, agent_response):
                    yield event

            if self.tool_choice == "required":
                self.tool_choice = "auto"
                self.llm.tool_choice = "auto"

            if agent_response.pending_approvals:
                break

            if cut_turns >= MAX_CUT_SHORT_TOOL_TURNS:
                cut_off = True
                logger.warning(f"Agent stopped: its tool calls were cut short {cut_turns} turns in a row.")
                break

        paused = bool(agent_response.pending_approvals)
        if paused:
            agent_response.content = full_content or None
        elif not completed and not cut_off:
            agent_response.content = None
            logger.warning(f"Agent stopped after max_turns={self.max_turns} without a final answer.")
        elif not completed:
            agent_response.content = None

        self._finish_run(agent_response, self._end_reason(completed, paused, cut_short, cut_off, refused))
        tracer.record_agent_result(agent_response)
        event = AgentEventCompleted(
            agent_id=self.id,
            run_id=agent_response.run_id,
        )
        agent_response.events.append(event)
        yield event

        yield agent_response

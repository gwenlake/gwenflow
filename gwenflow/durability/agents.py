"""Agent side of `TemporalDurability`: activity proxies for the model and the tools, and `AgentWorkflow`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Optional, Union

from pydantic import TypeAdapter
from temporalio import workflow

from gwenflow.durability.context import context_request
from gwenflow.durability.errors import GwenflowDurabilityError
from gwenflow.exceptions import ModelRetry
from gwenflow.llms.base import ChatBase
from gwenflow.tools import BaseTool, ToolReturn
from gwenflow.tools.tool import current_run_context
from gwenflow.types import ModelResponse

if TYPE_CHECKING:
    from gwenflow.durability.temporal import TemporalDurability

_RESPONSE = TypeAdapter(ModelResponse)

MODEL_RETRY_RESULT = "gwenflow_model_retry"
"""Key of the result of a `call_tool` activity whose tool raised `ModelRetry`."""


@dataclass(kw_only=True)
class _ActivityChat(ChatBase):
    """ChatBase whose requests run as the agent's `model_request` activity."""

    target: ChatBase = None
    durability: TemporalDurability = None
    response_format: Any = None
    activity: str = "model_request"

    @classmethod
    def wrap(cls, target: ChatBase, durability: TemporalDurability, activity: str = "model_request") -> "_ActivityChat":
        if target.context_window == "auto":
            raise GwenflowDurabilityError("context_window='auto' queries the server: set an int for durable agents.")
        return cls(
            model=target.model,
            provider=target.provider,
            context_window=target.context_window,
            fallback_context_window=target.fallback_context_window,
            target=target,
            durability=durability,
            activity=activity,
        )

    async def ainvoke(self, input: Any = None, **kwargs: Any) -> ModelResponse:
        request = {
            "messages": json.loads(json.dumps(input, default=_to_jsonable)),
            "tool_names": [t.name for t in (self.tools or [])],
            "mcp_tools": [t.definition() for t in (self.tools or []) if getattr(t, "server", None)],
            "tool_choice": self.tool_choice,
            "structured_output": self.response_format is not None,
        }
        # What `prepare_tools` changed of a tool for this request (an MCP tool already travels
        # with its definition). Only then: the request of the other agents does not change.
        described = [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in (self.tools or [])
            if getattr(t, "_turn_definition", False) and not getattr(t, "server", None)
        ]
        if described:
            request["tool_definitions"] = described
        data = await workflow.execute_activity(
            self.durability._activity_name(self.activity), request, **self.durability._config_for_model(self.target)
        )
        return _RESPONSE.validate_python(data)

    def invoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        raise GwenflowDurabilityError(
            "Synchronous model calls are not possible in a workflow: use `await agent.arun()`."
        )

    def stream(self, *args: Any, **kwargs: Any):
        raise GwenflowDurabilityError("Streaming inside a workflow is not supported yet.")

    async def astream(self, *args: Any, **kwargs: Any):
        raise GwenflowDurabilityError("Streaming inside a workflow is not supported yet.")
        yield  # pragma: no cover

    def get_thinking_parts(self, response: ModelResponse):
        return self.target.get_thinking_parts(response)


@dataclass(kw_only=True)
class _ActivityTool(BaseTool):
    """Same schema as the wrapped tool; `arun` executes the `call_tool` activity."""

    durability: TemporalDurability = None
    server: Optional[str] = None

    @classmethod
    def wrap(cls, target: BaseTool, durability: TemporalDurability) -> "_ActivityTool":
        tool = cls(
            name=target.name,
            description=target.description,
            parameters=target.parameters,
            function_schema=target.function_schema,
            max_retries=target.max_retries,
            requires_approval=target.requires_approval,
            typed_schema=target.typed_schema,
            durability=durability,
        )
        tool._context_param = target._context_param  # the agent binds the run's context around the call
        return tool

    @classmethod
    def for_mcp(cls, definition: Dict[str, Any], durability: TemporalDurability) -> "_ActivityTool":
        function = {k: definition[k] for k in ("name", "description", "parameters")}
        return cls(
            name=definition["name"],
            description=definition["description"],
            parameters=definition["parameters"],
            function_schema={"type": "function", "function": function},
            durability=durability,
            server=definition["server"],
        )

    def definition(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def __post_init__(self) -> None:  # schema copied from the target, no introspection
        pass

    def _run(self, **kwargs: Any) -> Any:
        raise GwenflowDurabilityError(f"Tool {self.name!r} must be awaited (`arun`) inside a workflow.")

    async def arun(self, **kwargs: Any) -> Union[str, ToolReturn, None]:
        request = {"name": self.name, "arguments": kwargs}
        if self.server is not None:
            request["server"] = self.server
        if self.takes_context:
            # Only for a tool that takes a context: the request of the others must not
            # change, or the workflows already running would not replay.
            request["arguments"] = {k: v for k, v in kwargs.items() if k != self._context_param}
            request["context"] = context_request(current_run_context(), self.name)
        result = await workflow.execute_activity(
            self.durability._activity_name("call_tool"),
            request,
            **self.durability._config_for_tool(self.name, self._max_attempts()),
        )
        if isinstance(result, dict) and MODEL_RETRY_RESULT in result:
            raise ModelRetry(result[MODEL_RETRY_RESULT])
        if isinstance(result, dict):  # a `ToolReturn`; any other result is text
            return ToolReturn(**result)
        return result


MEMORY_PATH_ARGUMENTS = ("path", "old_path", "new_path")


@dataclass(kw_only=True)
class _MemoryTool(BaseTool):
    durability: TemporalDurability = None
    memory: Any = None

    @classmethod
    def wrap(cls, target: BaseTool, memory: Any, durability: TemporalDurability) -> "_MemoryTool":
        return cls(
            name=target.name,
            description=target.description,
            parameters=target.parameters,
            function_schema=target.function_schema,
            durability=durability,
            memory=memory,
        )

    def __post_init__(self) -> None:
        pass

    def _run(self, **kwargs: Any) -> Any:
        raise GwenflowDurabilityError(f"Tool {self.name!r} must be awaited (`arun`) inside a workflow.")

    async def arun(self, **kwargs: Any) -> Optional[str]:
        paths = [kwargs[k] for k in MEMORY_PATH_ARGUMENTS if isinstance(kwargs.get(k), str)]
        await self.durability._fetch_memory_files(self.memory, paths)
        return getattr(self.memory, self.name)(**kwargs)


class _RecordedReads:
    def __init__(self) -> None:
        self.files: Dict[str, Any] = {}

    def read(self, path: str) -> Any:
        if path not in self.files:
            raise GwenflowDurabilityError(f"Memory file {path} was not fetched by an activity.")
        return self.files[path]

    def __getattr__(self, name: str) -> Any:
        raise GwenflowDurabilityError(f"Memory store access `{name}` must run in an activity, not in a workflow.")


def _query_text(input: Any) -> Optional[str]:
    if isinstance(input, str):
        return input
    for message in reversed(input or []):
        role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if role == "user" and isinstance(content, str):
            return content
    return None


def _to_jsonable(obj: Any) -> Any:
    return obj.to_dict() if hasattr(obj, "to_dict") else str(obj)


class AgentWorkflow:
    """Optional base: declares the agents and handles tool approvals."""

    __gwenflow_agents__: ClassVar[List[Any]] = []

    def __init__(self) -> None:
        self._decisions: Dict[str, bool] = {}
        self.pending_approvals: List[Dict[str, Any]] = []

    @workflow.signal
    def approve(self, tool_call_id: str, approved: bool) -> None:
        self._decisions[tool_call_id] = approved

    @workflow.query
    def get_pending_approvals(self) -> List[Dict[str, Any]]:
        return self.pending_approvals

    async def run_agent(self, agent: Any, input: Any, timeout: Optional[timedelta] = None, deps: Any = None) -> Any:
        """Run `agent` (its per-workflow copy, see `TemporalDurability`), waiting durably on each approval.

        `deps` is given to the run and to each of its resumptions after an approval.
        """
        run_deps = {} if deps is None else {"deps": deps}
        response = await agent.arun(input, **run_deps)
        while response.pending_approvals:
            self.pending_approvals = [a.to_dict() for a in response.pending_approvals]
            ids = [a["tool_call_id"] for a in self.pending_approvals]
            await workflow.wait_condition(lambda ids=ids: all(i in self._decisions for i in ids), timeout=timeout)
            self.pending_approvals = []
            response = await agent.arun(None, approvals={i: self._decisions[i] for i in ids}, **run_deps)
        return response

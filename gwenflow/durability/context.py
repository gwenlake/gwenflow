"""The `RunContext` of a tool that runs in an activity.

The agent loop runs in the workflow and the tool in an activity, in another
process: what the tool reads of the run travels inside the activity request.
`deps`, `tool_name`, `tool_call_id`, `run_id` and `retry` do. The history and
the usage do not: reading them fails, so that a field that did not cross the
boundary is never taken for the state of the run.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable, Dict, Optional

from temporalio.exceptions import ApplicationError

from gwenflow.types import Message, RunContext

UNAVAILABLE_FIELD = "RunContextFieldUnavailable"


def _unavailable(name: str, why: str) -> ApplicationError:
    return ApplicationError(
        f"`ctx.{name}` is not available to a tool in a durable run: the tool runs in a Temporal activity, "
        f"and {why}. Put what the tool needs in `deps`.",
        type=UNAVAILABLE_FIELD,
        non_retryable=True,  # the next attempt would read it again
    )


class _UnavailableMessages(list):
    """Stands for `ctx.messages` in an activity: any read fails."""

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise _unavailable("messages", "the history is not sent to activities (it can exceed Temporal's payload limit)")

    __iter__ = __len__ = __getitem__ = __contains__ = __reversed__ = _refuse
    __eq__ = __ne__ = __add__ = __mul__ = index = count = copy = _refuse
    __hash__ = None  # as for a list

    def __repr__(self) -> str:
        return "<not available in a Temporal activity>"


class _UnavailableUsage:
    """Stands for `ctx.usage` in an activity: any read fails."""

    def __getattr__(self, name: str) -> Any:
        raise _unavailable("usage", "the usage of the run is counted in the workflow")

    def __repr__(self) -> str:
        return "<not available in a Temporal activity>"


def context_request(context: Optional[RunContext], tool_name: str) -> Dict[str, Any]:
    """What an activity is sent of the run's context, in workflow code."""
    context = context or RunContext(tool_name=tool_name)
    return {
        "deps": context.deps,
        "tool_name": context.tool_name,
        "tool_call_id": context.tool_call_id,
        "retry": context.retry,
        "run_id": context.run_id,
    }


async def activity_deps(value: Any, deps_factory: Optional[Callable[[Any], Any]]) -> Any:
    """The `deps` of an activity: what `deps_factory` makes of the value the workflow carries, or that value."""
    if deps_factory is None:
        return value
    if inspect.iscoroutinefunction(deps_factory):
        return await deps_factory(value)
    deps = await asyncio.to_thread(deps_factory, value)
    if inspect.isawaitable(deps):
        deps = await deps
    return deps


async def activity_context(
    request: Dict[str, Any], deps_factory: Optional[Callable[[Any], Any]], attempt: int
) -> RunContext:
    """The context of a tool call, rebuilt in the activity that runs it.

    `deps` is what `deps_factory` makes of the value sent by the workflow, or
    that value itself. `retry` follows the attempts of the activity, on top of
    the count the workflow sends (the calls that ended with `ModelRetry`).
    """
    return RunContext(
        deps=await activity_deps(request.get("deps"), deps_factory),
        messages=_UnavailableMessages(),
        usage=_UnavailableUsage(),
        tool_name=request.get("tool_name"),
        tool_call_id=request.get("tool_call_id"),
        retry=(request.get("retry") or 0) + max(attempt - 1, 0),
        run_id=request.get("run_id"),
    )


async def validation_context(request: Dict[str, Any], deps_factory: Optional[Callable[[Any], Any]]) -> RunContext:
    """The context of the output validators, rebuilt in the activity that runs them.

    Unlike a tool call, it carries the history: an answer is judged once, with
    the request the model just answered, which was already sent to an activity.
    """
    return RunContext(
        deps=await activity_deps(request.get("deps"), deps_factory),
        messages=[Message(**message) for message in request.get("messages") or []],
        usage=_UnavailableUsage(),
        run_id=request.get("run_id"),
    )

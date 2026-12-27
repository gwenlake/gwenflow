import inspect
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, List, Optional, TypeVar, get_origin

from gwenflow.types.message import Message
from gwenflow.types.usage import AgentUsage

DepsT = TypeVar("DepsT")


@dataclass(kw_only=True)
class RunContext(Generic[DepsT]):
    """What a tool can read about the run that calls it.

    A tool receives it when its first parameter is annotated `RunContext`
    (or `RunContext[Deps]`); the parameter is not shown to the model:

        @agent.tool
        def total_accounts(ctx: RunContext[Session], prefixes: list[str]) -> dict:
            return ctx.deps.total(prefixes)

        agent.run("...", deps=session)

    In a durable run (Temporal) the tool runs in an activity: `deps` is the
    serializable value given to the run, or what `deps_factory` makes of it,
    and `messages` and `usage` are not available (see docs/durability.md).
    """

    deps: DepsT = None
    """The object given to the run: `agent.run(..., deps=...)`."""

    messages: List[Message] = field(default_factory=list)
    """The history of the conversation when the tool is called, the call included."""

    usage: AgentUsage = field(default_factory=AgentUsage)
    """The usage of the run so far."""

    tool_name: Optional[str] = None
    tool_call_id: Optional[str] = None

    retry: int = 0
    """How many times this was tried before: 0 at first.

    For a tool: the attempts of the call that raised and were run again, plus the calls
    that ended with `ModelRetry` since the tool last succeeded in this run. For an output
    validator: the corrections already asked for."""

    run_id: Optional[str] = None


# An annotation left as text (`from __future__ import annotations`, or quoted).
_TEXT_ANNOTATION = re.compile(r"^\s*(?:\w+\.)*RunContext\s*(?:\[.*\])?\s*$", re.DOTALL)


def _is_run_context(annotation: Any) -> bool:
    if get_origin(annotation) is RunContext:
        return True
    return isinstance(annotation, type) and issubclass(annotation, RunContext)


def _resolved(func: Callable[..., Any], name: str, annotation: str) -> Any:
    """A text annotation that names a `RunContext`, resolved when it can be.

    Resolving tells this `RunContext` from another library's. An annotation that
    cannot be resolved (a deps type local to a function) is taken at its word.
    """
    try:
        return inspect.signature(func, eval_str=True).parameters[name].annotation
    except Exception:
        return RunContext


def context_parameter(func: Callable[..., Any]) -> Optional[str]:
    """The name of the parameter of `func` that takes the `RunContext`, or None.

    The context is the first parameter, and it is found by its annotation, never
    by its name: a parameter called `ctx` without the annotation is an ordinary
    argument of the tool.
    """
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return None
    parameters = [
        p
        for p in signature.parameters.values()
        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    takes = []
    for p in parameters:
        annotation = p.annotation
        if isinstance(annotation, str):
            # Only an annotation that reads as a RunContext is evaluated: the others are left alone.
            if not _TEXT_ANNOTATION.match(annotation.strip("'\"")):
                continue
            annotation = _resolved(func, p.name, annotation)
        if _is_run_context(annotation):
            takes.append(p.name)
    if not takes:
        return None
    if takes != [parameters[0].name]:
        name = getattr(func, "__name__", repr(func))
        misplaced = next(n for n in takes if n != parameters[0].name)
        raise ValueError(f"Tool '{name}': the RunContext must be the first parameter (found on '{misplaced}').")
    return takes[0]

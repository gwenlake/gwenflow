"""`dynamic_instructions`: instructions that follow the state of the run.

The function is called before every model request and what it returns is
added to the end of the system prompt for that request only.
"""

import asyncio
from dataclasses import dataclass, field

import pytest

from gwenflow import Agent, RunContext, Tool
from gwenflow.testing import ScriptedModel, tool_call
from gwenflow.types import AgentResponse

PATHS = ["run", "arun", "run_stream", "arun_stream"]
BASE = "## Instructions:\n\nYou are an accountant."


@dataclass
class Session:
    documents: list = field(default_factory=list)


def attach(ctx: RunContext[Session], name: str) -> str:
    """Attach a document."""
    ctx.deps.documents.append(name)
    return "attached"


def about_documents(ctx: RunContext[Session]):
    if not ctx.deps.documents:
        return None
    return "A document is attached: " + ", ".join(ctx.deps.documents)


async def about_documents_async(ctx: RunContext[Session]):
    return about_documents(ctx)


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


def _agent(turns, **kwargs):
    model = ScriptedModel(turns)
    return Agent(llm=model, instructions="You are an accountant.", tools=[Tool(attach)], **kwargs), model


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("function", [about_documents, about_documents_async], ids=["sync", "async"])
def test_the_prompt_of_each_turn_follows_the_state_of_the_run(path, function):
    if function is about_documents_async and path in ("run", "run_stream"):
        pytest.skip("covered by test_an_async_function_in_a_sync_run")
    agent, model = _agent([tool_call("attach", name="bilan.pdf"), "done"], dynamic_instructions=function)

    response = _run(agent, path, deps=Session())

    assert response.content == "done"
    assert model.system_prompts == [BASE, BASE + "\n\nA document is attached: bilan.pdf"]


def test_an_async_function_in_a_sync_run():
    agent, model = _agent(["done"], dynamic_instructions=about_documents_async)
    agent.run("go", deps=Session(documents=["a.pdf"]))
    assert model.system_prompts == [BASE + "\n\nA document is attached: a.pdf"]


@pytest.mark.parametrize("path", PATHS)
def test_the_instructions_of_a_turn_are_not_kept_for_the_next(path):
    turn = iter(["first", None, "third"])
    agent, model = _agent(
        [tool_call("attach", name="a"), tool_call("attach", name="b"), "done"],
        dynamic_instructions=lambda ctx: next(turn),
    )
    _run(agent, path, deps=Session())
    assert model.system_prompts == [BASE + "\n\nfirst", BASE, BASE + "\n\nthird"]


def test_the_instructions_are_not_kept_for_the_next_run():
    session = Session(documents=["a.pdf"])
    agent, model = _agent(["one", "two"], dynamic_instructions=about_documents)
    agent.run("go", deps=session)
    session.documents.clear()
    agent.run("again", deps=session)
    assert model.system_prompts == [BASE + "\n\nA document is attached: a.pdf", BASE]


def test_an_agent_without_instructions_of_its_own():
    model = ScriptedModel([tool_call("attach", name="a"), "done"])
    agent = Agent(llm=model, tools=[Tool(attach)], dynamic_instructions=lambda ctx: f"{len(ctx.deps.documents)} doc")
    agent.run("go", deps=Session())
    assert model.system_prompts == ["0 doc", "1 doc"]  # each turn its own text, nothing piles up


def test_a_fixed_system_prompt_is_completed_too():
    model = ScriptedModel(["done"])
    agent = Agent(llm=model, system_prompt="Fixed prompt.", dynamic_instructions=lambda ctx: "Today: closing.")
    agent.run("go")
    assert model.system_prompts == ["Fixed prompt.\n\nToday: closing."]


def test_the_context_holds_the_messages_and_the_deps():
    seen = []

    def look(ctx: RunContext[Session]):
        seen.append((ctx.deps, [m.role for m in ctx.messages], ctx.run_id is not None))

    agent, _ = _agent([tool_call("attach", name="a"), "done"], dynamic_instructions=look)
    session = Session()
    agent.run("go", deps=session)
    assert seen == [(session, ["user"], True), (session, ["user", "assistant", "tool"], True)]


def test_without_the_function_the_prompt_is_the_one_of_before():
    agent, model = _agent([tool_call("attach", name="a"), "done"])
    agent.run("go", deps=Session())
    assert agent.dynamic_instructions is None and model.system_prompts == [BASE, BASE]


def test_anything_but_a_text_is_refused():
    agent, _ = _agent(["done"], dynamic_instructions=lambda ctx: ["a list"])
    with pytest.raises(TypeError, match="`dynamic_instructions` must return a text or None, got list"):
        agent.run("go")


def test_an_async_function_inside_a_loop_needs_the_async_api():
    agent, _ = _agent(["done"], dynamic_instructions=about_documents_async)

    async def go():
        with pytest.raises(RuntimeError, match="an async `dynamic_instructions` runs with"):
            agent.run("go", deps=Session())

    asyncio.run(go())

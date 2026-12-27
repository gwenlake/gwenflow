"""`gwenflow.testing.ScriptedModel`: an agent runs on a script instead of a provider."""

import asyncio

import pytest

from gwenflow import Agent, Tool
from gwenflow.testing import ScriptedModel, ScriptExhaustedError, tool_call
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent


def add(a: int, b: int) -> str:
    """Add two numbers."""
    return str(a + b)


def test_a_script_of_a_tool_call_then_an_answer():
    model = ScriptedModel([tool_call("add", a=1, b=2), "It is 3."])
    response = Agent(llm=model, tools=[Tool(add)]).run("1 + 2?")

    assert response.content == "It is 3." and response.finish_reason == "stop"
    assert model.remaining == 0
    assert model.tools_offered == [["add"], ["add"]]
    assert [m.role for m in model.requests[0]] == ["user"]
    assert [m.role for m in model.requests[1]] == ["user", "assistant", "tool"]
    assert model.requests[1][-1].content == "3"
    assert response.usage.requests == 2 and response.usage.input_tokens == 20


def test_several_calls_in_a_turn_and_a_function_turn():
    def answer(messages):
        return "Results: " + ", ".join(m.content for m in messages if m.role == "tool")

    model = ScriptedModel([[tool_call("add", a=1, b=2), tool_call("add", a=2, b=2)], answer])
    assert Agent(llm=model, tools=[Tool(add)]).run("go").content == "Results: 3, 4"


def test_a_model_response_is_played_as_it_is():
    cut = ModelResponse(parts=[TextContent(content="Half an ans")], finish_reason="length", usage=RequestUsage())
    response = Agent(llm=ScriptedModel([cut])).run("go")
    assert response.finish_reason == "length" and response.content == "Half an ans"


def test_the_four_entry_points():
    assert asyncio.run(Agent(llm=ScriptedModel(["ok"])).arun("go")).content == "ok"

    items = list(Agent(llm=ScriptedModel(["a streamed answer"], chunk_size=4)).run_stream("go"))
    chunks = [i.content for i in items if getattr(i, "event_type", None) == "content"]
    assert chunks == ["a st", "ream", "ed a", "nswe", "r"] and isinstance(items[-1], AgentResponse)

    async def consume():
        return [
            i
            async for i in Agent(llm=ScriptedModel([tool_call("add", a=1, b=1), "2"]), tools=[Tool(add)]).arun_stream(
                "go"
            )
        ]

    assert asyncio.run(consume())[-1].content == "2"


def test_the_system_prompt_of_each_request_is_recorded():
    model = ScriptedModel(["ok"])
    Agent(llm=model, instructions="Be brief.").run("go")
    assert model.system_prompts == ["## Instructions:\n\nBe brief."]


def test_a_request_beyond_the_script_says_so():
    model = ScriptedModel([tool_call("add", a=1, b=2)])
    with pytest.raises(ScriptExhaustedError, match=r"The script holds 1 turn\(s\) and the agent asked for one more"):
        Agent(llm=model, tools=[Tool(add)]).run("go")


def test_a_turn_of_an_unknown_kind_says_so():
    with pytest.raises(TypeError, match="A turn of a ScriptedModel is a text"):
        Agent(llm=ScriptedModel([42])).run("go")


def test_a_teammate_plays_the_same_script():
    model = ScriptedModel([tool_call("ask_helper", task="count"), "four", "The helper says four."])
    helper = Agent(name="helper", description="Counts.", llm=model)
    lead = Agent(name="lead", llm=model, team=[helper])
    handoff = [t.name for t in lead.get_all_tools()]
    assert "ask_helper" in handoff
    assert lead.run("go").content == "The helper says four."
    assert model.remaining == 0


def test_the_settings_of_a_client_are_accepted_and_kept():
    model = ScriptedModel(["ok"], temperature=0, max_tokens=100)
    assert (model.temperature, model.max_tokens, model.seed) == (0, 100, None)
    assert Agent(llm=model).run("go").content == "ok"
    with pytest.raises(TypeError, match="ScriptedModel has no setting"):
        ScriptedModel([], no_such_setting=1)

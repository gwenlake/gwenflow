"""The controls of a run in a harness: `prepare_tools` and the output validators, named in the YAML.

The functions live in `functions/*.py` of the harness, apart from `tools/`,
whose functions are offered to the model. A definition names them
`file.function`.
"""

import asyncio
import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gwenflow import Agent, Harness
from gwenflow.harness import HarnessError, harness_json_schema
from gwenflow.llms.base import ChatBase
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent, ToolCall

PATHS = ["run", "arun", "run_stream", "arun_stream"]

TOOLS = '''
def read_document(name: str) -> str:
    """Read an attached document."""
    return f"content of {name}"


def list_accounts() -> str:
    """List the accounts."""
    return "70, 706"
'''

GATING = """
from gwenflow import RunContext


def prepare(ctx: RunContext[dict], tools: list) -> list:
    return tools if ctx.deps["documents"] else [t for t in tools if t.name != "read_document"]


def _helper():
    return None
"""

FIGURES = """
from textwrap import dedent  # an imported function is not a function of the harness

from gwenflow import ModelRetry, RunContext


def cite_figures(ctx: RunContext[dict], text: str) -> str:
    if "{F1}" not in text:
        raise ModelRetry("Cite the figure by its id {F1}.")
    return text.replace("{F1}", ctx.deps["figures"]["F1"])


async def sign(text: str) -> str:
    return text + " -- checked"


def fallback(ctx: RunContext[dict], last_text: str) -> str:
    return "No reliable answer."
"""

CONTROLS = """
name: ledger
model: gpt-5-mini
prepare_tools: gating.prepare
output_validators:
  - figures.cite_figures
  - figures.sign
output_retries: 2
on_output_invalid: figures.fallback
"""


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip())


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "ledger"
    _write(root, "harness.yaml", CONTROLS)
    _write(root, "tools/ledger.py", TOOLS)
    _write(root, "functions/gating.py", GATING)
    _write(root, "functions/figures.py", FIGURES)
    return root


def _turn(content=None, tool_calls=None):
    parts = [TextContent(content=content)] if content else []
    parts += tool_calls or []
    return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=10, output_tokens=5))


def _script(agent, turns):
    """Put `agent` on a scripted model; returns the names of the tools each request offered."""
    script = iter(turns)
    offered = []

    def invoke(input=None, **kw):
        offered.append(sorted(t.name for t in agent.llm.tools or []))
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
    agent.llm = llm
    return offered


def _run(agent, path, task="Result?", **kwargs):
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


def _deps(documents=False):
    return {"documents": ["a.pdf"] if documents else [], "figures": {"F1": "1 250 €"}}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_the_functions_folder_is_read_apart_from_the_tools(root):
    harness = Harness.load(root)

    assert sorted(harness.functions) == ["figures.cite_figures", "figures.fallback", "figures.sign", "gating.prepare"]
    assert sorted(t.name for t in harness.tools) == ["list_accounts", "read_document"]  # no function is a tool


def test_the_definition_sets_the_controls_of_the_agent(root):
    harness = Harness.load(root)
    agent = harness.build_agent()

    assert agent.prepare_tools is harness.functions["gating.prepare"]
    assert agent.output_validators == [harness.functions["figures.cite_figures"], harness.functions["figures.sign"]]
    assert agent.output_retries == 2
    assert agent.on_output_invalid is harness.functions["figures.fallback"]


def test_a_harness_without_controls_builds_the_same_agent_as_before(tmp_path):
    _write(tmp_path, "harness.yaml", "name: plain\nmodel: gpt-5-mini\n")
    _write(tmp_path, "tools/ledger.py", TOOLS)
    harness = Harness.load(tmp_path)
    agent = harness.build_agent()
    plain = Agent(llm=agent.llm)

    assert harness.functions == {}
    assert agent.prepare_tools is None and agent.on_output_invalid is None
    assert agent.output_validators == [] and agent.output_retries == plain.output_retries


def test_a_function_is_named_alone_when_one_file_only_defines_it(root):
    _write(root, "harness.yaml", "model: gpt-5-mini\nprepare_tools: prepare\noutput_validators: sign\n")
    harness = Harness.load(root)
    agent = harness.build_agent()

    assert agent.prepare_tools is harness.functions["gating.prepare"]
    assert agent.output_validators == [harness.functions["figures.sign"]]  # one name, written without a list


@pytest.mark.parametrize(
    "definition, message",
    [
        ("prepare_tools: gating.missing", r"harness.yaml: prepare_tools: no function 'gating.missing'.*gating.prepare"),
        ("output_validators: [figures.sign, nope]", r"harness.yaml: output_validators: no function 'nope'"),
        ("on_output_invalid: nope", r"harness.yaml: on_output_invalid: no function 'nope'"),
        ("prepare_tools: gating._helper", r"no function 'gating._helper'"),  # private
        ("output_validators: figures.dedent", r"no function 'figures.dedent'"),  # imported
        ("prepare_tools: read_document", r"no function 'read_document'"),  # a tool is not a function
        ("output_retries: -1", r"output_retries"),
        ("output_validator: figures.sign", r"output_validator"),  # unknown key
    ],
)
def test_a_wrong_definition_is_refused_when_the_harness_is_loaded(root, definition, message):
    _write(root, "harness.yaml", f"model: gpt-5-mini\n{definition}\n")
    with pytest.raises(HarnessError, match=message):
        Harness.load(root)


def test_a_name_defined_by_two_files_must_name_its_file(root):
    _write(root, "functions/other.py", "def sign(text: str) -> str:\n    return text\n")
    _write(root, "harness.yaml", "model: gpt-5-mini\noutput_validators: [sign]\n")
    with pytest.raises(HarnessError, match=r"several functions are named 'sign'.*figures.sign.*other.sign"):
        Harness.load(root)

    _write(root, "harness.yaml", "model: gpt-5-mini\noutput_validators: [other.sign]\n")
    assert Harness.load(root).build_agent().output_validators[0]("x") == "x"


def test_a_harness_without_a_functions_folder_says_so(tmp_path):
    _write(tmp_path, "harness.yaml", "model: gpt-5-mini\nprepare_tools: gating.prepare\n")
    with pytest.raises(HarnessError, match=r"the harness has no functions/\*\.py"):
        Harness.load(tmp_path)


def test_a_functions_file_that_fails_to_import_is_named(root):
    _write(root, "functions/broken.py", "import a_module_that_does_not_exist\n")
    with pytest.raises(HarnessError, match=r"functions/broken.py: ModuleNotFoundError"):
        Harness.load(root)


def test_an_agent_file_cannot_name_functions(tmp_path):
    _write(tmp_path, "agent.yaml", "model: gpt-5-mini\noutput_validators: [figures.sign]\n")
    with pytest.raises(HarnessError, match=r"agent.yaml: .*`functions/` folder of a harness directory"):
        Harness.from_file(tmp_path / "agent.yaml")

    _write(tmp_path, "agent.yaml", "model: gpt-5-mini\noutput_retries: 3\n")  # no function to find: accepted
    agent = Harness.from_file(tmp_path / "agent.yaml").build_agent(output_validators=[lambda text: text])
    assert agent.output_retries == 3


def test_what_the_code_passes(root):
    harness = Harness.load(root)

    def mine(text):
        return text

    agent = harness.build_agent(prepare_tools=None, output_validators=[mine], output_retries=0)

    assert agent.prepare_tools is None and agent.output_retries == 0  # the code wins
    # Validators are added after those of the harness, as tools are.
    assert agent.output_validators == [
        harness.functions["figures.cite_figures"],
        harness.functions["figures.sign"],
        mine,
    ]
    assert len(harness.build_agent().output_validators) == 2  # each agent has its own list


def test_the_schema_and_the_check_command_know_the_controls(root):
    from click.testing import CliRunner

    from gwenflow.cli import main

    assert {"prepare_tools", "output_validators", "output_retries", "on_output_invalid"} <= set(
        harness_json_schema()["properties"]
    )
    schema = json.loads(CliRunner().invoke(main, ["harness", "schema"]).output)
    assert schema["properties"]["output_retries"]["anyOf"][0]["minimum"] == 0

    result = CliRunner().invoke(main, ["harness", "check", str(root)])
    assert result.exit_code == 0, result.output
    assert "gating.prepare" in result.output and "figures.cite_figures, figures.sign" in result.output


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_prepare_tools_of_a_harness_chooses_the_tools_of_each_turn(root, path):
    harness = Harness.load(root)

    agent = harness.build_agent()
    offered = _script(agent, [_turn("{F1}")])
    _run(agent, path, deps=_deps(documents=False))
    assert offered == [["list_accounts"]]

    agent = harness.build_agent()
    offered = _script(agent, [_turn("{F1}")])
    _run(agent, path, deps=_deps(documents=True))
    assert offered == [["list_accounts", "read_document"]]


@pytest.mark.parametrize("path", PATHS)
def test_output_validators_of_a_harness_check_the_answer(root, path):
    agent = Harness.load(root).build_agent()
    _script(agent, [_turn("Result: 1 250 €."), _turn("Result: {F1}.")])

    response = _run(agent, path, deps=_deps())

    assert response.finish_reason == "stop"
    assert response.content == "Result: 1 250 €. -- checked"  # corrected, substituted, then signed


@pytest.mark.parametrize("path", PATHS)
def test_on_output_invalid_of_a_harness_supplies_the_text(root, path):
    agent = Harness.load(root).build_agent()
    _script(agent, [_turn("bad")] * 3)  # the answer and `output_retries: 2` corrections

    response = _run(agent, path, deps=_deps())

    assert response.finish_reason == "output_invalid"
    assert response.content == "No reliable answer."
    assert (
        agent.llm.invoke.call_count
        + agent.llm.ainvoke.call_count
        + agent.llm.stream.call_count
        + (agent.llm.astream.call_count)
        == 3
    )


# ---------------------------------------------------------------------------
# Subagents
# ---------------------------------------------------------------------------

REVIEWER = """
---
description: Reviews a figure.
tools: [read_document, list_accounts]
prepare_tools: gating.prepare
output_validators: [figures.cite_figures]
output_retries: 0
---
You review figures.
"""


def test_a_subagent_sets_its_own_controls(root):
    _write(root, "harness.yaml", "name: lead\nmodel: gpt-5-mini\n")
    _write(root, "subagents/reviewer/AGENT.md", REVIEWER)
    harness = Harness.load(root)
    lead = harness.build_agent()
    (reviewer,) = lead.team

    assert lead.prepare_tools is None and lead.output_validators == []
    assert reviewer.prepare_tools is harness.functions["gating.prepare"]
    assert reviewer.output_validators == [harness.functions["figures.cite_figures"]]
    assert reviewer.output_retries == 0 and reviewer.on_output_invalid is None


def test_a_subagent_runs_with_its_controls_and_the_deps_of_the_run(root):
    _write(root, "harness.yaml", "name: lead\nmodel: gpt-5-mini\n")
    _write(root, "subagents/reviewer/AGENT.md", REVIEWER)
    lead = Harness.load(root).build_agent()
    offered = _script(lead.team[0], [_turn("Result: {F1}.")])
    # A handoff runs on a clone of the member, with a copy of its model: keep the one the script watches.
    type(lead.team[0].llm).__copy__ = lambda self: self
    ask = ToolCall(id="h1", name="ask_reviewer", arguments='{"task": "Result?"}')
    _script(lead, [_turn(tool_calls=[ask]), _turn("Done.")])

    response = lead.run("Result?", deps=_deps(documents=False))

    assert offered == [["list_accounts"]]  # the reviewer's `prepare_tools` read the deps of the run
    assert next(m for m in response.messages if m.role == "tool").content == "Result: 1 250 €."


def test_a_wrong_subagent_definition_names_its_file(root):
    _write(root, "harness.yaml", "name: lead\nmodel: gpt-5-mini\n")
    _write(root, "subagents/reviewer/AGENT.md", REVIEWER.replace("gating.prepare", "gating.nope"))
    with pytest.raises(HarnessError, match=r"subagents/reviewer/AGENT.md: prepare_tools: no function 'gating.nope'"):
        Harness.load(root)


# ---------------------------------------------------------------------------
# output_history
# ---------------------------------------------------------------------------


def test_the_definition_sets_what_the_history_keeps(root):
    assert Harness.load(root).build_agent().output_history == "returned"  # not set: the default of `Agent`

    _write(root, "harness.yaml", CONTROLS + "output_history: model\n")
    harness = Harness.load(root)
    assert harness.build_agent().output_history == "model"
    assert harness.build_agent(output_history="returned").output_history == "returned"  # the code wins

    _write(root, "harness.yaml", "model: gpt-5-mini\noutput_history: raw\n")
    with pytest.raises(HarnessError, match="output_history"):
        Harness.load(root)

    assert "output_history" in harness_json_schema()["properties"]


def test_a_subagent_sets_what_its_history_keeps(root):
    _write(root, "harness.yaml", "name: lead\nmodel: gpt-5-mini\n")
    _write(root, "subagents/reviewer/AGENT.md", REVIEWER.replace("output_retries: 0", "output_history: model"))
    lead = Harness.load(root).build_agent()
    assert lead.team[0].output_history == "model" and lead.output_history == "returned"


@pytest.mark.parametrize("path", PATHS)
def test_a_harness_agent_keeps_the_models_text_in_its_history(root, path):
    _write(root, "harness.yaml", CONTROLS + "output_history: model\n")
    agent = Harness.load(root).build_agent()
    _script(agent, [_turn("Result: {F1}.")])

    response = _run(agent, path, deps=_deps())

    assert response.content == "Result: 1 250 €. -- checked"
    assert agent.history.messages[-1].content == "Result: {F1}."


# ---------------------------------------------------------------------------
# dynamic_instructions, and a harness run on the scripted model of gwenflow.testing
# ---------------------------------------------------------------------------

NOTES = """
from gwenflow import RunContext


def about_documents(ctx: RunContext[dict]):
    return "A document is attached." if ctx.deps["documents"] else None
"""


def test_the_definition_names_the_instructions_of_each_turn(root):
    from gwenflow.testing import ScriptedModel

    _write(root, "functions/notes.py", NOTES)
    _write(
        root,
        "harness.yaml",
        CONTROLS + "instructions: You are an accountant.\ndynamic_instructions: notes.about_documents\n",
    )
    harness = Harness.load(root)
    assert harness.config.dynamic_instructions == "notes.about_documents"
    assert "dynamic_instructions" in harness_json_schema()["properties"]

    model = ScriptedModel(["Result: {F1}.", "Result: {F1}."])
    agent = harness.build_agent(llm=model)
    assert agent.dynamic_instructions is harness.functions["notes.about_documents"]

    agent.run("go", deps=_deps(documents=True))
    agent.run("again", deps=_deps())
    with_document, without = model.system_prompts
    assert with_document.endswith("A document is attached.") and with_document.startswith(without)
    assert "A document is attached." not in without

    replaced = harness.build_agent(llm=ScriptedModel([]), dynamic_instructions=lambda ctx: "x")  # the code wins
    assert replaced.dynamic_instructions is not harness.functions["notes.about_documents"]


def test_an_unknown_instructions_function_is_refused(root):
    _write(root, "harness.yaml", "model: gpt-5-mini\ndynamic_instructions: notes.nowhere\n")
    with pytest.raises(HarnessError, match="dynamic_instructions"):
        Harness.load(root)


def test_a_harness_with_model_settings_loads_on_a_scripted_model(root):
    from gwenflow.testing import ScriptedModel

    _write(
        root,
        "harness.yaml",
        """
        name: ledger
        model: gpt-5-mini
        instructions: You are an accountant.
        model_settings:
          temperature: 0
          max_tokens: 800
          top_p: 0.9
        capabilities:
          - Thinking: {effort: none}
        """,
    )
    model = ScriptedModel(["Done."])
    agent = Harness.load(root).build_agent(llm=model)

    assert agent.run("go").content == "Done."
    assert (agent.llm.temperature, agent.llm.max_tokens, agent.llm.top_p) == (0, 800, 0.9)
    assert agent.llm.reasoning_effort == "none"
    assert model.requests and model.remaining == 0  # the copy the harness runs on plays the same script
    assert model.temperature is None  # the model given in code is not changed

    _write(root, "harness.yaml", "model: gpt-5-mini\nmodel_settings: {no_such_setting: 1}\n")
    with pytest.raises(HarnessError, match="no_such_setting"):
        Harness.load(root).build_agent(llm=ScriptedModel([]))

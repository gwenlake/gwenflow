"""Output validators: checks on the final answer that can rewrite it or send it back to the model.

A validator returns the answer (rewritten or not) or raises `ModelRetry`, whose
message the model reads as a correction request. After `output_retries`
corrections a refused answer ends the run with `finish_reason == "output_invalid"`.
In a stream, the text of an answer is held until it passes: no part of a
refused answer is ever emitted. `ModelRetry` raised by a tool is the result of
the tool call.
"""

import asyncio
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel
from tenacity import wait_none

from gwenflow import Agent, ModelRetry, RunContext, Tool
from gwenflow.llms.base import ChatBase
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent, ToolCall


@dataclass
class Session:
    figures: dict = field(default_factory=lambda: {"F1": "1 250 €"})
    seen: list = field(default_factory=list)


def _turn(content=None, tool_calls=None):
    parts = [TextContent(content=content)] if content else []
    parts += tool_calls or []
    return ModelResponse(
        parts=parts,
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=RequestUsage(input_tokens=10, output_tokens=5),
    )


def _agent(turns, **kwargs):
    """An agent on a scripted model; `agent.requests` records the messages of each request."""
    script = iter(turns)
    requests = []

    def invoke(input=None, **kw):
        requests.append(input)
        return next(script)

    async def ainvoke(input=None, **kw):
        return invoke(input)

    def stream(input=None, **kw):
        turn = invoke(input)
        text = turn.content or ""
        for start in range(0, len(text), 8):  # several chunks, as a provider streams them
            yield ModelResponse(parts=[TextContent(content=text[start : start + 8])])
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

    agent = Agent(llm=llm, **kwargs)
    agent.requests = requests
    return agent


def _run(agent, path, task="Quel est le résultat ?", **kwargs):
    """The response of a run, with `response.emitted`: the events the caller received while it ran."""
    if path == "run":
        response = agent.run(task, **kwargs)
        response.emitted = list(response.events)
        return response
    if path == "arun":
        response = asyncio.run(agent.arun(task, **kwargs))
        response.emitted = list(response.events)
        return response
    if path == "run_stream":
        items = list(agent.run_stream(task, **kwargs))
    else:

        async def consume():
            return [item async for item in agent.arun_stream(task, **kwargs)]

        items = asyncio.run(consume())
    response = items[-1]
    assert isinstance(response, AgentResponse)
    response.emitted = items[:-1]
    return response


def _texts(events):
    return [e.content for e in events if getattr(e, "event_type", None) == "content"]


def _said(response):
    """All the answer text the caller was shown, in the events of the response and as they were emitted."""
    emitted, recorded = "".join(_texts(response.emitted)), "".join(_texts(response.events))
    assert emitted == recorded
    return emitted


def _last_request_roles(agent):
    return [m["role"] if isinstance(m, dict) else m.role for m in agent.requests[-1]]


PATHS = ["run", "arun", "run_stream", "arun_stream"]
BAD = "Le résultat est de 1 250 €."
GOOD = "Le résultat est de {F1}."
FINAL = "Le résultat est de 1 250 € [F1]."


def cite_figures(ctx: RunContext[Session], text: str) -> str:
    """Figures are cited by id, never typed; the ids are then replaced by the figures."""
    ctx.deps.seen.append((ctx.retry, text))
    if "{F1}" not in text:
        raise ModelRetry("Corrige la réponse : cite le chiffre par son identifiant {F1}.")
    return text.replace("{F1}", ctx.deps.figures["F1"] + " [F1]")


async def acite_figures(ctx: RunContext[Session], text: str) -> str:
    await asyncio.sleep(0)
    return cite_figures(ctx, text)


VALIDATORS = {"sync": cite_figures, "async": acite_figures}


# ---------------------------------------------------------------------------
# Text answers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", VALIDATORS)
def test_a_validator_rewrites_the_answer(path, kind):
    agent = _agent([_turn(GOOD)], output_validators=[VALIDATORS[kind]])

    response = _run(agent, path, deps=Session())

    assert response.finish_reason == "stop"
    assert response.content == FINAL
    assert _said(response) == FINAL  # the text as rewritten, never the text as the model wrote it
    assert agent.history.messages[-1].content == FINAL  # the conversation keeps what the user was given
    assert response.messages[-1].content == FINAL


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("kind", VALIDATORS)
def test_a_refused_answer_is_sent_back_and_the_correction_accepted(path, kind):
    session = Session()
    agent = _agent([_turn(BAD), _turn(GOOD)], output_validators=[VALIDATORS[kind]])

    response = _run(agent, path, deps=session)

    assert response.finish_reason == "stop"
    assert response.content == FINAL
    assert _said(response) == FINAL  # no part of the refused answer was emitted
    assert len(agent.requests) == 2
    assert response.usage.input_tokens == 20 and response.usage.output_tokens == 10  # the correction is counted
    # The model reads its refused answer, then the correction request.
    assert _last_request_roles(agent)[-3:] == ["user", "assistant", "user"]
    correction = agent.requests[-1][-1]
    assert "cite le chiffre" in (correction["content"] if isinstance(correction, dict) else correction.content)
    assert session.seen == [(0, BAD), (1, GOOD)]  # ctx.retry counts the corrections asked


@pytest.mark.parametrize("path", PATHS)
def test_an_answer_refused_to_the_end_ends_the_run_as_output_invalid(path):
    agent = _agent([_turn(BAD), _turn(BAD), _turn(BAD)], output_validators=[cite_figures], output_retries=2)

    response = _run(agent, path, deps=Session())

    assert response.finish_reason == "output_invalid"  # the caller can tell it from a valid answer
    assert response.content is None
    assert _said(response) == ""  # nothing of the refused answers reached the caller
    assert len(agent.requests) == 3  # the answer and two corrections
    assert response.usage.input_tokens == 30
    assert response.usage.requests == 3


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_on_output_invalid_supplies_the_text_given_to_the_user(path, is_async):
    calls = []

    def fallback(ctx: RunContext[Session], last_text: str) -> str:
        calls.append((ctx.deps, ctx.retry, last_text))
        return "Je ne peux pas répondre de façon fiable."

    async def afallback(ctx: RunContext[Session], last_text: str) -> str:
        return fallback(ctx, last_text)

    session = Session()
    agent = _agent(
        [_turn(BAD), _turn(BAD)],
        output_validators=[cite_figures],
        output_retries=1,
        on_output_invalid=afallback if is_async else fallback,
    )

    response = _run(agent, path, deps=session)

    assert response.finish_reason == "output_invalid"
    assert response.content == "Je ne peux pas répondre de façon fiable."
    assert _said(response) == "Je ne peux pas répondre de façon fiable."
    assert calls == [(session, 1, BAD)]
    assert agent.history.messages[-1].content == "Je ne peux pas répondre de façon fiable."


@pytest.mark.parametrize("path", PATHS)
def test_zero_retries_refuses_at_once(path):
    agent = _agent([_turn(BAD)], output_validators=[cite_figures], output_retries=0)
    response = _run(agent, path, deps=Session())
    assert response.finish_reason == "output_invalid"
    assert len(agent.requests) == 1


@pytest.mark.parametrize("path", PATHS)
def test_validators_run_in_order_and_each_receives_the_previous_result(path):
    agent = _agent(
        [_turn("a")],
        output_validators=[lambda text: text + "b", lambda ctx, text: text + "c", lambda text: text + "d"],
    )
    assert _run(agent, path).content == "abcd"


@pytest.mark.parametrize("path", PATHS)
def test_a_validator_reads_deps_and_messages(path):
    seen = []

    def check(ctx: RunContext[Session], text: str) -> str:
        seen.append((ctx.deps, [m.role for m in ctx.messages], ctx.run_id, ctx.tool_name))
        return text

    session = Session()
    response = _run(_agent([_turn("ok")], output_validators=[check]), path, deps=session)

    assert seen == [(session, ["user", "assistant"], response.run_id, None)]


def test_the_decorator_registers_a_validator():
    agent = _agent([_turn("ok")])

    @agent.output_validator
    def shout(text: str) -> str:
        return text.upper()

    assert agent.run("go").content == "OK"


@pytest.mark.parametrize("path", PATHS)
def test_a_text_validator_must_return_text(path):
    agent = _agent([_turn("ok")], output_validators=[lambda text: 42])
    with pytest.raises(TypeError, match="must return text"):
        _run(agent, path)


def test_an_async_validator_in_a_synchronous_run_inside_an_event_loop_says_what_to_call():
    agent = _agent([_turn(GOOD)], output_validators=[acite_figures])

    async def inside_a_loop():
        return agent.run("go", deps=Session())

    with pytest.raises(RuntimeError, match="async output validator"):
        asyncio.run(inside_a_loop())


# ---------------------------------------------------------------------------
# Turns that call tools
# ---------------------------------------------------------------------------


def lookup(account: str) -> str:
    """Look an account up."""
    return "F1"


LOOKUP = ToolCall(id="c1", name="lookup", arguments='{"account": "70"}')


@pytest.mark.parametrize("path", PATHS)
def test_a_turn_that_calls_tools_is_not_validated(path):
    session = Session()
    agent = _agent(
        [_turn("Je cherche le compte 70.", tool_calls=[LOOKUP]), _turn(GOOD)],
        tools=[Tool(lookup)],
        output_validators=[cite_figures],
    )

    response = _run(agent, path, deps=session)

    assert session.seen == [(0, GOOD)]  # the final answer only
    assert response.content == FINAL
    # The text of the tool turn is shown, before the tool events; the answer after them.
    kinds = [e.event_type for e in response.emitted if e.event_type in ("content", "tool_started", "tool_completed")]
    assert kinds == ["content", "tool_started", "tool_completed", "content"]
    assert _texts(response.emitted) == ["Je cherche le compte 70.", FINAL]


@pytest.mark.parametrize("path", PATHS)
def test_tools_can_be_called_during_a_correction(path):
    agent = _agent(
        [_turn(BAD), _turn(tool_calls=[LOOKUP]), _turn(GOOD)],
        tools=[Tool(lookup)],
        output_validators=[cite_figures],
    )
    response = _run(agent, path, deps=Session())
    assert response.finish_reason == "stop"
    assert response.content == FINAL
    assert [m.content for m in response.messages if m.role == "tool"] == ["F1"]


@pytest.mark.parametrize("path", PATHS)
def test_corrections_count_against_max_turns(path):
    agent = _agent([_turn(BAD), _turn(BAD)], output_validators=[cite_figures], output_retries=5, max_turns=2)
    response = _run(agent, path, deps=Session())
    assert response.finish_reason == "max_turns"
    assert response.content is None
    assert _said(response) == ""
    assert len(agent.requests) == 2


# ---------------------------------------------------------------------------
# Structured answers
# ---------------------------------------------------------------------------


class Result(BaseModel):
    amount: int
    source: str = ""


def check_result(ctx: RunContext[Session], result: Result) -> Result:
    ctx.deps.seen.append((ctx.retry, result))
    if result.amount < 0:
        raise ModelRetry("The amount cannot be negative.")
    return result.model_copy(update={"source": "ledger"})


@pytest.mark.parametrize("path", PATHS)
def test_with_a_response_model_the_validator_receives_and_returns_the_parsed_object(path):
    session = Session()
    agent = _agent([_turn('{"amount": 1250}')], response_model=Result, output_validators=[check_result])

    response = _run(agent, path, deps=session)

    assert session.seen == [(0, Result(amount=1250))]
    assert response.parsed == Result(amount=1250, source="ledger")
    assert response.content == '{"amount":1250,"source":"ledger"}'  # the text follows the object
    assert _said(response) == response.content


@pytest.mark.parametrize("path", PATHS)
def test_with_a_response_model_a_refused_object_is_corrected(path):
    agent = _agent(
        [_turn('{"amount": -5}'), _turn('{"amount": 5}')], response_model=Result, output_validators=[check_result]
    )
    response = _run(agent, path, deps=Session())
    assert response.finish_reason == "stop"
    assert response.parsed == Result(amount=5, source="ledger")
    assert "-5" not in _said(response)


@pytest.mark.parametrize("path", PATHS)
def test_with_a_response_model_an_object_refused_to_the_end_is_not_returned(path):
    agent = _agent(
        [_turn('{"amount": -5}'), _turn('{"amount": -6}')],
        response_model=Result,
        output_validators=[check_result],
        output_retries=1,
    )
    response = _run(agent, path, deps=Session())
    assert response.finish_reason == "output_invalid"
    assert response.parsed is None and response.content is None
    assert _said(response) == ""


@pytest.mark.parametrize("path", PATHS)
def test_an_answer_that_never_matches_the_schema_is_refused_when_there_are_validators(path):
    """Without validators such an answer is returned unparsed, as before; with them it would escape the check."""
    turns = [_turn("pas du JSON")] * 4  # the answer and the three schema retries
    ran = []
    agent = _agent(list(turns), response_model=Result, output_validators=[lambda result: ran.append(result) or result])
    response = _run(agent, path)
    assert response.finish_reason == "output_invalid"
    assert ran == [] and response.parsed is None and response.content is None

    plain = _run(_agent(list(turns), response_model=Result), path)
    assert plain.finish_reason == "stop" and plain.content == "pas du JSON"


# ---------------------------------------------------------------------------
# Without validators nothing changes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["run_stream", "arun_stream"])
def test_without_validators_the_text_streams_chunk_by_chunk(path):
    response = _run(_agent([_turn(BAD)]), path)
    assert _texts(response.emitted) == [BAD[i : i + 8] for i in range(0, len(BAD), 8)]
    assert response.content == BAD and response.finish_reason == "stop"


@pytest.mark.parametrize("path", ["run_stream", "arun_stream"])
def test_with_validators_the_answer_is_emitted_once_it_passed(path):
    response = _run(_agent([_turn(GOOD)], output_validators=[cite_figures]), path, deps=Session())
    assert _texts(response.emitted) == [FINAL]


# ---------------------------------------------------------------------------
# Teammates
# ---------------------------------------------------------------------------


def test_a_teammate_whose_answer_is_refused_reports_a_failure():
    member = _agent([_turn(BAD)], name="ledger", output_validators=[cite_figures], output_retries=0)
    ask = ToolCall(id="h1", name="ask_ledger", arguments='{"task": "Résultat ?"}')
    lead = _agent([_turn(tool_calls=[ask]), _turn("Indisponible.")], name="lead", team=[member])

    response = lead.run("Résultat ?", deps=Session())

    tool_message = next(m for m in response.messages if m.role == "tool")
    assert tool_message.content == "[handoff failed] The 'ledger' agent's answer was refused by its output validation."
    assert BAD not in tool_message.content


# ---------------------------------------------------------------------------
# ModelRetry raised by a tool
# ---------------------------------------------------------------------------


@pytest.fixture
def no_wait(monkeypatch):
    monkeypatch.setattr("gwenflow.tools.tool.wait_exponential", lambda **kwargs: wait_none())


def _total_tool(is_async, calls):
    def total(ctx: RunContext, prefix: str) -> str:
        """Total of the accounts with a prefix."""
        calls.append((prefix, ctx.retry))
        if not prefix.isdigit():
            raise ModelRetry("`prefix` is an account number prefix, digits only. Call the tool again.")
        return "1250"

    async def atotal(ctx: RunContext, prefix: str) -> str:
        """Total of the accounts with a prefix."""
        return total(ctx, prefix)

    return Tool(atotal if is_async else total, name="total")


def _call(call_id, prefix):
    return ToolCall(id=call_id, name="total", arguments=f'{{"prefix": "{prefix}"}}')


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_model_retry_in_a_tool_is_the_result_of_the_call(path, is_async, no_wait):
    calls = []
    turns = [
        _turn(tool_calls=[_call("c1", "ventes")]),
        _turn(tool_calls=[_call("c2", "produits")]),
        _turn(tool_calls=[_call("c3", "70")]),
        _turn(tool_calls=[_call("c4", "x")]),
        _turn("1250"),
    ]
    agent = _agent(turns, tools=[_total_tool(is_async, calls)])

    response = _run(agent, path)

    retry = "`prefix` is an account number prefix, digits only. Call the tool again."
    # The message alone, without the "Error executing tool" wrapper of a failure.
    assert [m.content for m in response.messages if m.role == "tool"] == [retry, retry, "1250", retry]
    # One execution per call (the tool is not run again in place), and `retry` counts
    # the calls sent back since the tool last succeeded.
    assert calls == [("ventes", 0), ("produits", 1), ("70", 2), ("x", 0)]
    assert response.finish_reason == "stop"


@pytest.mark.parametrize("path", PATHS)
def test_model_retry_in_a_tool_without_a_context(path, no_wait):
    ran = []

    def total(prefix: str) -> str:
        """Total of the accounts with a prefix."""
        ran.append(prefix)
        raise ModelRetry("Use digits.")

    agent = _agent([_turn(tool_calls=[_call("c1", "ventes")]), _turn("ok")], tools=[Tool(total)])
    response = _run(agent, path)
    assert [m.content for m in response.messages if m.role == "tool"] == ["Use digits."]
    assert ran == ["ventes"]


def test_a_failing_tool_is_still_retried_in_place(no_wait):
    """`ModelRetry` aside, the retries of a tool are unchanged."""
    ran = []

    def total(prefix: str) -> str:
        """Total of the accounts with a prefix."""
        ran.append(prefix)
        raise RuntimeError("ledger unavailable")

    agent = _agent([_turn(tool_calls=[_call("c1", "70")]), _turn("ok")], tools=[Tool(total)])
    response = agent.run("go")
    assert ran == ["70", "70", "70"]
    assert next(m for m in response.messages if m.role == "tool").content.startswith("Error executing tool 'total'")


# ---------------------------------------------------------------------------
# output_history: which text of an accepted answer the history keeps
# ---------------------------------------------------------------------------

MODES = ["returned", "model"]
FOLLOW_UP = "Et hors taxes, c'est toujours {F1}."


def _content(message):
    return message["content"] if isinstance(message, dict) else message.content


def _role(message):
    return message["role"] if isinstance(message, dict) else message.role


def _assistant_texts(messages):
    return [_content(m) for m in messages if _role(m) == "assistant"]


def test_the_history_keeps_what_the_caller_was_given_by_default():
    assert _agent([]).output_history == "returned"


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("mode", MODES)
def test_the_next_turn_reads_the_text_the_mode_keeps(path, mode):
    """A validator that renders placeholders: with "model", the model keeps reading its own form."""
    session = Session()
    agent = _agent([_turn(GOOD), _turn(FOLLOW_UP)], output_validators=[cite_figures], output_history=mode)

    first = _run(agent, path, deps=session)
    second = _run(agent, path, task="Et hors taxes ?", deps=session)

    kept = GOOD if mode == "model" else FINAL
    # The caller receives the validators' result in both modes.
    assert first.content == FINAL and _said(first) == FINAL
    assert second.content == "Et hors taxes, c'est toujours 1 250 € [F1]."
    # What the model reads of its first answer when it writes the second.
    assert _assistant_texts(agent.requests[1]) == [kept]
    # `response.messages` holds the message of the history: it differs from `response.content` with "model".
    assert first.messages[-1].content == kept
    assert len(agent.requests) == 2  # no correction was needed in either mode


@pytest.mark.parametrize("path", ["run_stream", "arun_stream"])
def test_a_stream_emits_the_rewritten_text_once_whatever_the_history_keeps(path):
    agent = _agent([_turn(GOOD)], output_validators=[cite_figures], output_history="model")
    response = _run(agent, path, deps=Session())
    assert _texts(response.emitted) == [FINAL]  # nothing of the model's raw text
    assert agent.history.messages[-1].content == GOOD


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("fallback", [None, lambda ctx, last: "Je ne peux pas répondre."], ids=["bare", "fallback"])
def test_a_refused_answer_leaves_the_same_history_in_both_modes(path, fallback):
    histories, contents = [], []
    for mode in MODES:
        agent = _agent(
            [_turn(BAD), _turn(BAD)],
            output_validators=[cite_figures],
            on_output_invalid=fallback,
            output_history=mode,
        )
        response = _run(agent, path, deps=Session())
        assert response.finish_reason == "output_invalid"
        histories.append([(m.role, m.content) for m in agent.history.messages])
        contents.append(response.content)

    assert histories[0] == histories[1] and contents[0] == contents[1]
    if fallback is not None:  # the history shows the text that was given, never the refused answer as the last word
        assert histories[0][-1] == ("assistant", "Je ne peux pas répondre.")


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("mode", MODES)
def test_with_a_response_model_the_history_keeps_the_structured_text_of_the_mode(path, mode):
    agent = _agent(
        [_turn('{"amount": 1250}')], response_model=Result, output_validators=[check_result], output_history=mode
    )

    response = _run(agent, path, deps=Session())

    assert response.parsed == Result(amount=1250, source="ledger")  # the validators' result, in both modes
    assert response.content == '{"amount":1250,"source":"ledger"}'
    kept = '{"amount": 1250}' if mode == "model" else '{"amount":1250,"source":"ledger"}'
    assert agent.history.messages[-1].content == kept


@pytest.mark.parametrize("path", PATHS)
def test_after_a_correction_the_history_keeps_the_accepted_answer_as_the_model_wrote_it(path):
    agent = _agent([_turn(BAD), _turn(GOOD)], output_validators=[cite_figures], output_history="model")
    response = _run(agent, path, deps=Session())
    assert response.content == FINAL
    assert _assistant_texts(agent.history.messages) == [BAD, GOOD]


def test_without_validators_the_setting_changes_nothing():
    for mode in MODES:
        agent = _agent([_turn("ok")], output_history=mode)
        assert agent.run("go").content == "ok" and agent.history.messages[-1].content == "ok"


def test_an_unknown_output_history_is_refused_when_the_agent_is_built():
    with pytest.raises(ValueError, match=r"`output_history` is 'raw': it is 'returned' \(the default\) or 'model'"):
        _agent([], output_history="raw")


# ---------------------------------------------------------------------------
# response.output_retries: the corrections the validators asked for
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PATHS)
def test_the_response_counts_the_corrections(path):
    accepted = _run(_agent([_turn(GOOD)], output_validators=[cite_figures]), path, deps=Session())
    corrected = _run(
        _agent([_turn(BAD), _turn(BAD), _turn(GOOD)], output_validators=[cite_figures], output_retries=3),
        path,
        deps=Session(),
    )
    refused = _run(_agent([_turn(BAD), _turn(BAD)], output_validators=[cite_figures]), path, deps=Session())

    assert accepted.output_retries == 0
    assert corrected.output_retries == 2 and corrected.finish_reason == "stop"
    assert refused.output_retries == 1 and refused.finish_reason == "output_invalid"
    assert corrected.to_dict()["output_retries"] == 2


def test_a_run_without_validators_counts_no_correction():
    assert _agent([_turn("ok")]).run("go").output_retries == 0

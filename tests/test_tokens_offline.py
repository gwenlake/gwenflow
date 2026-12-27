"""Token counting without network access.

tiktoken downloads an encoding the first time it is used. In a container or an
air-gapped deployment that raises, and since the memory buffers count with
`num_tokens_from_string` by default, it used to fail the agent's run. The count
now falls back to an estimate from the length of the text, with one warning.
"""

import asyncio
from unittest.mock import MagicMock

import pytest
import tiktoken

from gwenflow import Agent
from gwenflow.llms.base import ChatBase
from gwenflow.memory import ChatMemoryBuffer
from gwenflow.types import AgentResponse, ModelResponse, RequestUsage, TextContent
from gwenflow.utils import tokens
from gwenflow.utils.tokens import approx_num_tokens, num_tokens_from_messages, num_tokens_from_string

TEXT = "The quarterly revenue rose to 1 250 euros, mostly from account 706."


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    """Each test starts with no encoding marked unavailable, and leaves none marked for the other tests."""
    monkeypatch.setattr(tokens, "_unavailable_encodings", set())


@pytest.fixture
def offline(monkeypatch):
    """Make tiktoken behave as without network access; returns the names it was asked to load."""
    asked = []

    def get_encoding(name):
        asked.append(name)
        if not name.endswith("_base"):
            raise ValueError(f"Unknown encoding {name}.")
        raise ConnectionError("Failed to resolve 'openaipublic.blob.core.windows.net'")

    monkeypatch.setattr(tiktoken, "get_encoding", get_encoding)
    return asked


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(tokens.logger, "warning", lambda message, *args: messages.append(message % args))
    return messages


def test_with_the_encoding_the_count_is_tiktokens(warnings):
    assert num_tokens_from_string(TEXT) == len(tiktoken.get_encoding("cl100k_base").encode(TEXT))
    assert num_tokens_from_string(TEXT, "o200k_base") == len(tiktoken.get_encoding("o200k_base").encode(TEXT))
    assert num_tokens_from_string("") == 0
    assert warnings == [] and tokens._unavailable_encodings == set()


def test_offline_the_count_is_estimated_from_the_length(offline, warnings):
    assert num_tokens_from_string(TEXT) == approx_num_tokens(TEXT) == 23  # 67 characters, 3 per token, rounded up
    assert num_tokens_from_string("") == 0
    assert num_tokens_from_string("ab") == 1


def test_the_estimate_is_on_the_high_side():
    """The count guards the context window: compacting early is safer than overflowing."""
    exact = len(tiktoken.get_encoding("cl100k_base").encode(TEXT * 20))
    assert approx_num_tokens(TEXT * 20) >= exact


def test_offline_the_download_is_tried_once_and_one_warning_is_logged(offline, warnings):
    for _ in range(5):
        num_tokens_from_string(TEXT)

    assert offline == ["cl100k_base"]
    assert len(warnings) == 1
    assert "'cl100k_base'" in warnings[0] and "ConnectionError" in warnings[0] and "TIKTOKEN_CACHE_DIR" in warnings[0]


def test_each_encoding_is_tried_on_its_own(offline, warnings):
    num_tokens_from_string(TEXT)
    num_tokens_from_string(TEXT, "o200k_base")
    num_tokens_from_string(TEXT, "o200k_base")
    assert offline == ["cl100k_base", "o200k_base"] and len(warnings) == 2


def test_an_unknown_encoding_name_still_raises(offline, warnings):
    for _ in range(2):  # and is not remembered as unavailable
        with pytest.raises(ValueError, match="Unknown encoding"):
            num_tokens_from_string(TEXT, "nope")
    assert warnings == [] and tokens._unavailable_encodings == set()

    with pytest.raises(ValueError, match="Unknown encoding"):  # tiktoken's own error, with the real library
        tokens._encoding("nope")


def test_an_error_while_encoding_is_not_taken_for_a_missing_encoding(warnings):
    """Only loading the encoding falls back: a wrong argument fails as before, and exact counts go on."""
    with pytest.raises(TypeError):
        num_tokens_from_string(None)
    assert warnings == [] and tokens._unavailable_encodings == set()
    assert num_tokens_from_string(TEXT) == len(tiktoken.get_encoding("cl100k_base").encode(TEXT))


MESSAGES = [{"role": "user", "content": TEXT}, {"role": "assistant", "content": "Noted."}]


def test_num_tokens_from_messages_is_unchanged_with_the_encoding():
    encoding = tiktoken.encoding_for_model("gpt-4o")
    expected = 3 + sum(3 + sum(len(encoding.encode(v)) for v in m.values()) for m in MESSAGES)
    assert num_tokens_from_messages(MESSAGES, model="gpt-4o") == expected


def test_num_tokens_from_messages_is_estimated_offline(offline, warnings):
    expected = 3 + sum(3 + sum(approx_num_tokens(v) for v in m.values()) for m in MESSAGES)
    assert num_tokens_from_messages(MESSAGES, model="gpt-4o") == expected
    assert offline == ["o200k_base"] and len(warnings) == 1


# ---------------------------------------------------------------------------
# An agent's run no longer fails offline
# ---------------------------------------------------------------------------


def _agent():
    turn = ModelResponse(parts=[TextContent(content="42")], usage=RequestUsage(input_tokens=10, output_tokens=5))

    def stream(input=None, **kw):
        yield turn

    async def astream(input=None, **kw):
        yield turn

    async def ainvoke(input=None, **kw):
        return turn

    llm = MagicMock()
    llm.get_context_size.return_value = 96000
    llm.response_format = None
    llm.tools = []
    llm.tool_choice = None
    llm.invoke.side_effect = lambda input=None, **kw: turn
    llm.ainvoke.side_effect = ainvoke
    llm.stream.side_effect = stream
    llm.astream.side_effect = astream
    llm.input_to_message_list.side_effect = ChatBase.input_to_message_list.__get__(llm)
    llm.get_thinking_parts.return_value = None
    return Agent(llm=llm, instructions="Answer briefly.", history=ChatMemoryBuffer(token_limit=4000))


def _run(agent, path):
    if path == "run":
        return agent.run(TEXT)
    if path == "arun":
        return asyncio.run(agent.arun(TEXT))
    if path == "run_stream":
        items = list(agent.run_stream(TEXT))
    else:

        async def consume():
            return [item async for item in agent.arun_stream(TEXT)]

        items = asyncio.run(consume())
    assert isinstance(items[-1], AgentResponse)
    return items[-1]


@pytest.mark.parametrize("path", ["run", "arun", "run_stream", "arun_stream"])
def test_an_agent_runs_offline_with_the_default_token_counter(path, offline, warnings):
    agent = _agent()
    assert agent.history.tokenizer_fn is num_tokens_from_string  # the default of the memory buffers

    response = _run(agent, path)

    assert response.content == "42"
    assert offline == ["cl100k_base"]  # counted many times, loaded once
    assert len(warnings) == 1

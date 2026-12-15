import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gwenflow.llms.base import lookup_model_info
from gwenflow.llms.models import MODELS, PRICING
from gwenflow.llms.openai import ChatOpenAI
from gwenflow.types import Message

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_openai_response(text="hello", tool_calls=None):
    message = SimpleNamespace(role="assistant", content=text, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return SimpleNamespace(choices=[choice], usage=usage)


def skip_if_no_real_api_key():
    key = os.environ.get("OPENAI_API_KEY")
    return pytest.mark.skipif(key in [None, "", "test"], reason="OPENAI_API_KEY missing or fake value.")


# ---------------------------------------------------------------------------
# MODELS
# ---------------------------------------------------------------------------


def test_known_model_context_window():
    assert MODELS["gpt-4o"]["context_window"] == 128000


def test_known_model_reasoning_false():
    assert MODELS["gpt-4o"]["reasoning"] is False


def test_known_model_reasoning_true():
    assert MODELS["o3"]["reasoning"] is True


def test_gpt41_variants_same_context():
    assert MODELS["gpt-4.1"]["context_window"] == MODELS["gpt-4.1-mini"]["context_window"]
    assert MODELS["gpt-4.1"]["context_window"] == MODELS["gpt-4.1-nano"]["context_window"]


def test_anthropic_haiku_versioned_matches_base():
    assert MODELS["claude-haiku-4-5"]["context_window"] == MODELS["claude-haiku-4-5-20251001"]["context_window"]


def test_mistral_default_model_present():
    assert "open-mistral-7b" in MODELS


def test_pricing_is_attached_to_the_catalog_entries():
    assert MODELS["claude-opus-5-5"]["pricing"] == {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5}
    # keys without a published rate are left out rather than set to zero
    assert MODELS["gpt-5.5-pro"]["pricing"] == {"input": 30, "output": 180}
    # shut down: the context window stays, there is no rate any more
    assert "pricing" not in MODELS["gpt-5-mini"]


def test_pricing_is_found_from_the_name_a_server_uses():
    assert lookup_model_info("openai/gpt-6.3-astra-2026-12-11")["pricing"] == PRICING["gpt-6.3-astra"]
    # a variant billed at another rate has its own entry instead of its sibling's price
    assert lookup_model_info("gpt-5.6-cyber")["pricing"] != PRICING["gpt-5.6"]


@pytest.mark.parametrize("model", PRICING)
def test_pricing_figures_are_in_the_right_order(model):
    pricing = PRICING[model]
    assert 0 < pricing["input"] <= pricing["output"]
    assert 0 < pricing.get("cache_read", pricing["input"]) <= pricing["input"]
    assert pricing.get("cache_write", pricing["input"]) >= pricing["input"]


# ---------------------------------------------------------------------------
# ChatBase utility methods
# ---------------------------------------------------------------------------


def test_get_context_window_known_model():
    llm = ChatOpenAI(model="gpt-4.1", api_key="fake")
    assert llm.get_context_size() == int(1047576 * 0.75)


def test_get_context_window_unknown_model():
    llm = ChatOpenAI(model="unknown-model-xyz", api_key="fake")
    assert llm.get_context_size() == int(128000 * 0.75)


def test_get_reasoning_model_true():
    llm = ChatOpenAI(model="o3", api_key="fake")
    assert llm.get_reasoning_model() is True


def test_get_reasoning_model_false():
    llm = ChatOpenAI(model="gpt-4o", api_key="fake")
    assert llm.get_reasoning_model() is False


def _tool():
    from gwenflow.tools import Tool

    def get_temperature(city: str) -> str:
        """Temperature in a city."""
        return "17"

    return Tool(get_temperature)


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-luna-2026-09-22", "gpt-6.1-terra", "gpt-5.6"])
def test_tools_turn_reasoning_off_where_openai_requires_it(model, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert ChatOpenAI(model=model, api_key="fake", tools=[_tool()])._model_params["reasoning_effort"] == "none"
    # without tools the model keeps its default effort, and an explicit effort is never replaced
    assert "reasoning_effort" not in ChatOpenAI(model=model, api_key="fake")._model_params
    llm = ChatOpenAI(model=model, api_key="fake", tools=[_tool()], reasoning_effort="low")
    assert llm._model_params["reasoning_effort"] == "low"


def test_tools_leave_the_effort_alone_elsewhere(monkeypatch):
    from gwenflow.llms.azure import ChatAzureOpenAI

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    for llm in (
        ChatOpenAI(model="gpt-6.2-sol", api_key="fake", tools=[_tool()]),  # refuses "none"
        ChatOpenAI(model="gpt-5.4-mini", api_key="fake", tools=[_tool()]),
        ChatOpenAI(model="openai/gpt-6-luna", api_key="fake", base_url="https://openrouter.ai/api/v1", tools=[_tool()]),
        ChatAzureOpenAI(model="gpt-6-luna", api_key="fake", tools=[_tool()]),
    ):
        assert "reasoning_effort" not in llm._model_params


def test_output_limit_is_named_as_the_model_expects(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    for limit in ({"max_tokens": 300}, {"max_completion_tokens": 300}):
        params = ChatOpenAI(model="gpt-6-luna", api_key="fake", **limit)._model_params
        assert params["max_completion_tokens"] == 300 and "max_tokens" not in params
        assert ChatOpenAI(model="gpt-4o", api_key="fake", **limit)._model_params["max_tokens"] == 300
        local = ChatOpenAI(model="gpt-6-luna", api_key="fake", base_url="http://localhost:8000/v1", **limit)
        assert local._model_params["max_tokens"] == 300


def test_gwenlake_clients_call_the_v1_routes():
    from gwenflow.api import Api
    from gwenflow.llms.gwenlake import ChatGwenlake

    llm = ChatGwenlake(model="x", api_key="fake")
    assert str(llm.get_client().base_url) == "https://api.gwenlake.com/v1/"
    # embeddings and reranker post to "/v1/..." themselves
    request = Api(api_key="fake").client.build_request("POST", "/v1/embeddings")
    assert str(request.url) == "https://api.gwenlake.com/v1/embeddings"


def test_get_tool_names_and_map():
    from dataclasses import dataclass

    from gwenflow.tools import BaseTool

    @dataclass(kw_only=True)
    class DummyTool(BaseTool):
        name: str = "dummy"
        description: str = "A dummy tool"

        def _run(self, **kwargs):
            return "ok"

    tool = DummyTool()
    llm = ChatOpenAI(api_key="fake", tools=[tool])
    assert llm.get_tool_names() == ["dummy"]
    assert llm.get_tool_map() == {"dummy": tool}


# ---------------------------------------------------------------------------
# ChatOpenAI — mocked client
# ---------------------------------------------------------------------------


def test_openai_invoke_returns_content(monkeypatch):
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _make_openai_response("hello from openai")
    monkeypatch.setattr(ChatOpenAI, "get_client", lambda self: fake_client)

    llm = ChatOpenAI(api_key="fake-key")
    result = llm.invoke("Say hello")

    assert result.content == "hello from openai"
    assert result.finish_reason == "stop"
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 5


def test_openai_invoke_with_tool_calls(monkeypatch):
    tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="my_tool", arguments='{"x": 1}'),
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _make_openai_response("", tool_calls=[tool_call])
    monkeypatch.setattr(ChatOpenAI, "get_client", lambda self: fake_client)

    llm = ChatOpenAI(api_key="fake-key")
    result = llm.invoke("Use a tool")

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "my_tool"


def test_openai_invoke_with_message_list(monkeypatch):
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _make_openai_response("pong")
    monkeypatch.setattr(ChatOpenAI, "get_client", lambda self: fake_client)

    llm = ChatOpenAI(api_key="fake-key")
    messages = [Message(role="user", content="ping")]
    result = llm.invoke(messages)

    assert result.content == "pong"


def test_openai_invoke_no_usage_returns_none(monkeypatch):
    response = _make_openai_response("ok")
    response = SimpleNamespace(choices=response.choices, usage=None)
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = response
    monkeypatch.setattr(ChatOpenAI, "get_client", lambda self: fake_client)

    llm = ChatOpenAI(api_key="fake-key")
    result = llm.invoke("hi")

    assert result.usage is None


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


@pytest.mark.integration
@skip_if_no_real_api_key()
def test_openai_invoke_real_api():
    llm = ChatOpenAI()
    result = llm.invoke("Reply with exactly one word: hello")

    assert result.content is not None
    assert len(result.content) > 0
    assert result.usage.input_tokens > 0

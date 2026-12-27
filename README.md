<div align="center">

![Logo of Gwenflow](https://raw.githubusercontent.com/gwenlake/gwenflow/refs/heads/main/docs/images/gwenflow.png)

**A framework for orchestrating applications powered by autonomous AI agents and LLMs.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![GitHub release](https://img.shields.io/github/v/release/gwenlake/gwenflow)](https://github.com/gwenlake/gwenflow/releases)

</div>

## Why Gwenflow?

Gwenflow, a framework designed by [Gwenlake](https://gwenlake.com), streamlines the creation of customized, production-ready applications built around Agents and Large Language Models (LLMs). It provides developers with the tools to integrate LLMs and Agents into efficient, scalable solutions.

**Key capabilities:**
- **Multiple LLM providers** — OpenAI, Anthropic, Azure, Mistral, Google, Ollama, DeepSeek
- **Autonomous agents** — agentic loop with tool use, memory, and structured output
- **Multi-agent flows** — DAG-based pipelines defined in code or YAML
- **RAG pipeline** — document readers, vector stores, and retrieval-augmented generation
- **Streaming** — sync and async streaming for all providers
- **Telemetry** — built-in OpenTelemetry tracing

## Installation

```bash
pip install gwenflow
```

Optional extras:

```bash
pip install "gwenflow[telemetry]"   # OpenTelemetry tracing
pip install "gwenflow[temporal]"    # durable execution with Temporal
```

Install the latest from the main branch:

```bash
pip install -U git+https://github.com/gwenlake/gwenflow.git@main
```

## Quick Start

```python
from gwenflow import ChatOpenAI

llm = ChatOpenAI(model="gpt-6-luna")
response = llm.invoke("Describe Argentina in one sentence.")
print(response.text)
```

## Multiple LLM Providers

Swap providers with a single import — the agent API is identical across all of them.

```python
from gwenflow import (
    ChatOpenAI, ChatAnthropic, ChatGoogle, ChatMistral,
    ChatDeepSeek, ChatOllama, ChatAzureOpenAI, ChatGwenlake,
)

openai_llm    = ChatOpenAI(model="gpt-6-luna")
anthropic_llm = ChatAnthropic(model="claude-sonnet-4-6")
google_llm    = ChatGoogle(model="gemini-2.5-flash")
mistral_llm   = ChatMistral(model="mistral-small-2603")
local_llm     = ChatOllama(model="llama3.2", base_url="http://localhost:11434/v1")
```

Anthropic, Mistral, and Google use their native SDKs (`anthropic`, `mistralai`, `google-genai`). OpenAI, Azure, DeepSeek, Ollama, and Gwenlake share the OpenAI Chat-Completions wire format.

## Reasoning / Thinking

Models that expose their internal reasoning (OpenAI gpt-5/o-series, Anthropic extended thinking, Mistral Magistral, Google Gemini 2.5, DeepSeek-R1, local models via Ollama) all surface it the same way: `response.thinking` and `AgentEventThinking` events on the stream.

```python
from gwenflow import ChatAnthropic, ChatGoogle, ChatOpenAI
from gwenflow.llms.openai_response import ResponseOpenAI

# OpenAI Responses API
llm = ResponseOpenAI(model="gpt-6-luna", reasoning_effort="medium", reasoning_summary="auto")

# Anthropic extended thinking
llm = ChatAnthropic(model="claude-opus-4-5", thinking={"type": "enabled", "budget_tokens": 1024})

# Google Gemini 2.5
llm = ChatGoogle(model="gemini-2.5-flash", thinking={"include_thoughts": True, "thinking_budget": 1024})

response = llm.invoke("If a train leaves Paris at 9:00 going 120 km/h ...")
print("Reasoning:", response.thinking)
print("Answer:", response.text)
```

On Chat Completions (`ChatOpenAI`), OpenAI serves tools to `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra` and `gpt-5.6*` without reasoning only: `ChatOpenAI` then sends `reasoning_effort="none"` when you did not set it. Use `ResponseOpenAI` for an agent that reasons and calls tools; it is also the only way to give tools to `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.2-*` and `gpt-6.3-astra`.

For local models that emit `<think>...</think>` inline (qwen3, deepseek-r1 distills, gemma3), `ChatOllama` extracts them automatically into `ThinkingContent` parts.

## Multi-modal Input

Send images, audio, or PDFs alongside text in a single `Message`. The same `Message` works across providers — each adapter translates to the right wire format (`image_url` for OpenAI, `image` block for Anthropic, `inline_data` for Google, etc.).

```python
from gwenflow import ChatOpenAI, ChatAnthropic
from gwenflow.types import Message, TextContent, ImageContent, AudioContent, FileContent

# Image from URL, file, or raw bytes
msg = Message(role="user", content=[
    TextContent(content="What's in this image?"),
    ImageContent.from_url("https://example.com/cat.jpg"),
    # Or: ImageContent.from_path("/tmp/photo.jpg")
    # Or: ImageContent.from_bytes(png_bytes, media_type="image/png")
])

llm = ChatOpenAI(model="gpt-6-luna")
response = llm.invoke([msg])
print(response.text)

# Audio (gpt-4o-audio-preview, Gemini 2.5)
audio_msg = Message(role="user", content=[
    TextContent(content="Transcribe this clip."),
    AudioContent.from_path("/tmp/recording.wav"),
])

# PDF / documents (gpt-4o, Claude, Gemini)
pdf_msg = Message(role="user", content=[
    TextContent(content="Summarise this report."),
    FileContent.from_path("/tmp/report.pdf"),
])
```

Audio output from `gpt-4o-audio-preview` is surfaced via `response.audio` (a base64 `AudioContent` with the transcript when available).

## Agents

An `Agent` runs an agentic loop: it calls the LLM, dispatches tool calls, appends results, and repeats until done.

Any Python function can become a tool via the `@agent.tool` decorator — the function name, docstring, and type annotations are automatically converted into the schema the LLM receives.

```python
import requests
import json

from gwenflow import ChatOpenAI, Agent


agent = Agent(
    name="Finance Agent",
    instructions=[
        "Help users with exchange rates and stock prices.",
        "Answer in one sentence and mention the date if available.",
    ],
    llm=ChatOpenAI(model="gpt-6-luna"),
)


@agent.tool
def get_exchange_rate(currency_iso: str) -> str:
    """Get the current exchange rate for a given currency. Currency MUST be in ISO format."""
    try:
        response = requests.get("http://www.floatrates.com/daily/usd.json").json()
        return json.dumps(response[currency_iso.lower()])
    except Exception:
        return "Currency not found"


@agent.tool
def get_stock_price(ticker: str) -> str:
    """Get the latest stock price for a given ticker symbol."""
    try:
        import yfinance as yf
        return str(yf.Ticker(ticker).fast_info["lastPrice"])
    except Exception:
        return "Ticker not found"


print(agent.run("What's the exchange rate of the Euro?").content)
# As of January 10, 2025, the exchange rate for the Euro (EUR) is approximately
# 0.9709 EUR per 1 USD (last updated at 15:55 GMT).
```

You can also pass tools explicitly at construction time by wrapping the function with `Tool`:

```python
from gwenflow import Tool

agent = Agent(
    name="Finance Agent",
    llm=ChatOpenAI(model="gpt-6-luna"),
    tools=[Tool(get_exchange_rate)],
)
```

A tool that has data for the application, not for the model (the sources a search cited, ids, scores), returns a `ToolReturn`: the model reads `return_value`, and `metadata` reaches the application on the tool events and messages.

```python
from gwenflow import ToolReturn


@agent.tool
def search_reports(query: str) -> ToolReturn:
    """Search the annual reports."""
    hits = index.search(query)
    return ToolReturn(
        return_value=[hit.text for hit in hits],
        metadata=[{"title": hit.title, "url": hit.url} for hit in hits],
    )


response = agent.run("How did revenue evolve in 2025?")
sources = [e.tool_metadata for e in response.events if e.event_type == "tool_completed" and e.tool_metadata]
```

### Run context and `deps`

A tool often needs something that belongs to the conversation, not to the model: the user's session, a database connection, the client file being worked on. Pass it to the run as `deps`, and a tool receives it by taking a `RunContext` as its first parameter:

```python
from gwenflow import Agent, RunContext


@agent.tool
def total_accounts(ctx: RunContext[Session], prefixes: list) -> dict:
    """Total of the accounts that start with the prefixes."""
    return ctx.deps.total(prefixes)


agent.run("What are the sales of the year?", deps=session)
```

- The context is found by its annotation (`RunContext` or `RunContext[...]`), on the first parameter only. The model never sees that parameter: it is left out of the tool's schema. A tool without it is unchanged, whatever its parameters are called.
- `deps` is an argument of `run`, `arun`, `run_stream` and `arun_stream`, and it lasts one run: a run that resumes after an approval is given `deps` again. `Tool(function)` and `BaseTool` subclasses (`_run(self, ctx: RunContext[...], ...)`) take the context the same way, and so do the tools of a harness or of a skill's scripts.
- `ctx` also holds `messages` (the history when the tool is called), `usage` (the run's usage so far), `tool_name`, `tool_call_id`, `run_id` and `retry`, the attempt number of the call: 0 at first, then 1, 2... when the tool raised and is run again (`max_retries`).
- A teammate (`team`) or a sub-agent (`subagents`) the run delegates to receives the same `deps` object.
- In a durable run (Temporal), the tool runs in an activity: `deps` must be serializable, `TemporalDurability(deps_factory=...)` can load the object on the worker, and `ctx.messages` and `ctx.usage` are not available. See [docs/durability.md](docs/durability.md#run-context-and-deps).

### Choosing the tools of each turn

`prepare_tools` decides, before every model request, which of the agent's tools the model is offered. It reads the run's `RunContext`, so the list can follow the state of the conversation:

```python
from gwenflow import Agent, RunContext, ToolDefinition

DOCUMENT_TOOLS = {"read_document", "search_document"}


def prepare(ctx: RunContext[Session], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    return [t for t in tools if t.name not in DOCUMENT_TOOLS or ctx.deps.documents]


agent = Agent(llm=llm, tools=[...], prepare_tools=prepare)
```

- It is called with a `ToolDefinition` for each of the agent's tools (MCP tools included) and returns the ones to offer on that turn, in the order it wants. An empty list offers no tool. Filtering by name, as above, is the common use.
- **A definition is a copy, not the tool.** It holds what the model is told of a tool and nothing else: `name`, `description` and `parameters` (the JSON schema of the arguments). It is built for that request, with no reference to the tool or to its function. The agent's tools are shared by every run, of every user: the function cannot reach them, so what it writes for one conversation never shows in another.
- **What it changes is sent for that request only.** A `description` or `parameters` changed on a definition (in place, or on a new `ToolDefinition` of the same name) is what the model reads on that turn; the next turn starts again from the tool.

  ```python
  def prepare(ctx: RunContext[Session], tools: list[ToolDefinition]) -> list[ToolDefinition]:
      for tool in tools:
          if tool.name == "read_document":
              tool.parameters["properties"]["name"]["enum"] = ctx.deps.documents
      return tools
  ```

- **Changing `parameters` guides the model, it does not enforce anything.** The call the model makes is run by the agent's tool, and its arguments are validated against the annotations of the function ([`validate_arguments`](#validating-the-arguments-of-a-tool)), not against the changed schema: check in the tool what must hold.
- A name the function was not given is refused, and so is anything but a list of definitions, before the request is sent. Changing `name` is therefore not a way to rename a tool. The same name returned twice keeps the first.
- It may be sync or async. An async one needs `arun` or `arun_stream` when an event loop is already running.
- A call to a tool that was not offered on the turn is answered with the message of a tool that does not exist, and the run continues; such a call is never submitted for approval. A call approved by the user runs when the run resumes, whatever `prepare_tools` says by then.
- The context budget counts what is actually sent. With a `response_model`, the `final_result` tool stays on offer: the agent adds it, and it is not in the list the function is given.
- Teammates and sub-agents have their own configuration: `prepare_tools` applies to the agent it is set on.
- In a durable run it is called in workflow code: it must be deterministic and do no I/O (see [docs/durability.md](docs/durability.md#run-context-and-deps)).

### Instructions that follow the run

`dynamic_instructions` is to the prompt what `prepare_tools` is to the tools: a function called before every model request, which returns the instructions to add for that request.

```python
def about_documents(ctx: RunContext[Session]) -> str | None:
    if not ctx.deps.documents:
        return None                                   # nothing to add on this turn
    return "The user attached: " + ", ".join(d.name for d in ctx.deps.documents) + ". Read them before answering."


agent = Agent(llm=llm, instructions="You are an accountant.", dynamic_instructions=about_documents)
```

- The text is added to the end of the system prompt, for that request only: the next turn calls the function again, and nothing of a previous turn is kept. `None` or an empty text adds nothing. The rest of the prompt (instructions, skills, memory, the `context` of the run) is unchanged, and a fixed `system_prompt` is completed the same way.
- It may be sync or async. An async one needs `arun` or `arun_stream` when an event loop is already running.
- Providers cache a prompt by its beginning: a text that changes on every turn (a clock, a counter) costs the cache of what follows it. Return the same text as long as the state is the same.
- In a durable run it is called in workflow code, like `prepare_tools`: it must be deterministic and do no I/O.

### Checking the final answer

An output validator checks the final answer before the caller receives it. It returns the answer, rewritten or not, or raises `ModelRetry` with what the model must correct:

```python
from gwenflow import ModelRetry


@agent.output_validator
def cite_figures(ctx: RunContext[Session], text: str) -> str:
    problems = check(text, ctx.deps)
    if problems:
        raise ModelRetry("Correct the answer:\n" + "\n".join(problems))
    return substitute(text, ctx.deps)          # may rewrite the answer


agent = Agent(llm=llm, output_validators=[cite_figures], output_retries=2)
```

- A validator runs on the final answer only, never on a turn that calls tools. It receives the text, or the parsed object when the agent has a `response_model`, and what it returns replaces the answer. Several validators run in order, each on the result of the previous one. A validator takes the `RunContext` or not (`def check(text)`), and may be sync or async.
- `ModelRetry(message)` refuses the answer: the model reads the message and answers again, and may call tools while it corrects. `ctx.retry` is the number of corrections already asked for. A correction is a turn like any other: it counts in `usage` and against `max_turns`.
- `response.output_retries` is the number of corrections the validators asked for in the run.
- After `output_retries` corrections (default 1), a refused answer ends the run with `finish_reason == "output_invalid"` and no content. `on_output_invalid(ctx, last_text) -> str` supplies the text to return instead. With a `response_model`, an answer that never matches the schema is refused the same way.
- **Streaming is buffered.** In `run_stream` and `arun_stream`, an agent with validators holds the text of an answer until it passes, then emits it in one event: no part of a refused answer is emitted. Tool events and reasoning still stream live, and an agent without validators streams as before.
- **What the history keeps: `output_history`.** The caller always receives the validators' result. The setting chooses which text of an accepted answer stays in the conversation history, which is what the model reads on the next turns:

  | `output_history` | The history keeps | Choose it when the validator |
  |---|---|---|
  | `"returned"` (default) | what the caller was given | redacts or corrects the answer: the model must not see again what was removed |
  | `"model"` | what the model wrote | renders the answer for the user (placeholders replaced by values, a footer added): the model must keep reading, and so keep writing, its own form |

  ```python
  # The model writes "Revenue is [v1]"; the user reads "Revenue is 700 000,00 €".
  agent = Agent(llm=llm, output_validators=[render], output_history="model")
  ```

  With `"returned"` there, the model would read the amount typed out in its previous answer, imitate it, and spend a correction on each follow-up. Three things to know with `"model"`: with a `response_model` the history keeps the model's structured text while `response.parsed` holds the validators' result; the last message of `response.messages` is the message of the history, so it differs from `response.content`; and the setting only concerns accepted answers. When an answer is refused to the end, the history keeps the text of `on_output_invalid` in both modes, so it never shows a refused answer as the one that was given.
- In a durable run (Temporal) the validators run in an activity: see [docs/durability.md](docs/durability.md#run-context-and-deps).

A tool can raise `ModelRetry` too: the message is the result of the tool call, without the wrapper of an error, and the tool is not run again in place. `ctx.retry` then counts the calls sent back since the tool last succeeded in the run.

`response.finish_reason` tells how the run ended: `"output_invalid"` when the output validators refused the final answer, `"stop"`, `"length"` when the final answer was cut by the model's output token limit, `"content_filter"` when the provider's filter stopped it (`content` holds what was produced in both cases; a run whose tool calls are cut twice in a row also ends with `"length"`), `"max_turns"`, `"approval_required"` or `"interrupted"`.

### Tool schemas that follow the annotations

The schema of a tool is built from the annotations of its function. By default only the bare types `str`, `int`, `float`, `bool`, `list` and `dict` are told to the model: every other annotation is sent as `"string"`. `typed_schema=True` makes the schema follow the annotations:

```python
def total(prefixes: List[str], year: Optional[int] = None, mode: Literal["debit", "credit"] = "debit"): ...

# by default
{"prefixes": {"type": "string"}, "year": {"type": "string"}, "mode": {"type": "string"}}

# Tool(total, typed_schema=True)
{"prefixes": {"type": "array", "items": {"type": "string"}},
 "year": {"type": "integer"},
 "mode": {"type": "string", "enum": ["debit", "credit"]}}
```

| Annotation | With `typed_schema=True` |
|---|---|
| `List[X]`, `list[X]`, `Sequence[X]`, `Set[X]`, `Tuple[X, ...]` | an array of X |
| `Dict[str, X]` | an object whose values are X |
| `Optional[X]`, `X \| None` | X; not required when the default is `None` |
| `Literal[...]`, an `Enum` | an `enum` of the values, with their type |
| a pydantic model, a dataclass | its JSON schema |
| a union of several types, no annotation, anything else | `"string"`, as by default |

- **Where to set it.** `Tool(function, typed_schema=True)`, `MyTool(typed_schema=True)` for a `BaseTool` subclass, `@agent.tool(typed_schema=True)`. `Agent(typed_tool_schemas=True)` is the default of `@agent.tool` on that agent; it does not rebuild the tools the agent is given. In a harness, `typed_tool_schemas: true` in `harness.yaml` sets it for the functions of `tools/*.py` (see [Harness](#harness)). In a skill's scripts, list the tools yourself: `tools = [Tool(total, typed_schema=True)]`. MCP tools bring their own schema.
- **Typed is not the provider's strict mode.** A typed schema describes the arguments as the annotations do. It does not turn on the constrained mode some providers call "strict", where the provider guarantees that the output matches the schema: the model can still send something else, which [`validate_arguments`](#validating-the-arguments-of-a-tool) catches.
- **What the function receives.** The arguments the model sent, parsed from JSON and passed as they are, in both modes: nothing is converted. With a typed schema an array arrives as a `list` and an integer as an `int`; an `Enum` parameter receives the value (`"credit"`), a model or a dataclass parameter a `dict`.
- **The default is unchanged, and stays so**, so that existing tools keep working: a tool written for the default parses text by hand (`"70, 706"`, `int(year)`), and with a typed schema it would receive `["70", "706"]` and `2025`. Turn `typed_schema=True` on tool by tool, adapting the function at the same time.

### Validating the arguments of a tool

By default a tool receives what the model sent, as it is. With `validate_arguments=True` the arguments are checked against the annotations first:

```python
def total(prefixes: List[str], year: Optional[int] = None) -> str: ...

tool = Tool(total, validate_arguments=True)
```

| The model sends | The tool receives |
|---|---|
| `{"prefixes": ["70"], "year": 2025}` | `prefixes=["70"], year=2025` |
| `{"prefixes": ["70"], "year": "2025"}` | `prefixes=["70"], year=2025`: converted |
| `{"prefixes": "70", "year": "soon"}` | nothing: the tool is not run |

In the last case the model reads, as the result of its call, what is wrong, and calls again:

```
Invalid arguments for tool 'total':
- prefixes: Input should be a valid list (received '70')
- year: Input should be a valid integer, unable to parse string as an integer (received 'soon')
Correct them and call the tool again.
```

- **Where to set it.** `Tool(function, validate_arguments=True)`, `MyTool(validate_arguments=True)`, `@agent.tool(validate_arguments=True)`; `Agent(validate_tool_arguments=True)` is the default of `@agent.tool` on that agent; `validate_tool_arguments: true` in `harness.yaml` sets it for the functions of `tools/*.py`.
- **What is checked.** Each parameter against its annotation, with pydantic: missing arguments, wrong types, values outside a `Literal` or an `Enum`, and arguments the function does not have (unless it takes `**kwargs`). The `RunContext` parameter is not an argument.
- **What the function receives.** The validated values: `"2025"` becomes `2025` for an `int`, an `Enum` parameter receives the member, a pydantic model parameter an instance. Only the arguments the model sent are passed, so the defaults stay those of the function.
- **A tool that validates has a typed schema.** Validation checks the annotations, so the schema must say what they say: with the default schema the model would be told that a `List[str]` is a `"string"`, and refused for sending one. `validate_arguments=True` therefore builds the schema as [`typed_schema=True`](#tool-schemas-that-follow-the-annotations) does, without writing it, and `Agent(validate_tool_arguments=True)` gives typed schemas to the tools the agent wraps. `Tool(function, typed_schema=False, validate_arguments=True)` is contradictory and is refused when the tool is built. The same holds when the validation comes from the agent: on an agent with `validate_tool_arguments=True`, `@agent.tool(typed_schema=False)` is refused; to leave one tool out, write `@agent.tool(validate_arguments=False)`, which gives it the default schema and no validation. `typed_schema=True` alone stays possible: a typed schema, nothing validated.
- A refused call is a `ModelRetry`: it is not retried in place, it counts in `ctx.retry`, and it works in a durable run. A signature pydantic cannot validate is refused when the tool is built.
- **The default is unchanged**: without the option nothing is validated or converted.

## Agents with Built-in Tools

```python
from gwenflow import Agent, ChatOpenAI
from gwenflow.tools import WikipediaTool

agent = Agent(
    name="Research Assistant",
    instructions=["Answer questions concisely using your tools when needed."],
    llm=ChatOpenAI(model="gpt-6-luna"),
    tools=[WikipediaTool()],
)

response = agent.run("Summarize the Wikipedia page about Winston Churchill.")
print(response.content)
```

## MCP Servers

An agent takes the tools of [MCP](https://modelcontextprotocol.io) servers next to its own. Three transports: `MCPServerStreamableHttp`, `MCPServerSse` and `MCPServerStdio`.

```python
from gwenflow import Agent, ChatOpenAI
from gwenflow.tools import MCPServerStreamableHttp

docs = MCPServerStreamableHttp({"url": "https://mcp.example.com/mcp", "headers": {"Authorization": "Bearer ..."}})
agent = Agent(llm=ChatOpenAI(model="gpt-6-luna"), mcp_servers=[docs])

response = agent.run("What does the documentation say about refunds?")
```

The tools are discovered when a run starts, not when the agent is built. Inside an event loop (FastAPI, a notebook), use `await agent.arun(...)` or `agent.arun_stream(...)`; `agent.run()` there raises an error that says so. An async run opens one session per server and keeps it until the run ends: the discovery and every tool call share it, and a stdio server is started once. A synchronous run, and an agent the run delegates to (handoff, sub-agent), open a connection for each operation.

`headers` can be a function, synchronous or async. It is called before every HTTP request, so each tool call carries a fresh token of the current user:

```python
from contextvars import ContextVar

current_token: ContextVar[str] = ContextVar("current_token")

docs = MCPServerStreamableHttp(
    {"url": "https://mcp.example.com/mcp", "headers": lambda: {"Authorization": f"Bearer {current_token.get()}"}}
)


@app.post("/chat")
async def chat(question: str, token: str = Depends(user_token)):
    current_token.set(token)
    agent = Agent(llm=ChatOpenAI(model="gpt-6-luna"), mcp_servers=[docs])
    return (await agent.arun(question)).content
```

The function runs in the context the run started in, so set the user before `arun`. Nothing is shared between two runs: each has its own session, its own credentials and its own tool list.

For a server protected by OAuth, `auth` takes an `httpx2.Auth`, such as the providers of the MCP SDK. The provider finds the authorization server, gets a token, sends it, and gets a new one when the server answers 401, also in the middle of a run:

```python
from mcp.client.auth.extensions.client_credentials import ClientCredentialsOAuthProvider


class MemoryStorage:
    """Where the provider keeps its token. Use your database to keep it across restarts."""

    tokens = client = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.client

    async def set_client_info(self, client):
        self.client = client


docs = MCPServerStreamableHttp(
    {
        "url": "https://mcp.example.com/mcp",
        "auth": ClientCredentialsOAuthProvider(
            server_url="https://mcp.example.com/mcp",
            issuer="https://auth.example.com",
            storage=MemoryStorage(),
            client_id="...",
            client_secret="...",
        ),
    }
)
```

A provider holds the token of one identity. When each user signs in to the server (`OAuthClientProvider`, authorization code flow), build one server object per user, with that user's provider and storage. `headers` and `auth` can be used together: the headers are sent to the MCP server only, never to the authorization server.

A server can ask the user something in the middle of a tool call (elicitation): a confirmation, a missing value, a page to open for a payment. `elicitation` on a server takes the function that answers, synchronous or async:

```python
from gwenflow.tools import MCPElicitation


def ask_user(request: MCPElicitation):
    """A dict answers the form, True accepts, False declines, None cancels."""
    if request.url:  # a page to open, for what must not go through the model
        return input(f"{request.message}\nOpen {request.url}? [y/N] ").lower() == "y"
    print(request.message)
    return {name: input(f"{name}: ") for name in request.schema["properties"]}


docs = MCPServerStreamableHttp({"url": "https://mcp.example.com/mcp"}, elicitation=ask_user)
```

The tool call waits for the answer, then goes on; a refusal reaches the model as the tool's error. Without `elicitation` the server is told the client cannot ask, and such a call fails. The function runs in the context the run started in; a synchronous one runs in a thread, so it may block on the user. On a server older than the 2026-07-28 protocol the wait counts in `read_timeout`.

- `tool_prefix="docs"` names the tools `docs_<name>`, to tell apart two servers that have a tool of the same name.
- `read_timeout` (seconds, no limit by default) is the time a server has to answer a tool call, on the three transports.
- A tool call is sent once: a call that failed or timed out may have been executed by the server, so the model reads the error and decides. `max_retries=3` on a server whose tools can be run twice sends a failed call again.
- `timeout` is also the time a server has to answer when the connection opens (5 s for SSE, 30 s for Streamable HTTP, no limit for stdio unless given, nor with an `auth`).
- A server that cannot be reached fails the run; the error names it, with the HTTP status when the server answered one (`MCP server docs: connection failed: HTTP 401 Unauthorized`). A call refused during a run does not fail the run: the model reads the status in the tool result.
- A function tool can be async too (`Tool(async_function)`); it runs on the caller's event loop.

## Coding Agent

`CodingAgent` is an `Agent` preset that ships with a sandboxed bundle of file, shell, and web-reader tools (`ReadFile`, `EditFile`, `WriteFile`, `Grep`, `Find`, `Ls`, `Shell`, `LocalFileWrite`, `WebsiteReader`). All file and shell operations are scoped to `base_dir`.

```python
from gwenflow import ChatOpenAI
from gwenflow.agents import CodingAgent

agent = CodingAgent(
    llm=ChatOpenAI(model="gpt-6-luna"),
    base_dir="./my_project",
)

response = agent.run(
    "Add a `greet(name)` function to utils.py that returns 'Hello, <name>!', "
    "then write a pytest test for it and run the test suite."
)
print(response.content)
```

The agent will list files, read the relevant ones, make targeted edits, run the tests via the shell, and report back. Extra tools passed via `tools=` are appended to the bundled set.

## Structured Output

Pass a Pydantic model as `response_model` and the agent returns a parsed object via `response.parsed`.

When the agent also has tools, the schema is exposed to the model as one more tool, `final_result` (the same approach as pydantic-ai): the model ends its tool loop by calling it, and the agent validates the arguments and returns them as the parsed answer. Native structured output (`response_format`) is not sent while tools are on offer, because many OpenAI-compatible servers (vLLM, DeepSeek, Scaleway, Ollama...) cannot emit a tool call while a JSON grammar is active and would skip the tools and hallucinate the data. A plain-text JSON answer is accepted too, and one that fails validation is retried by forcing a `final_result` call (named `tool_choice`), so `response_format` is never sent together with tools.

```python
from typing import List
from pydantic import BaseModel
from gwenflow import Agent, ChatOpenAI


class MovieReview(BaseModel):
    title: str
    year: int
    rating: float
    summary: str
    pros: List[str]
    cons: List[str]


agent = Agent(
    name="Movie Critic",
    instructions="You are a film critic. Analyse movies and return structured reviews.",
    llm=ChatOpenAI(model="gpt-6-luna"),
    response_model=MovieReview,
)

response = agent.run("Review the movie: Inception (2010)")
review: MovieReview = response.parsed

print(f"{review.title} ({review.year}) — {review.rating}/10")
print(f"  {review.summary}")
print(f"  Pros: {', '.join(review.pros)}")
print(f"  Cons: {', '.join(review.cons)}")
```

## Async Streaming

```python
import asyncio
from gwenflow import Agent, ChatOpenAI
from gwenflow.tools import WikipediaTool


async def main():
    agent = Agent(
        name="Research Assistant",
        instructions="Answer questions concisely using your tools when needed.",
        llm=ChatOpenAI(model="gpt-6-luna"),
        tools=[WikipediaTool()],
    )

    async for chunk in agent.arun_stream("Who invented the World Wide Web?"):
        if chunk.content:
            print(chunk.content, end="", flush=True)
    print()


asyncio.run(main())
```

## Skills

Skills are reusable bundles of domain-specific instructions, optionally with companion Python scripts and resource files. The agent loads the compact skill list into its system prompt and only fetches the full instructions on demand via a `load_skill` tool — keeping token usage low when you have dozens of skills.

Layout on disk:

```
my_skills/
├── weather/
│   ├── SKILL.md        # YAML frontmatter + markdown instructions
│   ├── scripts/        # optional — Python functions auto-wrapped as Tools
│   │   └── tools.py
│   └── resources/      # optional — files readable via read_skill_resource
└── ...
```

```python
from gwenflow import Agent, ChatOpenAI
from gwenflow.skills import SkillsDirectory

skills = SkillsDirectory("./my_skills")
agent = Agent(
    name="Assistant",
    llm=ChatOpenAI(model="gpt-6-luna"),
    skills=skills.skills,
)
print(agent.run("What's the weather like in Paris?").content)
```

The agent automatically gets three management tools: `list_skills`, `load_skill`, and `read_skill_resource`. Any Python function defined in a skill's `scripts/` directory (with a docstring and type annotations) is auto-registered as a callable Tool as well. Passing `tools=skills.get_tools()` explicitly is still supported and does not create duplicates.

## Harness

A harness describes an agent with files instead of construction code. Its definition uses the key names of the [Pydantic AI agent spec](https://pydantic.dev/docs/ai/core-concepts/agent-spec/) (`model`, `name`, `description`, `instructions`, `model_settings`, `capabilities`, `output_schema`, `metadata`), so a Pydantic AI `agent.yaml` loads as is.

```
my_harness/
├── harness.yaml              # the definition, every key optional (below)
├── system_prompt.md          # the parts of the prompt, in this order: each one written in
├── guardrails.md             # harness.yaml or in its file, not both
├── knowledge.md
├── tool_guidance.md
├── output_schema.json        # or `output_schema` in harness.yaml
├── skills/<name>/SKILL.md
├── subagents/<name>/AGENT.md # team members: frontmatter = definition, body = instructions
├── tools/*.py                # a module-level `tools` list, else every public function
│                             # with a docstring and type annotations
└── functions/*.py            # the functions named by `dynamic_instructions`, `prepare_tools`,
                              # `output_validators` and `on_output_invalid`; never offered to the model
```

```yaml
# harness.yaml
name: question_generation
version: "1"
description: Writes exam questions.
model: google/gemma-4-26b-a4b-it   # runs on the `llm` given in code, else on Gwenlake
instructions: You write medical exam questions.   # or system_prompt.md
guardrails: Never give the answer in the stem.    # or guardrails.md
knowledge: Potassium above 5.5 mmol/L is hyperkalaemia.  # or knowledge.md: fixed facts
model_settings:
  temperature: 0.2
max_turns: 8
capabilities:
  - Thinking: {effort: none}       # sets reasoning_effort
  - Skills: {directories: ../shared/skills, include: [distractor-design], mode: inline}
  - MCP: {id: docs, url: https://mcp.example.com/sse, headers: {Authorization: "Bearer ${DOCS_TOKEN}"}}
  - MCP: {id: crm, url: https://crm.example.com/mcp, transport: streamable_http}   # sse by default
  - WebSearch                      # DuckDuckGoSearchTool; WebFetch: WebsiteReaderTool
  - PubMedTool: {max_results: 5, requires_approval: true}   # any tool of gwenflow.tools
long_term_memory:                  # the memory the agent writes itself, across conversations
  path: .memories/{{ user_id }}
  always: [/memories/user/MEMORY.md]
dynamic_instructions: notes.about_documents   # functions/notes.py: instructions added on each turn
prepare_tools: gating.prepare      # functions/gating.py: the tools offered on each turn
output_validators:                 # functions/figures.py: checks on the final answer, in order
  - figures.cite_figures
output_retries: 2                  # corrections the validators may ask for (default 1)
output_history: model              # the history keeps the model's text, not the rewritten one (default: returned)
on_output_invalid: figures.fallback   # the text returned when the answer is refused to the end
typed_tool_schemas: true           # the schemas of the functions of tools/*.py follow their annotations
validate_tool_arguments: true      # and the arguments the model sends them are validated (implies the line above)
metadata: {}                       # free keys for your application
```

```python
from gwenflow import Agent, ChatGwenlake, Harness

agent = Agent.from_harness("my_harness")                    # a directory
agent = Agent.from_file("agent.yaml")                       # one file: a Pydantic AI spec, or a .md
agent = Agent.from_harness("my_harness", llm=ChatGwenlake(model="x", default_headers=headers))

harness = Harness.load("my_harness")                        # read once,
agent = harness.build_agent(variables={"user_id": "u42"})   # one agent per run
```

`{{ name }}` in the prompt is replaced by `variables` (`date` and `datetime` are always defined); with `templating: jinja` in `harness.yaml` (extra `gwenflow[harness]`), the prompt parts and the subagents' instructions are Jinja templates, which also see `skills`, the names of the skills the agent is built with (`{% if 'quote' in skills %}`). `build_agent(only_skills=[...])` keeps the harness skills of these names, for the features of a user or a tenant; `- Skills: {script_tools: false}` leaves the tools of the skills' `scripts/` to the application, which passes them to `build_agent(tools=...)`. The model runs on a copy of the `llm` given in code (key, base URL, headers), else on `ChatGwenlake`. What the code passes wins over the files; `tools`, `skills`, `team` and `mcp_servers` are added to the harness ones. `knowledge` holds fixed facts written by the authors; `long_term_memory` is what the agent writes itself (call `await agent.memory.aload()` before a run and `aflush()` after). Unknown keys and unknown capabilities are refused.

The controls of a run ([`dynamic_instructions`](#instructions-that-follow-the-run), [`prepare_tools`](#choosing-the-tools-of-each-turn), [output validators](#checking-the-final-answer)) are plain functions in `functions/*.py`, written as for an `Agent` built in code. A definition names one `file.function` (`function` alone when one file only defines it); a name that matches no function is refused when the harness is loaded. The frontmatter of a subagent's `AGENT.md` takes the same keys. `build_agent(output_validators=[...])` adds validators after those of the harness; `dynamic_instructions`, `prepare_tools`, `output_retries`, `output_history` and `on_output_invalid` passed in code replace the harness ones. An agent file has no `functions/` folder: pass the functions to `build_agent`. The functions read the state of the run in `ctx.deps`, so pass `deps` to the run:

```python
# functions/gating.py
from gwenflow import RunContext


def prepare(ctx: RunContext[Session], tools: list) -> list:
    return tools if ctx.deps.documents else [t for t in tools if t.name != "read_document"]
```

`typed_tool_schemas` and `validate_tool_arguments` (booleans, `false` by default) set the [schema](#tool-schemas-that-follow-the-annotations) and the [validation](#validating-the-arguments-of-a-tool) of the tools the harness makes itself from the functions of `tools/*.py`, and are the defaults of `@agent.tool` on the agent it builds. `validate_tool_arguments: true` alone gives typed schemas. They change nothing else: a tool file that lists its own `tools = [Tool(...)]` keeps what it set, and so do the tools passed to `build_agent(tools=[...])`, the tools of `gwenflow.tools` named in `capabilities`, the tools of the skills' scripts and the MCP tools. The frontmatter of a subagent's `AGENT.md` takes the two keys for its own tools, and `build_agent(typed_tool_schemas=..., validate_tool_arguments=...)` replaces those of the harness. Without the keys the schemas are those of before.

```python
agent = Agent.from_harness("my_harness")
response = agent.run("What is the result?", deps=session)
```

`gwenflow harness check <path>` loads a harness and lists what it holds; a flow runs one with `harness: <path>` in a `gwenflow.Agent` node.

## Multi-Agent Orchestration

Give an agent a `team` of specialist agents and it becomes an orchestrator. Each teammate is exposed to the orchestrator's LLM as a handoff tool named `ask_<slug>`, with the teammate's `description` as the tool description. The orchestrator decides who to delegate to, calls them, and synthesises the final answer.

```python
from gwenflow import Agent, ChatOpenAI, Tool


def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny and 22C in {city}"


def get_population(city: str) -> str:
    """Return the population of a city."""
    return {"Paris": "2.1 million", "Tokyo": "13.9 million"}.get(city, "unknown")


weather_agent = Agent(
    name="weather_agent",
    description="Knows the current weather in any city.",
    llm=ChatOpenAI(model="gpt-6-luna"),
    tools=[Tool(get_weather)],
)

demographics_agent = Agent(
    name="demographics_agent",
    description="Knows the population of cities.",
    llm=ChatOpenAI(model="gpt-6-luna"),
    tools=[Tool(get_population)],
)

orchestrator = Agent(
    name="orchestrator",
    instructions=[
        "You manage a team of specialist agents.",
        "Delegate sub-tasks to the right teammate via the ask_* tools.",
        "Then synthesise a final answer for the user.",
    ],
    llm=ChatOpenAI(model="gpt-6-luna"),
    team=[weather_agent, demographics_agent],
)

response = orchestrator.run(
    "One-sentence travel briefing for Paris: weather and population."
)
print(response.content)
# Travel briefing — Paris: currently sunny and about 22°C,
# and the city proper has roughly 2.1 million residents.
```

Each teammate's `name` becomes the handoff tool slug and its `description` tells the orchestrator when to delegate to it — write descriptions like a job blurb.

## Multi-Agent Flows

Chain agents together in a DAG. Each node receives the output of its upstream nodes as input.

**Code-based:**

```python
from gwenflow import Agent, ChatOpenAI

llm = ChatOpenAI(model="gpt-6-luna")

joker = Agent(
    name="Joker",
    instructions="You are a comedian. Tell short, funny jokes.",
    llm=llm,
)

explainer = Agent(
    name="Explainer",
    instructions="You are a professor. Explain why jokes are funny, citing humour theory.",
    llm=llm,
)

joke = joker.run("Tell me a joke about programmers.").content
explanation = explainer.run(f"Explain why this joke is funny:\n\n{joke}").content

print(f"Joke:\n{joke}\n")
print(f"Why it's funny:\n{explanation}")
```

**YAML-based pipeline:**

```yaml
# flows/news_summary.yaml
name: News Summary Pipeline

nodes:
  - name: fetch_news
    type: gwenflow.httpRequest
    parameters:
      url: https://hacker-news.firebaseio.com/v0/topstories.json
      method: GET

  - name: summarize
    type: gwenflow.Agent
    parameters:
      model: openai/gpt-6-luna
      instructions: You are a tech journalist who writes concise summaries.
      task: "Here are today's top Hacker News story IDs:\n\n{fetch_news}\n\nWhat topics are trending?"

connections:
  fetch_news:
    - - node: summarize
        type: main
        index: 0
```

```python
from gwenflow import FlowRunner

runner = FlowRunner("flows/news_summary.yaml")
results = runner.run()  # every node's result, keyed by node name
print(results["summarize"])
```

Independent branches run in parallel. Each node accepts `settings` (`timeout` in seconds,
`retries`) and `credentials` (parameter name → environment variable, resolved only when
the node runs).

**Migrating from 1.5:** `FlowRunner.run()` used to print the result and exit with
`SystemExit(1)` when a node failed. It now returns a dict of every node's result, keyed
by node name, and a failing node raises `FlowNodeError` (a subclass of `FlowError`, also
raised for invalid flows: cycles, duplicate names, unknown connections). Print the
result yourself and catch `FlowError` where you relied on the exit:

```python
from gwenflow.flows import FlowError, FlowRunner

try:
    results = FlowRunner("flows/news_summary.yaml").run()
except FlowError as e:
    print(e)
```

## Durable execution with Temporal

Install the extra with `pip install "gwenflow[temporal]"`. Attach `TemporalDurability` to
an agent or a flow and use them in an ordinary Temporal workflow: outside a workflow they
behave as usual; inside one, model requests, tool calls and flow nodes run as
activities, so a run survives worker crashes and restarts where it stopped.

```python
from temporalio import workflow
from temporalio.worker import Worker

with workflow.unsafe.imports_passed_through():
    from gwenflow import Agent
    from gwenflow.durability import TemporalDurability, worker_options
    from gwenflow.flows import Flow

agent = Agent(name="finance", llm=..., tools=[...], durability=TemporalDurability())
flow = Flow.from_file("news.yaml", durability=TemporalDurability())


@workflow.defn
class MorningBrief:
    @workflow.run
    async def run(self, prompt: str) -> str:
        news = await flow.arun()                   # each node is an activity
        return (await agent.arun(prompt)).content  # model and tools too


worker = Worker(client, task_queue="briefs", **worker_options(MorningBrief, agents=[agent]))
```

Each workflow run gets its own copy of the agent, with its own history, rebuilt
identically on replay. `AgentWorkflow` (tool approvals through a query and a signal),
`DurableFlow` (a flow definition as input, node progress as a query) and
`ClaimCheckCodec` (large payloads in S3 instead of the history) are ready to use.

Examples: [examples/agent_temporal.py](examples/agent_temporal.py) (a durable agent,
the simplest setup),
[examples/agent_temporal_human_approval.py](examples/agent_temporal_human_approval.py)
(a durable agent whose tool waits for a human approval) and
[examples/flow_temporal.py](examples/flow_temporal.py) (a flow run and
scheduled on Temporal). The full guide (activity timeouts and retries, approvals,
`continue_as_new`, `DurableFlow`, large payloads) is in
[docs/durability.md](docs/durability.md).

A node that exhausts its retries raises `FlowNodeError` in the workflow: catch it, or let
it fail the run (`worker_options()` declares it as a workflow failure).

Not supported yet in a workflow: a team or sub-agents (the worker refuses to start, and such
an agent still runs normally outside a workflow), and streaming.

## Context Management

An agent that works for a long time on one task never exceeds the model's context window. Before every request the history is measured against the window of the LLM actually called (anchored on the provider's last reported usage, so a tokenizer mismatch cannot drift) and compacted in tiers, cheapest first, until it is back under a target well below the trigger. That hysteresis keeps the prefix sent to the model identical between two compaction batches, so the provider's prompt cache stays valid.

| Tier | What it does | Cost |
|---|---|---|
| `DeduplicateReads` | keeps only the latest read of a file (coding tools), on every request | none |
| `ClampOversized` | head + tail of one oversized answer, tool result or tool argument | none |
| `ClearToolResults` | replaces old tool results by a one-line stub, the `keep_pairs` most recent kept | none |
| `SummarizeOlder` | folds the oldest messages into a running summary, a recent tail kept verbatim | one LLM call |
| `SlidingWindow` | drops the oldest messages, with a receipt | none |

Tool calls and their results always move together, and the task of the run, the first user message and anything marked with `pin()` survive every tier. A summarizer that fails never fails the run: the sliding window takes over for that batch.

Recommended configuration for a coding agent on a model served by vLLM with a 32K window:

```python
from gwenflow import Agent, ChatOpenAI
from gwenflow.memory import ChatSummaryMemoryBuffer
from gwenflow.memory.compaction import default_strategies
from gwenflow.tools import EditFileTool, GrepTool, ReadFileTool, ShellTool
from gwenflow.utils.tokens import hf_tokenizer

llm = ChatOpenAI(
    model="Qwen/Qwen3.6-27B",
    base_url="http://vllm:8000/v1",
    api_key="none",
    context_window=32768,             # the server's --max-model-len: overrides the model's nominal 262K
)
# `context_window="auto"` reads max_model_len from /v1/models instead; `fallback_context_window`
# only applies to a model that is in neither the table nor the server listing.
summarizer = ChatOpenAI(model="Qwen/Qwen3.6-27B", base_url="http://vllm:8000/v1", api_key="none")

history = ChatSummaryMemoryBuffer(
    max_fraction=0.85,                # compaction triggers at 85 % of the window (~27.8K)
    target_fraction=0.55,             # and stops at 55 % (~18K): a few batches, a stable prefix
    tokenizer_fn=hf_tokenizer("Qwen/Qwen3.6-27B"),   # count like the server does (pip install transformers)
    llm=summarizer,
    strategies=default_strategies(
        summarizer=summarizer,
        clear={"keep_pairs": 4, "exclude_tools": frozenset({"EditFileTool"}), "min_clear_tokens": 200},
        summarize={"keep_ratio": 0.4, "tool_result_max_chars": 400},
    ),
)

agent = Agent(
    name="coder",
    llm=llm,
    history=history,
    tools=[ReadFileTool(base_dir="."), GrepTool(base_dir="."), EditFileTool(base_dir="."), ShellTool(base_dir=".")],
    max_tool_output_tokens=2000,      # a long grep or file read is paged with read_tool_output
    warn_near_limits=True,            # the model is told to conclude when a limit is close
    on_context_usage=lambda u: print(f"context: {u.fraction:.0%} of {u.window_tokens:,} tokens"),
)
```

Without any of this, `Agent(llm=llm)` already compacts at 85 % of the window and summarizes with a copy of `llm`; `Agent(summarizer=cheaper_llm)` picks a cheaper model for the summaries. `agent.context_usage()` reports where the history stands, `agent.history.compact()` compacts on demand, and each compaction that triggers emits a `compact_messages` span with counts (never content).

**Without network access.** By default the history counts tokens with tiktoken, which downloads its encoding the first time it is used. In a container or an air-gapped deployment that download fails: the count then falls back to an estimate from the length of the text (3 characters per token, on the high side so the history compacts early rather than overflowing), with one warning in the logs. To count exactly offline, ship the encoding files and set `TIKTOKEN_CACHE_DIR`, or give the history a `tokenizer_fn`.

## Testing an agent without a model

`gwenflow.testing.ScriptedModel` is a model that plays a script instead of calling a provider. The agent runs its whole loop on it (tools, `prepare_tools`, output validators, streaming, a harness), with no network and no API key:

```python
from gwenflow import Agent
from gwenflow.testing import ScriptedModel, tool_call

model = ScriptedModel([
    tool_call("total", prefixes=["70"]),      # turn 1: the model calls a tool
    "Sales are 1 250 €.",                     # turn 2: its final answer
])
agent = Agent(llm=model, tools=[total])       # or: Harness.load("my_harness").build_agent(llm=model)

response = agent.run("What are the sales?")

assert response.content == "Sales are 1 250 €."
assert model.tools_offered[0] == ["total"]            # the tools offered with the first request
assert model.requests[1][-1].role == "tool"           # the second request carries the tool result
assert "accountant" in model.system_prompts[0]        # the system prompt of each request
```

| A turn of the script | What the model does |
|---|---|
| a text | answers with it |
| `tool_call(name, **arguments)`, or a list of them | calls the tools |
| a `ModelResponse` | returns it as it is (a `finish_reason`, a usage) |
| a function `(messages) -> turn` | decides from what the agent sent |

`model.requests`, `model.tools_offered` and `model.system_prompts` record each request, in order; `model.remaining` is the number of turns not played yet. A request beyond the end of the script raises `ScriptExhaustedError`. A teammate plays the same script as the agent that delegates to it.

The settings of a real client (`temperature`, `max_tokens`, `reasoning_effort`...) are accepted and kept, and change nothing in what is played: a harness with `model_settings` loads on a scripted model as on a real one. The harness applies them to a copy of the model, so a test reads them on `agent.llm` (`agent.llm.temperature`).

## Telemetry & Observability

Gwenflow ships with optional, standards-based tracing built on [OpenTelemetry](https://opentelemetry.io/) and the [OpenInference](https://github.com/Arize-ai/openinference) semantic conventions, so traces flow into **any** OTLP-compatible backend (Jaeger, Grafana Tempo, Arize Phoenix, Langfuse, Honeycomb, …).

It is **off by default and zero-overhead** until you enable it: when the telemetry packages aren't installed (or no `Telemetry()` is configured), every agent / LLM / tool / flow call is a transparent pass-through.

Install the extra and turn it on:

```bash
uv add "gwenflow[telemetry]"
```

```python
from gwenflow import Agent, ChatOpenAI, Telemetry

# One line enables OTLP export. Defaults to http://localhost:4318 (OTLP/HTTP).
Telemetry(organization="gwenflow")

agent = Agent(name="Researcher", llm=ChatOpenAI(model="gpt-6-luna"))
agent.run("What is the capital of France?")
```

Traces are organized so a backend can drill down from a whole organization to a single operation — **organization → project → session → trace → span**:

- **Organization** — `Telemetry(organization=...)`, reported as the standard OTel resource attribute `service.name` (used natively by Jaeger, Phoenix Arize). Fixed per process.
- **Per-request attributes** — attach anything to every span in a block with `tracer.context(metadata={...})`: a project, an environment, a session, … Nothing is privileged or required.
- **Trace** — one top-level call (`agent.run`, `flow.run`); spans nest automatically into an agentic tree (`Flow → Agent → LLM / Tool`) capturing model, token usage, latency, tool calls and status.

```python
from gwenflow.telemetry import tracer

# Fully flexible — every key is yours; nothing is assumed or required.
with tracer.context(metadata={"project.id": "support-bot", "session.id": "conversation-123"}):
    agent.run("...")

# Opt-in for the OpenInference session.id / user.id conventions (all args optional):
with tracer.session("conversation-123", user_id="user-42", metadata={"project.id": "support-bot"}):
    agent.run("...")
```

`metadata` keys are plain span attributes (blocks nest, inner keys win), so they stay compatible with any backend: your own tooling can build an `organization → project → session → trace → span` hierarchy from them, Jaeger shows them as filterable tags, and OpenInference tools (Phoenix Arize) recognise `session.id` / `user.id` if you choose to use those conventional keys. `session.id` is not a core OTLP concept — it is offered as opt-in, never imposed. (Resource-level fixed attributes can also be added via the standard `OTEL_RESOURCE_ATTRIBUTES` env var.)

## More Examples

Explore practical implementations and advanced scenarios in the [`examples/`](https://github.com/gwenlake/gwenflow/tree/main/examples) directory.

## Contributing to Gwenflow

We are very open to the community's contributions - be it a quick fix of a typo, or a completely new feature! You don't need to be a Gwenflow expert to provide meaningful improvements.

## Compliance & Licensing

To ensure **gwenflow** remains commercially friendly and safe for enterprise exploitation, we strictly monitor our dependency tree. We primarily allow permissive licenses (MIT, Apache-2.0, BSD) and systematically avoid "Strong Copyleft" licenses (such as AGPL or GPL) that could impact your source code.

### License Audit

We use `licensecheck` to automate this verification. You can audit the current dependencies locally by running:

```bash
uv run licensecheck --recursive
```

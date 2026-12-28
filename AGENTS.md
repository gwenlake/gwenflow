# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Cursor...) working in this repository.

## Ground rules

- Gwenflow is used in production. A new feature is opt-in: an agent or a tool that does not use it behaves exactly as before.
- Do not edit an existing test to make it pass. If one must change, say why in the pull request.
- Code, comments, docstrings and docs are in English, in the style of the surrounding code (ruff, line length 120, Google docstrings).
- `Agent` has four entry points, each with its own copy of the run loop: `run`, `arun`, `run_stream`, `arun_stream`. A behaviour wired into only some of them is a bug; test all four.
- A user-facing change comes with a `README.md` section (and `docs/durability.md` where Temporal is concerned) and a `CHANGELOG.md` entry.

## Commands

```bash
# Install all dependencies (including dev)
uv sync --all-groups --frozen

# Run tests
uv run pytest --record-mode=none

# Run a single test
uv run pytest tests/test_agents.py::test_name --record-mode=none

# Lint and format
uv run ruff format
uv run ruff check --fix

# Audit dependency licenses
uv run licensecheck --recursive
```

Tests use VCR cassettes (pytest-recording) to replay HTTP fixtures. Pass `--record-mode=all` to re-record live responses. The Temporal tests (`tests/test_durability_temporal.py`) start a local test server, downloaded by the SDK on first use; they are skipped when none is available, except in CI.

## Architecture

Gwenflow is a Python framework for orchestrating autonomous AI agent workflows.

### Core Abstractions

**Agent** (`gwenflow/agents/agent.py`) — the central orchestrator. Runs an agentic loop: calls the LLM, dispatches tool calls, appends results, repeats until no more tools are requested or `max_turns` is reached. Supports structured output via `response_model` (Pydantic), streaming, and RAG via an attached `Retriever`.

**ChatBase** (`gwenflow/llms/base.py`) — abstract base for all LLM providers. Each provider (OpenAI, Anthropic, Google, Mistral, Azure, Ollama, DeepSeek, Gwenlake) subclasses it and implements `invoke()` / `ainvoke()` / `stream()` / `astream()`. Tools are passed as OpenAI-format function-calling schemas.

**BaseTool** (`gwenflow/tools/tool.py`) — abstract base for all tools. `function_schema` holds the schema the LLM reads, built from the signature and the docstring of `_run`; `run()` / `arun()` execute the tool, with retries. Python functions are wrapped as tools by passing them to `Tool(...)` (e.g. `Tool(get_exchange_rate)`) or with `@agent.tool`.

**Flow** (`gwenflow/flows/flows.py`) — DAG-based multi-agent workflow. Nodes hold agent definitions and are connected by edges. Can be loaded from JSON/YAML. `AutoFlow` (`gwenflow/flows/autoflow.py`) generates a workflow automatically from a task description.

**Skills** (`gwenflow/skills/`) — reusable instruction sets that augment agents. A `Skill` bundles a name, instructions, and optionally tools. `SkillsToolset` converts a set of skills into callable tools for an agent.

**Memory** (`gwenflow/memory/`) — token-aware sliding-window buffer (`ChatMemoryBuffer`) that keeps conversation history within a token budget.

**Retriever / Vector Stores / Readers** — RAG pipeline: `SimpleDirectoryReader` (and format-specific readers) loads documents → vector store indexes them → `Retriever` queries at inference time and injects context into the agent.

### Data Flow

```
User input
  → Agent.run()
    → ChatBase.invoke()  (LLM call with tools + memory)
    → ToolCall dispatch  (BaseTool.invoke per tool)
    → loop until done
  → AgentResponse  (content, tool_calls, usage)
```

### Key Types (`gwenflow/types/`)

- `Message` — role + content (text or multi-modal parts)
- `Document` — text chunk with metadata for RAG
- `AgentResponse` — agent output with usage stats
- `ToolCall` / `ToolResponse` — tool invocation and result

### Module Map

| Package | Purpose |
|---|---|
| `gwenflow/agents/` | Agent, CodingAgent, sub-agents |
| `gwenflow/llms/` | LLM provider adapters (8 providers) |
| `gwenflow/tools/` | Built-in tools + MCP integration |
| `gwenflow/flows/` | Flow, AutoFlow, node handlers |
| `gwenflow/skills/` | Skill system and toolset |
| `gwenflow/memory/` | Conversation memory buffer |
| `gwenflow/retriever/` | RAG retriever |
| `gwenflow/vector_stores/` | Vector DB adapters |
| `gwenflow/readers/` | Document readers (PDF, DOCX, CSV, …) |
| `gwenflow/embeddings/` | Embedding provider adapters |
| `gwenflow/types/` | Shared data types |
| `gwenflow/utils/` | JSON, token counting, base64 helpers |
| `gwenflow/telemetry/` | OpenTelemetry tracing |
| `gwenflow/harness/` | Agents built from a directory or a file (`harness.yaml`, tools, skills, sub-agents) |
| `gwenflow/durability/` | Durable execution with Temporal (agents and flows) |
| `gwenflow/stores/` | File stores for long-term memory (local, S3, in memory) |
| `gwenflow/parsers/` | Text splitters |
| `gwenflow/reranker/` | Rerankers |

### Tests

- `tests/` — unit tests with VCR cassettes (HTTP replay)
- `internal_tests/` — integration tests (skills, flows, live LLM calls)

# Changelog

All notable changes to gwenflow are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.8.0] — 2026-12-27

### Added

- `RunContext` and `deps`: `agent.run(..., deps=session)` (also `arun`, `run_stream`, `arun_stream`)
  gives a run an object of the application, and a tool receives it by taking a `RunContext` as its
  first parameter (`def total(ctx: RunContext[Session], prefixes: list)`). The context is found by
  the annotation, never by the parameter's name, and the parameter is left out of the schema the
  model reads. It holds `deps`, `messages`, `usage`, `tool_name`, `tool_call_id`, `run_id` and
  `retry` (the attempt number of the call). Function tools, `BaseTool` subclasses, harness tools
  and skill script tools can take it; a teammate or a sub-agent receives the same `deps`. Nothing
  changes for an agent that passes no `deps` and for a tool that takes no context.
- `RunContext` in a durable run (Temporal): a tool that takes a context receives it in its
  activity. `deps` must be serializable by the workflow's data converter and is refused when the
  run starts otherwise (`DepsNotSerializable`); `TemporalDurability(deps_factory=...)`, sync or
  async, builds the tool's `ctx.deps` on the worker from the value the workflow carries.
  `ctx.retry` follows the attempts of the activity. `ctx.messages` and `ctx.usage` do not cross
  the activity boundary: reading them raises `RunContextFieldUnavailable`.
  `AgentWorkflow.run_agent(..., deps=...)` keeps `deps` across an approval wait. A tool without a
  context sends the same activity request as before, so running workflows replay unchanged.
- `Agent(prepare_tools=...)`: a function `(ctx: RunContext, tools) -> tools`, sync or async, called
  before every model request, that returns the tools to offer on that turn (a subset of the
  agent's tools, in the order it wants). It receives and returns `ToolDefinition` objects
  (exported from `gwenflow`): `name`, `description` and `parameters`, copies made for that request
  with no reference to the tool or to its function, so that nothing it writes can reach the
  agent's tools, which every run shares. A `description` or `parameters` it changes is what the
  model is sent for that request only; arguments are still validated against the function's
  annotations. A name it was not given is refused; the same name twice keeps the first. A call
  to a tool that was not offered is answered like a call to a tool that does not exist, and is
  never submitted for approval. The context budget counts what is sent. In a durable run it is
  called in the workflow, and a changed definition travels with the model request. An agent
  without `prepare_tools` sends the same requests as before.
- Output validators: `Agent(output_validators=[...], output_retries=1, on_output_invalid=...)` and
  `@agent.output_validator`. A validator receives the final answer (the text, or the parsed object
  with a `response_model`) and returns it, rewritten or not; raising `ModelRetry(message)` sends
  the message to the model, which answers again. After `output_retries` corrections the run ends
  with the new `finish_reason` `"output_invalid"`, with the text of `on_output_invalid` if given.
  In `run_stream` and `arun_stream` an agent with validators holds the text of an answer until it
  passes: no part of a refused answer is emitted. In a Temporal workflow the validators run in
  an activity (`validate_output`), with the `deps` built by `deps_factory`. An agent without
  validators is unchanged.
- `Agent(output_history="returned" | "model")`: which text of an answer the output validators
  accepted the conversation history keeps. `"returned"` (the default) keeps what the caller was
  given; `"model"` keeps what the model wrote, for validators that render the answer (placeholders
  replaced by values) and whose model must keep reading its own form. The caller receives the
  validators' result either way, and a refused answer is recorded the same way in both modes. Also
  `output_history` in `harness.yaml` and in a subagent's `AGENT.md`.
- `AgentResponse.output_retries`: the number of corrections the output validators asked for in
  the run.
- `Agent(dynamic_instructions=...)`: a function `(ctx: RunContext) -> str | None`, sync or async,
  called before every model request. The text it returns is added to the end of the system prompt
  for that request only; the rest of the prompt is unchanged. In a durable run it is called in the
  workflow. Also `dynamic_instructions` in `harness.yaml` and in a subagent's `AGENT.md`.
- Validation of tool arguments, opt-in: `Tool(function, validate_arguments=True)`, `BaseTool`
  subclasses, `@agent.tool(validate_arguments=True)`, and `Agent(validate_tool_arguments=True)` as
  the default of `@agent.tool`. The arguments the model sends are checked against the annotations
  with pydantic and converted (`"2025"` becomes `2025`); arguments that do not fit are not passed
  to the tool, and the model reads what is wrong as the result of its call (`ModelRetry`). Works in
  a durable run. A tool that validates has a typed schema, without `typed_schema=True` being
  written: the model is asked for what the validation accepts. `typed_schema=False` with
  `validate_arguments=True` is refused when the tool is built. Without the option nothing is
  validated or converted, as before.
- `gwenflow.testing`: `ScriptedModel`, a model that plays a script of turns (texts, `tool_call(...)`,
  `ModelResponse`s, functions) and records the requests, the tools offered and the system prompts,
  to test an agent or a harness without a provider. It accepts the settings of a real client
  (`temperature`, `max_tokens`...), so a harness with `model_settings` loads on it.
- `ModelRetry` raised by a tool: its message is the result of the tool call, the tool is not run
  again in place, and `ctx.retry` counts the calls sent back since the tool last succeeded. Works
  in a durable run.
- Harness: `prepare_tools`, `output_validators`, `output_retries` and `on_output_invalid` in
  `harness.yaml` and in the frontmatter of a subagent's `AGENT.md`. They name functions of the new
  `functions/*.py` folder of a harness (`file.function`), which are never offered to the model; a
  name that matches no function is refused when the harness is loaded. `Harness.functions` holds
  them, and `gwenflow harness check` lists the controls. A harness without these keys is unchanged.
- Tool schemas that follow the annotations, opt-in: `Tool(function, typed_schema=True)`,
  `BaseTool` subclasses (`MyTool(typed_schema=True)`), `@agent.tool(typed_schema=True)`, and
  `Agent(typed_tool_schemas=True)` as the default of `@agent.tool`. Also
  `function_to_json_schema(..., typed=True)`. `List[X]` and the other sequences become arrays of
  X, `Dict[str, X]` an object, `Optional[X]` X, `Literal` and `Enum` an `enum`, a pydantic model
  or a dataclass its JSON schema. Arguments are passed as the model sent them, without
  conversion. **The default is unchanged** (everything but the bare types is sent as `"string"`),
  so that existing tools keep receiving what they were written for. "Typed" is not the strict mode
  of a provider, which gwenflow does not turn on for tools.
- Harness: `typed_tool_schemas` and `validate_tool_arguments` in `harness.yaml` and in the
  frontmatter of a subagent's `AGENT.md`, for the functions of `tools/*.py` the harness wraps
  itself, and as the defaults of `@agent.tool` on the agent built.
  `build_agent(typed_tool_schemas=..., validate_tool_arguments=...)` replaces them. A tool file
  that builds its own `Tool(...)` objects, the tools given in code, those of the skills' scripts
  and the MCP tools are not changed. A harness without these keys is unchanged.
- Model catalog, verified on 2026-12-27. New, with their prices: `claude-opus-5-6`, `claude-sonnet-5-6`,
  `gpt-6.2-cyber`, `gemini-helium`, `mistral-5-flash`, `mistral-5-nano` (also `mistral-5-0-flash`,
  `mistral-5-0-nano`).

### Fixed

- An agent no longer fails without network access because of token counting. tiktoken downloads
  its encoding on first use, and the memory buffers count with it by default, so a run failed in
  a container or an air-gapped deployment. `num_tokens_from_string` (and
  `num_tokens_from_messages`) now fall back to an estimate from the length of the text, 3
  characters per token, with one warning; the download is tried once per process. An unknown
  encoding name still raises `ValueError`. With the encoding available, counts are unchanged.

## [1.7.1] — 2026-12-15

### Added

- Model catalog, verified on 2026-12-15. New: `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`,
  `gpt-6-cyber`, `gpt-5.6-cyber`, `gpt-5.3-codex`, `gpt-5.1`, `claude-fable-5-2`, `claude-mythos-5-2`,
  `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.7-flash`, `mistral-medium-3-5`,
  `zai-glm-5-4`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed`, `qwen4-max`, `qwen4-35b-a3b`, `qwen3.7-flash`, `glm-5.4`.
- Prices in the catalog: `lookup_model_info(model)["pricing"]`, in dollars per million tokens, in the
  format of `Agent.pricing`. It is the provider's standard rate for a short prompt; long-context and
  peak-hour rates are noted in `gwenflow/llms/models.py`. The key is missing for models that are shut
  down or have no first-party rate. gwenflow still computes no cost itself.

### Changed

- The Gwenlake API moves to `https://api.gwenlake.com`: `ChatGwenlake` defaults to
  `https://api.gwenlake.com/v1`, `GwenlakeEmbeddings` and `GwenlakeReranker` call the same `/v1`. A
  `base_url` given explicitly is untouched.
- Default model: `gpt-6-luna` for `ChatOpenAI`, `ResponseOpenAI`, the CLI and the `gwenflow.Agent` flow node, in place
  of `gpt-5-mini` (shut down by OpenAI on 2026-12-11) and `gpt-4o-mini` (shuts down on 2027-01-14). Without
  `reasoning_effort="none"` it refuses `temperature`.
- `ChatOpenAI` sends `reasoning_effort="none"` when an agent has tools and the effort is not set, for the models OpenAI
  refuses otherwise on Chat Completions (`gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra`, `gpt-5.6*`). Only on OpenAI's
  API: Azure, Gwenlake and any other `base_url` get the same request as before.
- `mistral-large-latest` is described as Mistral Large 4 (1,048,576 tokens, reasoning), which it now points to.
- `ChatAnthropic` streams up to 128,000 output tokens by default, instead of 32,000, on the Claude models
  missing from its table: Fable and Mythos 5.1 and 5.2, Opus 5 and 5.5, Sonnet 5.5, Haiku 5.5.

### Fixed

- `max_tokens` and `max_completion_tokens` work with OpenAI's reasoning models: `ChatOpenAI` sent both as
  `max_tokens`, which these models refuse.

## [1.7.0] — 2026-12-02

### Added

- `MCPServerStreamableHttp` (and `MCPServerStreamableHttpParams`): MCP servers over the Streamable
  HTTP transport, next to `MCPServerSse` and `MCPServerStdio`. In a harness, `- MCP: {url: ...,
  transport: streamable_http}` (or `http`); `sse` stays the default.
- The `headers` of an HTTP MCP server can be a function, synchronous or async. It is called before
  every HTTP request, in the context the run started in, so each tool call carries a fresh token
  of the current user.
- An async run (`arun`, `arun_stream`) opens one session per MCP server and keeps it until the run
  ends: the discovery and the tool calls share it (4 requests instead of 8 for a run with two
  calls on a Streamable HTTP server), and a stdio server is started once per run instead of once
  per call. The session lives in a task of its own (`MCPSession`), so a stream its consumer
  dropped closes it cleanly. A session lost mid-run falls back on one connection per call.
  Synchronous runs, and explicit sessions (`async with server:`) whose headers are a function,
  keep opening one connection per operation, as do the agents a run delegates to (handoff,
  sub-agent), which run in threads with an event loop of their own.
- Elicitation: `elicitation` on the three MCP servers takes the function (synchronous or async)
  that answers what a server asks the user in the middle of a tool call, an `MCPElicitation`
  with the message and the form's schema, or the page to open. A dict answers the form, `True`
  accepts, `False` declines, `None` cancels. Both shapes of the protocol are served: the request
  sent during the call (up to 2025-11-25) and the `InputRequiredResult` answered before the call
  is sent again (2026-07-28). Without it such a call fails, as before.
- `tool_prefix` on the MCP servers names their tools `<prefix>_<name>`; a warning reports tools
  of the same name in an agent's catalog.
- An MCP server that cannot be reached is named by the error. A failure that has a type of its own
  (`ConnectError`, `FileNotFoundError`) keeps it and gets a note; where the SDK only raised
  `ExceptionGroup: unhandled errors in a TaskGroup` (Streamable HTTP, a stdio command that exits
  at once, credentials the authorization server refuses), an `MCPConnectionError` gives the server
  and the cause.
- `auth` on the HTTP MCP servers (`MCPServerStreamableHttp`, `MCPServerSse`): an `httpx2.Auth`,
  such as the OAuth providers of the MCP SDK (`OAuthClientProvider`,
  `ClientCredentialsOAuthProvider`). The provider gets its token and renews it when the server
  answers 401, also in the middle of a run. Headers given as a function are sent to the MCP
  server only, not to the authorization server.
- An HTTP status the server answered is reported. A Streamable HTTP server that refuses the
  connection raises `MCPConnectionError` with the server and the status (`HTTP 401 Unauthorized`,
  `HTTP 404 Not Found` for a wrong URL) where the SDK raised an `ExceptionGroup` around
  `Server returned an error response` or `Not Found`. A tool call refused during a run keeps its
  `MCPError`, and its message ends with the status, which the model reads in the tool result.
- `read_timeout` on the three MCP servers: the seconds a server has to answer a tool call, so
  that a stdio server that hangs does not block a run forever. No limit by default, as before.
- Async tools: `Tool(async_function)` and `BaseTool._arun`. `arun` and `arun_stream` await them
  on the caller's event loop; `run` drives them with `asyncio.run`, and a durable agent runs them
  inside its `call_tool` activity.
- `MCPServer.aget_tools()` and `Agent.aget_all_tools()`: discovery on the caller's event loop.
- README section "MCP Servers".

### Changed

- An agent discovers the tools of its MCP servers when a run starts, on the caller's event loop,
  instead of when it is built: building an agent no longer connects to the servers, and `arun` /
  `arun_stream` work inside a running loop (FastAPI). There, `agent.run()` and `agent.run_stream()`
  raise an error that points to the async methods. One catalog is used for the whole run.
- With `arun` / `arun_stream`, async tools run on the caller's loop and synchronous ones in threads.
- A call to an MCP tool is sent once instead of three times: a call that failed or timed out
  (`read_timeout`) may have been executed by the server, and nothing says a remote tool can be run
  twice. The model reads the error and decides. `max_retries` on the MCP servers
  (`MCPServerStdio(params, max_retries=3)`) brings the attempts back for tools that allow it.
- An MCP server has `timeout` seconds to answer when its connection opens (5 s by default for SSE,
  30 s for Streamable HTTP; no limit for stdio unless `timeout` is given, nor with an `auth`, whose
  flow may wait for a user). A server that accepts the connection and stays silent, such as a
  Streamable HTTP endpoint given to `MCPServerSse`, raises `MCPConnectionError` instead of blocking
  the run for `sse_read_timeout` (300 s).
- The result of an MCP tool is sent to the model once. A server that returns structured content
  also sends it as text, and both reached the model, with the empty fields of each block
  (`"annotations":null,"meta":null`): the structured content is now sent alone when the text only
  repeats it (`{"count":1,"rows":[...]}` instead of `{"type":"text","text":"{\n  \"count\": 1, ...",
  "annotations":null,"meta":null,"structuredContent":{"count":1,"rows":[...]}}`), and a block no
  longer carries its empty fields. A result whose text says something else keeps its blocks next
  to `structuredContent`, as before. Code that read `json.loads(result)["text"]` on such a result
  reads the structured content instead.
- `mcp` is pinned to 2.3.0 and `httpx2` is a new dependency.

### Fixed

- A tool call left half-written by the provider's content filter was run, with empty or partial
  arguments: it is now refused like one cut by the output token limit, and a run whose calls are
  cut two turns in a row ends with the reason of the cut (`"content_filter"` or `"length"`).
- A `final_result` call cut by the output token limit could be taken as the whole answer when what
  was written of it validated (a schema whose fields all have defaults): it is now refused and the
  model answers again.
- A run raised `KeyError: 'id'` when the history held a tool call without an `id` (a history
  written by another system).
- A delegated agent stopped by the output token limit or the content filter without an answer was
  reported to the orchestrator as an empty, incomplete answer: it is now a failed delegation.
- `AgentResponse.to_dict()` and `ToolResponse.to_dict()` raised when the metadata of a tool result
  could not be copied; such a value is now kept by reference.
- An async function tool under `TemporalDurability` returned `<coroutine object ...>` to the model.

## [1.6.4] — 2026-11-30

### Fixed

- Durable agents (Temporal): activities no longer retry forever. Temporal's default retry
  policy has no limit, so a tool that kept failing blocked the run, and the model never saw
  the error. A tool now gets its own `max_retries` attempts (one if it requires approval),
  after which the model reads the error as a tool result, as outside Temporal. A model
  request gets 10 attempts (about 4 minutes), and a client error a retry cannot fix (400, 401, 403, 404...)
  fails the run at once. Other activities get 3 attempts. An explicit `retry_policy` still
  wins.
- Durable agents (Temporal): a model request longer than the heartbeat timeout (30 s by
  default) no longer fails. The model activities declared a heartbeat timeout but never sent
  a heartbeat, so the server timed them out and retried them; model requests, reasoning
  requests and compactions now report they are alive while they run.
- Durable agents (Temporal): an agent with a `reasoning_model` now works inside a workflow.
  Its reasoning step ran a second agent without durability, which failed every workflow task;
  it now runs as a `reasoning_request` activity. Nothing changes outside a workflow.
- Durable agents (Temporal): options a workflow cannot run (team, sub-agents, MCP servers
  sharing a name, `context_window="auto"`) are no longer refused when the agent is built, as
  such an agent runs unchanged outside a workflow. `worker_options()` refuses them when the
  worker starts, and a run that still reaches one fails with a non-retryable `UnsupportedAgent`
  error. Before, `context_window="auto"` made the workflow task fail and retry forever.
- Temporal tests: the server can be given with `TEMPORAL_TEST_SERVER_PATH` (test server) or
  `TEMPORAL_CLI_PATH` (local dev server); without a server, workflow tests are skipped with
  the reason instead of failing, except in CI where they still fail.

## [1.6.3] — 2026-11-24

### Added

- `finish_reason="length"` and `"content_filter"`: a run whose final answer was cut short by
  the model's output token limit or by the provider's content filter ends with that reason
  instead of `"stop"`, and `content` keeps what was produced. Every client reports it on the
  `ModelResponse` (OpenAI and the OpenAI-compatible clients, Mistral, Anthropic, Google, the
  Responses API; on the last chunk when streaming), through `normalize_finish_reason`; other
  reasons are unchanged. A tool call cut by the limit is not run: the model gets a tool result
  saying so and can make the call again, and the history keeps `{}` as its arguments (servers that
  parse past calls refuse half-written JSON). A call counts as cut when its arguments are incomplete
  JSON, or when it is the last call of the turn and nothing proves it whole (no arguments yet, or
  arguments the provider parsed itself, as Anthropic does outside streaming). A valid `final_result`
  beside a cut call is a whole answer and ends the run with `"stop"`. When its calls are cut two turns in a row
  (`MAX_CUT_SHORT_TOOL_TURNS`), the run stops with `"length"` and no `content` instead of
  retrying until `max_turns`. A structured answer cut short still gets the
  validation retries. A delegated agent's answer cut short is flagged as such to the orchestrator.
- `ToolReturn(return_value, metadata)`: a tool returns it when the application needs more than
  the text the model reads, the sources a search cited for instance. The model gets
  `return_value` (cast to text as before); `metadata` is never sent to it and reaches the
  application on `ToolResponse.metadata`, the tool message (`Message.extra["tool_metadata"]`,
  `TOOL_METADATA_KEY`, so in `AgentResponse.messages` and the history) and
  `AgentEventToolCompleted.tool_metadata`. `BaseTool.run()` / `arun()` return the `ToolReturn`
  (its value cast to text) for such a tool and text for any other, as before. The
  metadata is left out of the messages handed to the LLM client, so it can be any object. Under
  `TemporalDurability` it crosses the `call_tool` activity, so it must be serializable
  by the workflow's data converter.
- `AgentEventToolCompleted` now carries the `tool_name` and `tool_args` of the call it answers
  (the same `tool_args` as `AgentEventToolStarted`); both were left empty.

### Fixed

- A tool that returned `0`, `False`, `[]` or `{}` sent an empty result to the model: the value is
  now cast to text like any other (`"0"`, `"false"`, `"[]"`, `"{}"`). `None` is still an empty result.
- `ResponseOpenAI` raised on a response left `incomplete` by `max_output_tokens` or the content
  filter, losing the partial answer; it now returns it with `finish_reason="length"` /
  `"content_filter"`. An `incomplete` response for any other reason still raises.

## [1.6.2] — 2026-11-24

### Added

- Durable execution with Temporal, `gwenflow.durability` (install with
  `pip install 'gwenflow[temporal]'`). `TemporalDurability` attaches to an agent
  (`Agent(..., durability=TemporalDurability())`) or a flow
  (`Flow.from_file(..., durability=TemporalDurability())`). Outside a Temporal workflow it
  changes nothing. Inside one, model requests, tool calls, the compaction that calls the
  summarizer and flow nodes run as activities, and `agent.arun()` works on a per-run copy
  of the agent whose history is rebuilt identically on replay. Activity timeouts and
  retries are configurable globally, for model requests and per tool.
- `AgentWorkflow`: optional base workflow for durable agents; tool approvals are exposed
  through the `get_pending_approvals` query and decided with the `approve` signal.
- `DurableFlow`: ready-made workflow that runs a flow definition (`Flow.to_dict()`) and
  reports each node's state through the `progress` query.
- `ClaimCheckCodec` with `InMemoryBlobStore` and `S3BlobStore`: payloads above 128 KB
  (configurable) are stored in a blob store and the history keeps a reference.
- `worker_options(*workflows, agents=[...])`: the workflows, activities and sandbox
  configuration to pass to a Temporal `Worker`. A `FlowError` raised in workflow code
  (a node out of retries) fails the run instead of retrying the workflow task forever.
- `gwenflow[temporal]` optional extra (`temporalio>=1.35.0`). `import gwenflow` does not
  need it; only `import gwenflow.durability` does.
- Durable execution guide, `docs/durability.md`, and durable agent examples:
  `examples/agent_temporal.py` (the simplest setup) and
  `examples/agent_temporal_human_approval.py` (tool approvals).
- `Flow.arun()` and `Flow.run()` return every node's result, keyed by node name;
  `Flow.from_dict()` and `Flow.to_dict()` build and serialize a flow definition.
- Per-node `settings` (`timeout` in seconds, `retries`) and `credentials` (parameter
  name -> environment variable, resolved only when the node runs, so secrets stay out of
  flow files and durable histories).
- `AutoFlow.plan(query)` returns the planned `Flow` without running it, so it can be
  saved, reviewed or run durably.
- `gwenflow.registry`: built-in LLM providers and tools addressable by name
  (`make_llm("anthropic/...")`, `make_tools([...])`), shared by the CLI and flows.
- Identifiers are UUIDv7 (time-sortable; native on Python 3.14, polyfill before), and
  deterministic inside a workflow (`gwenflow.utils.durable.new_id()`).

### Changed

- Independent branches of a flow run in parallel: a node starts as soon as all its
  parents are done.
- `FlowRunner.run()` returns the results of every node as a dict instead of printing the
  result, and raises `FlowNodeError` (a `FlowError`) instead of exiting with
  `SystemExit(1)`. `gwenflow run` prints the flow's outputs (its sink nodes).
- Flows are validated when loaded: cycles, duplicate node names and connections to
  unknown nodes raise `FlowError`.
- The `gwenflow.Agent` flow node uses the provider given by the model prefix
  (`anthropic/…`, `mistral/…`) instead of always using the OpenAI client, and appends as
  context the parent outputs that the task does not reference with a `{node_name}`
  placeholder.
- `AutoFlow.run()` runs independent agents in parallel.
- Agent, response, memory and flow identifiers are UUIDv7 instead of UUIDv4.

### Deprecated

- `Agent(commands=...)` is accepted but ignored, with a `DeprecationWarning`; it will be
  removed in a later release.

### Removed

- Slash commands (`/help`, `/compact`, `/reset`, `/clear`, `/history`, `/cost`, `/tools`,
  `/summary`, `/system`, `/config`, `/save`, `/load`) and `AGENT_COMMANDS`: an input
  starting with a slash now always goes to the model. Use `agent.history.compact()`,
  `agent.history.reset()` and `agent.total_usage` directly.
- `gwenflow.agents.prompts`: its prompts now live in `gwenflow.agents.agent`
  (`PROMPT_PREVIOUS_INTERACTIONS`, unused, is gone).

### Fixed

- The `gwenflow.Agent` flow node ignored the provider of its `model` and could not be
  given tools (it now accepts `tools`, built-in tool names).

## [1.6.0] — 2026-11-17

### Added

- Harness, for agents whose skills depend on the user: `build_agent(only_skills=[...])` keeps the
  harness skills of these names, for the agent and its subagents (an unknown name is an error);
  `templating: jinja` in `harness.yaml` renders the prompt parts and the subagents' instructions as
  Jinja templates (`{% if 'quote' in skills %}`), with `skills` (the names of the skills the agent
  is built with) as a variable; requires the `gwenflow[harness]` extra. `- Skills: {script_tools: false}`
  and `Agent(skill_script_tools=False)` leave the tools of the skills' `scripts/` to the application.
- Harness: an agent described by files, with the key names of the Pydantic AI agent spec
  (`model`, `name`, `description`, `instructions`, `model_settings`, `capabilities`,
  `output_schema`, `metadata`); gwenflow adds `version`, `max_turns`, `guardrails`,
  `knowledge`, `tool_guidance` and `long_term_memory`. A harness directory holds
  `harness.yaml`, the prompt parts (in `harness.yaml` or in `system_prompt.md`,
  `guardrails.md`, `knowledge.md`, `tool_guidance.md`), `output_schema.json`, `skills/`,
  `subagents/<name>/AGENT.md` and `tools/*.py`. Capabilities: `Skills`, `MCP`, `Thinking`,
  `WebSearch`, `WebFetch` and any tool of `gwenflow.tools` by class name.
  `Agent.from_harness(path)` and `Agent.from_file(path)` (a Pydantic AI spec or a `.md`);
  `Harness.load(path).build_agent(...)` makes a new agent per call.
- `gwenflow harness check <path>` and `gwenflow harness schema`; the `gwenflow.Agent` flow
  node accepts `harness: <path>`.

### Changed

- The Gwenlake API is served by Atlas: `ChatGwenlake` defaults to
  `https://atlas.gwenlake.com/api/v1`, and `GwenlakeEmbeddings` / `GwenlakeReranker` (`gwenflow.api.Api`)
  to `https://atlas.gwenlake.com/api`, in place of the former gateway. A `base_url` given
  explicitly is untouched.
- `Agent(instructions="...")`: a string is rendered as written, a block of text under
  `## Instructions:`, no longer prefixed with `- `; a list is still rendered as bullets.

### Fixed

- `ChatOpenAI.stream` / `astream` lost the tool calls of a turn the server did not end
  on `finish_reason: "tool_calls"`: a server that ends it on `stop`, or with no reason
  at all (several local engines), got its calls dropped and the run ended without
  them. They are now always handed over, once, at the end of the stream.
- A tool call now always has an id of its own in the conversation it answers
  (`ChatOpenAI`, streamed or not): a server that sends none, or numbers its calls per
  turn (`call_1` every time), got an id that the history already used, so a result
  could be matched to another call (`DeduplicateReads` then blanked it as a duplicate).
  The server's id is kept unless it is empty or taken.

## [1.5.1] — 2026-11-03

### Added

- Sub-agents created on demand: `Agent(subagents=True)` adds a `spawn_agent` tool with
  which the model launches a fresh agent for a self-contained task and gets back only
  its final report. In each call the model writes the `description` and `prompt` and
  picks the sub-agent's `tools` among its own (nothing else is handed down; `spawn_agent`
  and the memory tools never are), the `skills` it may load among its own and, when
  `subagent_llm` is set, its `model` (`"fast"`: `subagent_llm`, `"strong"`: the
  orchestrator's model). An optional `output_schema` (a JSON Schema) makes the sub-agent
  answer in JSON, which the orchestrator gets back as such.
  Several calls in one turn run in parallel. `subagent_max_turns` caps each sub-agent.
  The spend is folded into the run's usage and `/cost`.
- `subagent_max_concurrency` (default 4, `None` for no limit, at least 1) caps the
  sub-agents running at once; the others wait for a slot, none is refused.
- `subagent_timeout` (seconds, default `None`): a sub-agent still running after it is
  stopped at its next turn and the orchestrator gets a failure it can act on
  (`delegation_timeout` in the trace). The clock starts once the sub-agent has a slot.
- Sub-agent events: `AgentEventSubagentStarted` (call id, sub-agent id, description,
  tools, skills, model) and `AgentEventSubagentCompleted` (finish reason, usage,
  duration) in every run's events; in `run_stream` / `arun_stream`, the sub-agents' own
  events are also forwarded live, tagged with `metadata["subagent_call_id"]`.
- Approvals inside sub-agents: a sub-agent may use tools declared with
  `requires_approval=True`. When it calls one, the orchestrator's run pauses with
  `finish_reason="approval_required"`; the requests are listed in `pending_approvals`
  with `ToolApprovalRequest.subagent_call_id` set to the `spawn_agent` call. The next
  `run(approvals={...})` hands the decisions to the sub-agent, which resumes where it
  stopped. A new message instead of an answer stops the paused sub-agent. Its state
  lives in memory: a paused sub-agent does not survive `/save` + `/load`.

- Telemetry of delegations: the `spawn_agent` tool span records the request
  (`gwenflow.subagent.description`, `.tools`, `.skills`, `.model`, `.model_name`), and
  every delegation span (`spawn_agent` and team `ask_*`) records
  `gwenflow.delegation.finish_reason` and is marked as failed when the delegated run hits
  `max_turns` or needs an approval; a refused `spawn_agent` request is marked
  `invalid_subagent_request`. A sub-agent is named `sub-agent: <description>`.
  `tracer.set_attributes({...})` sets attributes on the current gwenflow span.
- `AgentResponse.delegation_usage`: the share of `usage` spent by delegated agents (team
  handoffs and sub-agents) during the run. The `Agent Run` span reports it as
  `gwenflow.agent.delegated_llm_requests` and `gwenflow.agent.delegated_tool_calls`;
  `gwenflow.agent.llm_requests` and `gwenflow.agent.tool_calls` keep including it.

### Changed

- `Agent.run` and `Agent.run_stream` now run the delegation calls of one turn (team
  handoffs and `spawn_agent`) in parallel threads, as `arun` already did. Other tool
  calls still run one after the other, in order, and results keep the order of the calls.

- `finish_reason="interrupted"`: a stream (`run_stream`, `arun_stream`) closed or
  cancelled before the run ended. The spend so far still goes into `total_usage` and
  `/cost`, and the `Agent Stream` / `Agent Astream` span records it with that finish
  reason. `tracer.record_agent_result(response)` writes a run's counts on the current span.

### Fixed

- Tool calls had no span since 1.4.0: the `@tracer.tool` decorator had slid from
  `Agent.run_tool` onto `_calibrate_history`, so every "Tool Call" span wrapped a memory
  computation, with no `tool.name`, and no tool execution was traced. A delegated
  agent's spans therefore hung off the parent agent instead of the call that launched
  it, and a tool error handed back to the model (`tracer.mark_error`) marked the whole
  `Agent Run` span as failed even when the run recovered. Each tool call has its span
  again, and its errors stay on it.
- The `output.value` of `Agent Stream` / `Agent Astream` spans concatenated the content of
  every streamed event, tool results included (a sub-agent's whole report, every file
  read), then the final answer a second time. It now holds the run's answer only.
- A stream whose consumer stopped at the `completed` event (`if event.event_type ==
  "completed": break`), or left mid-run, lost the run's accounting: `finish_reason`,
  compaction usage and the `total_usage` update ran after that event, so they never ran,
  `/cost` missed the whole run, and the span ended as interrupted with no counts. The
  run is now settled before `completed` is emitted, and an interruption still records
  what was spent; a span whose stream stops after `completed` ends as OK.

## [1.5.0] — 2026-10-27

### Changed

- Slash commands (`/help`, `/compact`, `/cost`, `/save <path>`, `/load <path>`...) are
  now opt-in. `Agent(commands=True)` enables them all, `Agent(commands={"/compact",
  "/cost"})` a subset; by default nothing is intercepted and every input reaches the
  model. `/help` lists only the enabled commands and `/config` shows them. The
  argument-taking commands follow the same switch.

### Fixed

- Tools defined in a skill's `scripts/` directory are now registered on the agent
  automatically, as the README promised. `Agent.__post_init__` only added the three
  management tools (`list_skills`, `load_skill`, `read_skill_resource`), so the script
  functions were unreachable unless `tools=sd.get_tools()` was passed by hand. Passing
  them explicitly still works and no longer matters: script tools are deduplicated by
  name against the tools already on the agent.
- `GwenlakeReranker` assigned relevance scores by position, but `/v1/rerank` returns
  its entries sorted by score with an `index` per entry, so scores landed on the wrong
  documents. Scores now follow `index` when present; entries without it are still
  taken as positional. The test mock mirrors the live format.
- `GwenlakeReranker.rerank` wrote the relevance scores on the caller's `Document`
  objects (the list was copied, not the documents). It now returns copies and leaves
  the input untouched.
- `Skill.get_tools()` re-imported the skill's script files on every call, under one
  shared module name (`_skill_script`). Script files are now imported once per `Skill`
  and the tools cached (the automatic registration plus an explicit
  `tools=sd.get_tools()` no longer load them twice), each under its own module name
  (`gwenflow_skills.<skill>.<script>`) registered in `sys.modules`. Calling the tools
  is unchanged.

## [1.4.0] — 2026-10-23

### Fixed

- `ChatOpenAI._parse_response` (and so `ChatGwenlake`, `ChatDeepSeek`, `ChatOllama`...)
  crashed with `AttributeError: 'ReadFileTool' object has no attribute 'get'` whenever
  the model answered in plain text while tools that inherit `BaseTool` but not `Tool`
  were on offer — every `CodingAgent` run. The text-tool-call recovery now accepts any
  `BaseTool`. Only the OpenAI family had the bug (the other providers have no text
  recovery); every provider now types its tools as `BaseTool`, and
  `tests/test_llm_base_tools.py` pins schema building and plain-text parsing with
  BaseTool subclasses on offer for all nine LLM classes.
- The context window of a model served under another name was silently the 128k
  default: `lookup_model_info` now strips provider / organisation prefixes, ignores
  case and falls back on the longest known name followed by a separator
  (`mistral-small-3.2-24b-instruct-2506` -> `mistral-small-3.2-24b`). Matching ignores
  case end to end (`qwen/qwen3.6-35B-A3B` -> `qwen3.6-35b-a3b`), and a test pins the
  table keys to lowercase. An unknown model logs a warning once.
- `MODELS` refreshed (2026-10-23): GPT-6 Astra / Sol / Luna and GPT-6.1 Sol, Claude
  Fable 5.1, Opus 5.5, Sonnet 5.5, Haiku 5.5 and Mythos 5.1, Gemini 4 Argon, 3.8 Flash,
  3.6 Flash and 3.5 Flash-Lite, DeepSeek `deepseek-flash` / `deepseek-v4.1-flash` (dated
  builds such as `deepseek-v4-flash-0731` resolve through the prefix rule), Grok 4.6 and
  4.7, Mistral Large 4 (`mistral-large-4`), the Mistral `-latest` aliases, GLM 5.3 / 5.3
  Flash / 5.3 FlashX (Z.ai and via Mistral),
  Qwen3.8 Max / Flash and the Qwen3.8 open weights (27B, Flash-Next, 2.4T-A95B). Mistral
  windows and reasoning flags now match the `/v1/models` listing: Medium 3.5, Small 4
  and Ministral 14B / 8B are 262,144 tokens, Medium 3.5 and Small 4 are reasoning models.

### Added

- `context_window` on every LLM: an int overrides the table (a vLLM server started
  with a smaller `--max-model-len`), `"auto"` reads it from the server's `/models`
  listing (`max_model_len`, `context_length` or `context_window`) on OpenAI-compatible
  clients and falls back on the table.
- Token calibration: after each call the agent hands the provider's real prompt token
  count to the memory buffer (`observe_prompt_tokens`), which scales its budget
  (`token_scale`). tiktoken's `cl100k_base` under-counts for Mistral, Qwen or Gemma,
  so the history overflowed before compaction kicked in.
- Pass 0 of `ChatMemoryBuffer`, model-free and only when the history does not fit:
  results of a call repeated later with the same arguments are replaced by a stub,
  then the oldest tool results beyond `keep_recent_tool_results` (3) are replaced by
  a one-line stub naming the call, oldest first, until the window fits. It also
  works inside the live turn, where the summary never applies, and it spares
  `ChatSummaryMemoryBuffer` an LLM call whenever clearing is enough.
- `Agent.max_tool_output_tokens`: a longer tool result is set aside; the model gets
  its beginning, a reference and a `read_tool_output(ref, offset, length)` tool to
  page through the rest. Off by default.
- Context measured on the provider's own counts. The memory buffer anchors its size on
  the provider's last reported usage (`observe_usage`: prompt + completion tokens,
  which cover the system prompt, tool schemas and files) and estimates only the
  messages stored since; `used_tokens()` / `context_usage()` expose the result with
  the window, the limit and whether the window is known. The agent anchors after
  every reply, on all four run loops.
- `ChatMemoryBuffer.max_fraction` (exclusive with `token_limit`): the budget as a
  share of the model's context window, resolved on every request against the LLM
  actually called. **Default behaviour change:** the buffer an agent creates for
  itself now uses `max_fraction=0.75` instead of a `token_limit` frozen at
  construction, so replacing `agent.llm` moves the budget. A buffer passed
  explicitly is untouched.
- `fallback_context_window` on every LLM: used only when the model is unknown
  (`context_window` still overrides everything). `ChatBase.context_window_info()`
  says where the value comes from and whether it is assumed.
- `gwenflow.utils.tokens.hf_tokenizer(model)`: a `tokenizer_fn` backed by the Hugging
  Face tokenizer of the served model (optional `transformers` dependency), for
  buffers that must count like a Mistral, Qwen or Gemma server does.
- Compaction in tiers (`gwenflow.memory.compaction`).
  `ChatMemoryBuffer.compact()` now rewrites the stored history, cheapest
  strategy first, re-measuring after each one and stopping once the history is back
  under `target()`: `DeduplicateReads` (latest read of a file wins; on every request),
  `ClampOversized` (head + tail of one oversized answer, tool result or tool argument),
  `ClearToolResults` (`keep_pairs`, `exclude_tools`, `clear_tool_inputs`,
  `min_clear_tokens`), `SummarizeOlder` (the summary tier of `ChatSummaryMemoryBuffer`,
  now inside the live turn too, with a recent tail kept verbatim) and `SlidingWindow`.
  Strategies never mutate the messages they receive; a tier that raises is skipped and
  the sliding window always closes the chain. `strategies=[...]` replaces the tiers,
  `default_strategies()` builds them.
  **Default behaviour changes:** compaction is persisted in `messages` (the originals
  of what was altered are kept in `compactions[-1].removed`), the plain
  `ChatMemoryBuffer` compacts too (without summary), and compaction works in batches:
  it triggers at `max_fraction` (0.85 of the window for the agent's default buffer)
  and stops at `target()` (70 % of the limit by default, `target_fraction` /
  `target_tokens` to set it), so the prefix sent to the model, and the provider's
  prompt cache, stay stable between two batches. `get()` is unchanged as a last
  resort when the stored history still does not fit.
- Tool call / result pairing is guaranteed by construction (groups, see
  `tool_groups`), checked by `validate_tool_pairs`. The first user message, the last
  one (the live task, also pinned by the agent for the run) and any message marked
  with `compaction.pin()` survive every strategy. The task now survives a
  schema-validation retry.
- `/compact` works on every buffer and reports the tiers applied, the message and
  token counts before and after.
- A better summary. The summarizer gets a `<message>`-tagged transcript where every
  tool result is capped (`tool_result_max_chars`, 500) and text imitating the tags is
  escaped; the previous summary is handed back as a `<previous-summary>` block to
  update (keep what is still true, drop what is stale, add the new); user messages can
  be kept verbatim beside the summary (`keep_user_messages`, each capped at
  `keep_user_messages_max_chars`); an empty summary is retried once, then the sliding
  window takes over for that batch. The summary message now says it is second-hand,
  and a sliding-window cut leaves a one-line receipt (`SlidingWindow(receipt=True)`)
  so the model does not assume continuity.
- `Agent(summarizer=...)`: a (cheaper) model for the summaries. **Default behaviour
  change:** the summaries' tokens are now folded into `AgentResponse.usage` and
  `Agent.total_usage` of the run that triggered them (`/cost` shows the compaction
  block as a breakdown, "included above"), and a delegated worker's compaction is no
  longer counted twice.
- Observability. `Agent.context_usage()` / `ChatMemoryBuffer.context_usage()` return a
  `ContextUsage` (tokens used, window, limit, fraction, whether the window is known,
  whether the count is anchored on the provider); `Agent(on_context_usage=...)` is
  called with it before every request. `Agent(warn_near_limits=True)` adds a
  request-scoped "Context notice" to the system prompt when `warning_threshold` of the
  budget or of `max_turns` is reached (URGENT) and when compaction is imminent or
  `critical_remaining_turns` are left (CRITICAL), so the model concludes instead of
  seeing its history rewritten; nothing is written in the history. Each compaction
  that triggers emits a `compact_messages` span with the strategies applied and the
  message and token counts before and after, never the content
  (`tracer.span(name)` is the generic helper behind it).

## [1.3.0] — 2026-10-12

### Added

- **Long-term markdown memory** (`gwenflow.memory`). Files live under a virtual
  `/memories` root in a `MemoryStore` (async protocol with a sync `read` hook,
  optimistic `expected_version` locking, path validation that rejects traversal);
  `InMemoryMemoryStore` and `LocalFileMemoryStore` are the reference backends.
  `MemoryToolset` mirrors `SkillsToolset`: always-loaded core files rendered in a
  `## Memory` block, an index of topic files (path + frontmatter description) read
  on demand with `read_memory`, and the editing tools `memory_edit`, `memory_write`,
  `write_topic_file` (frontmatter generated) and, for curators, `memory_move`.
  The toolset works on an in-process working copy (`aload()` before the run,
  `aflush()` after): tools stay sync, every dirty file is flushed independently
  and this run's edits are replayed on a fresh copy after a version conflict.
  `MemoryConsolidator` rewrites files from a turn's messages with one cheap LLM
  call and returns the entities seen (`merge_entities` keeps them additively);
  `MemoryCurator` runs an `Agent` that merges candidates, deduplicates and
  archives unread files. Prompt texts are grouped in `gwenflow.memory.long_term.prompts`. New `Agent.memory` field; the block is placed after the
  JSON schema and before knowledge/context so a stable prompt prefix stays
  cacheable. Not rendered when `system_prompt` is set (same as skills).
- **Automatic recall** (`gwenflow.memory.long_term.recall`): `MemoryToolset.aload(query=...)`
  matches the request against the topic index (file names, descriptions,
  identifiers) and renders the matching files in the prompt, without an LLM
  call; `read_memory` remains the fallback. Generic function words only are
  ignored; applications add their domain words with `recall_stopwords`.
  `MemoryToolset(tools=...)` exposes a subset of the tools (a conversational
  agent typically keeps `read_memory` and `memory_edit`), and the protocol
  follows what is exposed. `MemoryConsolidator` updates the recalled topic
  files and may create new ones under `creatable_prefixes` (never a file it was
  not shown, see `known_paths`); `ConsolidationResult.failed` tells a failed
  call from "nothing to change". A topic file's `type` defaults to its directory.
- Example: `examples/agent_long_term_memory.py` walks through the tools, an
  agent with memory, the consolidator and the curator on the same files.
- `gwenflow.utils.markdown.parse_frontmatter` / `render_frontmatter`; `Skill`
  delegates to it. `gwenflow.memory.base.render_messages_as_text` (lifted from
  `ChatSummaryMemoryBuffer`, with per-message truncation).

## [1.2.5] — 2026-10-12

### Fixed

- **Structured output + tools on OpenAI-compatible servers.** Sending
  `response_format` (JSON schema) together with `tools` works with OpenAI, but
  many OpenAI-compatible servers (vLLM, DeepSeek, Scaleway, Ollama...) apply the
  JSON grammar from the first token, so the model could never emit a tool call:
  it answered in JSON right away and hallucinated the data it should have
  fetched. The agent now withholds `response_format` while tools are on offer
  and instead exposes the schema as a `final_result` tool (pydantic-ai's
  approach): calling it ends the run with the validated arguments as
  `response.parsed`, invalid arguments are fed back to the model as the tool
  result, and other tool calls in the same turn are not executed. A model that
  "calls" the schema by its own title (Qwen, Llama...) is handled the same way.
  Plain JSON text is still accepted; when it fails validation the retry turn
  forces a `final_result` call through a named `tool_choice`, so
  `response_format` is never sent together with tools. Agents without tools
  are unchanged. A named `tool_choice` in the OpenAI shape
  (`{"type": "function", "function": {"name": ...}}`) is now translated for
  Anthropic, Google and the OpenAI Responses API; it was passed through
  verbatim before. `ChatAnthropic` also honours string `tool_choice` values
  (`"required"`/`"any"` → `{"type": "any"}`, `"none"` → `{"type": "none"}`)
  instead of always sending `{"type": "auto"}`.

## [1.2.4] — 2026-09-16

### Fixed

- **Streamed tool calls against non-OpenAI servers.** `ChatOpenAI.stream()` /
  `astream()` accumulated delta fragments onto a `ToolCall` built from the first
  fragment and matched fragments by `id`. vLLM (and other OpenAI-compatible
  servers) opens a tool call with `arguments=None` where OpenAI sends `""`, so
  the next fragment raised `TypeError: unsupported operand type(s) for +=:
  'NoneType' and 'str'` — surfaced as `RuntimeError: Error in calling openai
  API: ...`. Every request that triggered a tool failed. Fragments are now keyed
  by `index`, which is what the streaming protocol uses to tell parallel calls
  apart. This also fixes three related cases: a fragment with no `function`
  object (it is `Optional` in the SDK), a server that never sends an `id` (two
  calls were silently merged into one), and a server that repeats `id`+`name` on
  every fragment (the name was duplicated).
- **Dead `except` clauses in the Gwenlake embeddings and reranker.** Both caught
  `requests.exceptions.RequestException` around a call made with an
  `httpx.Client`, so a network failure propagated raw instead of becoming the
  intended `ValueError`. The exception wrapped by tenacity's `RetryError`
  therefore changes from `ConnectError` to `ValueError`.

### Changed

- **`import gwenflow` no longer loads every vendor SDK**, dropping resident
  memory from ~148 MiB to ~56 MiB per process. Backends, tools, readers and
  `CodingAgent` resolve lazily (PEP 562); `networkx` and the S3 helpers are
  imported where they are used. No dependency was removed and no public name
  moved — `from gwenflow import ChatAnthropic` works exactly as before, the SDK
  simply loads on first access. Note that `from gwenflow import *` resolves
  every name in `__all__` and therefore forfeits the saving; use explicit
  imports.

## [1.0.0] — 2026-05-25

First stable release. The API surface is now committed and any breaking change
will warrant a 2.x. This release brings native SDK adoption for Anthropic /
Mistral / Google, end-to-end thinking handling across providers, and full
multi-modal input/output.

### ⚠️ Breaking changes — migration guide

| Before | After |
|---|---|
| `from gwenflow.llms import ChatGemini` | `from gwenflow import ChatGoogle` *(renamed for consistency with `ChatOpenAI`, `ChatAnthropic`, etc.)* |
| `Message(role="...", reasoning_content="...")` | Field removed — was never sent on the wire. Use `Message.thinking_parts` for echo-back where the provider requires it (Anthropic extended thinking). |
| `ModelResponse.to_openai()` | Removed from the type. Use `response_to_openai_dict(response)` from `gwenflow.llms.openai` (or the provider-specific equivalents in `deepseek.py`, `anthropic.py`, `google.py`). |
| `MessageContent = TextContent \| ThinkingContent \| ToolCall` | Split into `MessageContent` (input, no thinking) and `ResponsePart` (output, includes `ThinkingContent`). `Message.content` now uses `MessageContent`; `ModelResponse.parts` uses `ResponsePart`. |
| `gwenflow.llms.models.MODELS["deepseek-r1"]` | Renamed to `"deepseek-reasoner"` to match the actual DeepSeek API model name. |
| `ChatMistral` / `ChatGoogle` via the OpenAI-compat endpoint | Now use the native `mistralai` and `google-genai` SDKs. Same `ChatBase` API — translation happens internally. |

### Added

- **Multi-modal input** — `ImageContent`, `AudioContent`, `FileContent` content
  parts with `from_url` / `from_path` / `from_bytes` helpers. Each provider's
  adapter translates to its native wire format (`image_url` for OpenAI,
  `image` block for Anthropic, `inline_data` for Google).
- **Multi-modal output** — audio from `gpt-4o-audio-preview` surfaced via
  `response.audio` (an `AudioContent` aggregating streamed chunks).
  `response.images` exposes generated images.
- **Thinking / reasoning, uniform across providers**
  - OpenAI gpt-5 / o-series: `reasoning_effort` param on `ChatOpenAI`, full
    reasoning summaries via `ResponseOpenAI` (Responses API).
  - Anthropic: `thinking={"type": "enabled", "budget_tokens": N}` on
    `ChatAnthropic`, with signature preservation for extended-thinking +
    tool-use turns.
  - Mistral Magistral: `ThinkChunk` parsing.
  - Google Gemini 2.5: `thinking={"include_thoughts": True, "thinking_budget": N}`
    on `ChatGoogle`, with `thought_signature` echo-back.
  - DeepSeek-R1: `reasoning_content` parsed natively.
  - Local models (Ollama qwen3, deepseek-r1 distills, gemma3): inline
    `<think>...</think>` extracted via `ChatOllama`'s default
    `extract_think_tags=True` (handles tags split across stream chunks).
  - Agent-level: `AgentEventThinking` events on streams,
    `AgentResponse.reasoning_content` accumulates across turns.
- **Native SDKs** — `ChatMistral` uses `mistralai>=1.5`, `ChatGoogle` uses
  `google-genai>=1.0`. Both support: invoke / ainvoke / stream / astream,
  tool calls, structured output, multi-modal input, thinking.
- **Top-level exports** — `ChatGoogle`, `ChatMistral`, `ChatDeepSeek` now
  importable directly: `from gwenflow import ChatMistral`.
- **Provider response serializers** — `response_to_openai_dict`,
  `response_to_deepseek_dict`, `response_to_anthropic_dict`,
  `response_to_google_dict` for serializing a `ModelResponse` back to each
  provider's wire shape.
- **Tests** — 64 new pytest tests covering multi-modal input/output, native
  Mistral/Google adapters, audio output parsing, Skills regression, MCP
  client integration, and memory buffer behavior.

### Changed

- **`ChatMemoryBuffer`** — multi-modal-aware token counting (image/audio/file
  parts get proper per-type token estimates instead of being stringified to
  their Python `repr`). Includes `tool_calls`, `thinking_parts`, and `name`
  fields in the token total.
- **`Message.to_openai()`** — translates `list[MessageContent]` to the OpenAI
  multi-modal wire shape (`{"type": "text", ...}`, `{"type": "image_url", ...}`,
  `{"type": "input_audio", ...}`, `{"type": "file", ...}`).
- **`ChatAnthropic._format_messages`** — handles `ImageContent`, `FileContent`
  (`document` block), rejects `AudioContent` with `NotImplementedError`.
- **`Agent.run` / `arun` / `run_stream` / `arun_stream`** — emit
  `AgentEventThinking` for native model thinking, attach
  `_message.thinking_parts = self.llm.get_thinking_parts(response)` for
  echo-back, accumulate thinking across turns.

### Fixed

- **OpenAI `_parse_response`** — used to assign `block.message.content` to
  `ThinkingContent` instead of `reasoning_content`, and the `hasattr` check
  was always true. Now reads `reasoning_content` (DeepSeek/Mistral/Gemma) or
  `reasoning` (gpt-5/o-series) correctly.
- **OpenAI streaming** — thinking deltas (`delta.reasoning_content` /
  `delta.reasoning`) were silently dropped. Now emitted as `ThinkingContent`
  chunks.
- **Anthropic streaming** — `signature_delta` events now captured into
  `ThinkingContent.extra["signature"]` so extended thinking with tools works
  across multi-turn conversations.
- **`Skill.get_tools()` / `SkillsToolset.get_tools()`** — imported
  `FunctionTool` which doesn't exist. Now uses `Tool(callable)`.
- **`ChatMemoryBuffer.get()`** — inner pruning loop had no bound check, could
  decrement `message_count` below zero leading to wrong slicing. Now bounded.
- **`ChatMemoryBuffer`** — pre-filter clamping used to crash on multi-modal
  content (`list.split()` doesn't exist) and on `None` content. Now only
  clamps text portions.
- **`reason()` / `areason()`** — removed dead `<think>` regex (the LLM-level
  extractor handles tags now).

### Removed

- `Message.reasoning_content` — was never read by any provider, dead field.
- `ModelResponse.to_openai()` — provider-specific code didn't belong on a
  provider-neutral type.

[1.0.0]: https://github.com/gwenlake/gwenflow/releases/tag/v1.0.0

from __future__ import annotations

import abc
import asyncio
import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from typing_extensions import NotRequired, TypedDict

from gwenflow.logger import logger
from gwenflow.tools.tool import BaseTool, _require_sync_context

DEFAULT_SSE_READ_TIMEOUT = 300
"""Seconds an HTTP MCP server may stay silent on an open stream."""

SHUTDOWN_GRACE_SECONDS = 3
"""Seconds a session has to close before its task is cancelled (a subprocess that hangs)."""


class MCPConnectionError(RuntimeError):
    """An MCP server could not be reached, where the SDK only reports a group of errors.

    The message names the server and the cause. A failure that already has a
    type of its own (`ConnectError`, `FileNotFoundError`) is raised as it is.
    """


if TYPE_CHECKING:
    # The `mcp` SDK drags a whole Starlette/uvicorn stack in (~14 MiB of RSS) that
    # a client-side deployment never runs. Annotations are strings here thanks to
    # `from __future__ import annotations`, so the SDK is only imported for real
    # where a connection is actually opened.
    from mcp import Client, ClientSession
    from mcp.client import Transport
    from mcp.types import CallToolResult
    from mcp.types import Tool as MCPToolDef


@dataclass(kw_only=True)
class _MCPTool(BaseTool):
    """A Tool wrapping a single MCP server tool call."""

    _mcp_name: str = ""
    _mcp_description: str = ""
    _mcp_parameters: dict = field(default_factory=dict)
    function: Callable = None

    def __post_init__(self) -> None:
        self.name = self._mcp_name
        self.description = self._mcp_description
        self.parameters = self._mcp_parameters
        self.function_schema = {
            "type": "function",
            "function": {
                "name": self._mcp_name,
                "description": self._mcp_description,
                "parameters": self._mcp_parameters,
            },
        }

    def run(self, **kwargs: Any) -> str:
        if inspect.iscoroutinefunction(self.function):
            _require_sync_context("tool.arun(...)")
        return super().run(**kwargs)

    def _run(self, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.function):
            return asyncio.run(self.function(**kwargs))
        return self.function(**kwargs)

    async def _arun(self, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self.function):
            return await self.function(**kwargs)
        return await super()._arun(**kwargs)


def _result_to_str(result: CallToolResult) -> str:
    # Explicit JSON null is a valid structured result on modern MCP servers.
    has_structured = "structured_content" in result.model_fields_set
    blocks = [item.model_dump(mode="json") for item in result.content]
    if result.is_error:
        payload = {"isError": True, "content": blocks}
    elif not blocks:
        return json.dumps(result.structured_content, ensure_ascii=False) if has_structured else ""
    elif len(blocks) == 1:
        # Keep fields such as "text" directly accessible to existing callers.
        payload = blocks[0]
    elif has_structured:
        payload = {"content": blocks}
    else:
        return json.dumps(blocks)

    if has_structured:
        payload["structuredContent"] = result.structured_content
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _root_cause(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return error


LOST_HTTP_STATUS = "Server returned an error response"
"""What the SDK reports for an HTTP error that carries no JSON-RPC error: the status is gone."""

NO_SUCH_ENDPOINT = "Not Found"
"""What the SDK reports for a 404 before a session exists: a wrong URL reads as an unknown method."""

MAX_HTTP_ERRORS = 16

_HttpErrors = dict[Any, str]
"""The latest HTTP errors of one connection, by JSON-RPC request id."""


def _http_error(
    error: BaseException, http_errors: _HttpErrors, reported_as: tuple[str, ...] = (LOST_HTTP_STATUS,)
) -> str | None:
    """The HTTP status behind an error the SDK reports without it, e.g. `HTTP 401 Unauthorized`."""
    if not http_errors or getattr(error, "message", None) not in reported_as:
        return None
    return http_errors.popitem()[1]


def _describe_status(response: Any) -> str:
    status = f"HTTP {response.status_code} {response.reason_phrase}".rstrip()
    if response.status_code in (401, 403):
        status += " (the server refused the credentials: see `headers` and `auth`)"
    return status


_Headers = Mapping[str, str]
_HeaderSource = _Headers | Callable[[], _Headers | Awaitable[_Headers]]


async def _resolve_headers(source: _HeaderSource | None) -> dict[str, str] | None:
    headers = source() if callable(source) else source
    if inspect.isawaitable(headers):
        headers = await headers
    return dict(headers) if headers is not None else None


class MCPServerSseParams(TypedDict):
    url: str
    headers: NotRequired[_HeaderSource]
    """A mapping, or a function (async or not) called for every HTTP request."""
    auth: NotRequired[Any]
    """An `httpx2.Auth`, e.g. the SDK's `OAuthClientProvider`: it answers a 401 and renews its token."""
    timeout: NotRequired[float]
    sse_read_timeout: NotRequired[float]
    read_timeout: NotRequired[float]


class MCPServerStreamableHttpParams(MCPServerSseParams):
    terminate_on_close: NotRequired[bool]


class MCPServerStdioParams(TypedDict):
    command: str
    args: NotRequired[list[str]]
    env: NotRequired[dict[str, str]]
    cwd: NotRequired[str | Path]
    encoding: NotRequired[str]
    encoding_error_handler: NotRequired[Literal["strict", "ignore", "replace"]]
    read_timeout: NotRequired[float]


class MCPServer(abc.ABC):
    """Base class for MCP servers."""

    @abc.abstractmethod
    async def connect(self) -> None:
        pass

    @abc.abstractmethod
    async def cleanup(self) -> None:
        pass

    @abc.abstractmethod
    async def list_tools(self) -> list[MCPToolDef]:
        pass

    @abc.abstractmethod
    async def call_tool(self, tool_name: str, arguments: dict[str, Any] | None) -> CallToolResult:
        pass

    @property
    @abc.abstractmethod
    def name(self) -> str:
        pass

    def get_tools(self) -> list[BaseTool]:
        """Synchronously fetch all tools from the server."""
        _require_sync_context("server.aget_tools()")
        return asyncio.run(self.aget_tools())

    async def aget_tools(self) -> list[BaseTool]:
        """Fetch tool definitions in the caller's event loop."""
        await self.connect()
        try:
            return [self._as_tool(tool) for tool in await self.list_tools()]
        finally:
            await self.cleanup()

    @abc.abstractmethod
    def _as_tool(self, mcp_tool: MCPToolDef) -> BaseTool:
        pass


@dataclass
class _BoundSession:
    """Expose the raw session while routing tool operations through its SDK client when available."""

    session: ClientSession
    api: Client | ClientSession
    streamable_http: bool
    http_errors: _HttpErrors = field(default_factory=dict)
    _listed_tools: set[str] = field(default_factory=set, init=False)

    @contextmanager
    def _http_status(self) -> Iterator[None]:
        """Put the HTTP status back in the error of a request the server refused over HTTP."""
        try:
            yield
        except Exception as e:
            status = _http_error(e, self.http_errors)
            if status is None:
                raise
            from mcp.shared.exceptions import MCPError

            raise MCPError(e.code, f"{e.message}: {status}", e.data) from e

    async def list_tools(self, *, until: str | None = None) -> list[MCPToolDef]:
        with self._http_status():
            return await self._list_tools(until=until)

    async def _list_tools(self, *, until: str | None = None) -> list[MCPToolDef]:
        from mcp.types import PaginatedRequestParams

        definitions: list[MCPToolDef] = []
        seen_cursors: set[str] = set()
        page = await self.session.list_tools()
        while True:
            definitions.extend(page.tools)
            if page.next_cursor is None or any(tool.name == until for tool in page.tools):
                break
            if page.next_cursor in seen_cursors:
                raise RuntimeError("MCP server repeated a tools/list pagination cursor")
            seen_cursors.add(page.next_cursor)
            page = await self.session.list_tools(params=PaginatedRequestParams(cursor=page.next_cursor))
        self._listed_tools = {tool.name for tool in definitions}
        return definitions

    async def call_tool(self, name: str, arguments: dict[str, Any] | None) -> CallToolResult:
        from mcp.types.version import MODERN_PROTOCOL_VERSIONS

        if (
            self.streamable_http
            and arguments
            and name not in self._listed_tools
            and self.session.protocol_version in MODERN_PROTOCOL_VERSIONS
        ):
            # The SDK derives Mcp-Param-* headers from this authenticated session's listing.
            await self.list_tools(until=name)
        with self._http_status():
            return await self.api.call_tool(name, arguments)


class MCPSession:
    """A connection to an MCP server, kept open by a task of its own.

    The SDK's transports must be closed by the task that opened them. Owning
    the connection in a dedicated task lets any task open, use and close the
    session: an agent run, the tool calls it awaits in parallel, the finalizer
    of a stream its consumer dropped.
    """

    def __init__(self, server: _SessionMCPServer) -> None:
        self.server = server
        self.bound: _BoundSession | None = None
        self._ready = asyncio.Event()
        self._closing = asyncio.Event()
        self._error: BaseException | None = None
        self._task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    async def open(cls, server: _SessionMCPServer) -> MCPSession:
        session = cls(server)
        session._loop = asyncio.get_running_loop()
        session._task = asyncio.create_task(session._own(), name=f"mcp:{server.name}")
        try:
            await session._ready.wait()
        except BaseException:
            session._task.cancel()
            raise
        if session._error is not None:
            raise session._error
        return session

    async def _own(self) -> None:
        try:
            async with self.server._open_client() as bound:
                self.bound = bound
                self._ready.set()
                await self._closing.wait()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if not self._ready.is_set():
                self._error = e
            else:
                logger.warning(f"MCP server {self.server.name}: connection lost: {_root_cause(e)}")
        finally:
            self.bound = None
            self._ready.set()

    @property
    def alive(self) -> bool:
        return self.bound is not None and self._task is not None and not self._task.done()

    def usable(self) -> bool:
        """Alive, and reached from its own event loop.

        A delegated agent runs in a thread with an event loop of its own: the
        streams of this session belong to the loop that opened it, so that
        agent opens its own connections.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        return self.alive and loop is self._loop

    async def close(self) -> None:
        if self._task is None or self._task.done():
            return
        self._closing.set()
        _, pending = await asyncio.wait({self._task}, timeout=SHUTDOWN_GRACE_SECONDS)
        if pending:
            logger.warning(f"MCP server {self.server.name}: session did not close in time, cancelling it")
            self._task.cancel()
            await asyncio.wait({self._task})


class _SessionMCPServer(MCPServer, abc.ABC):
    """Base for MCP servers that communicate via a ClientSession."""

    _connect_mode: Literal["auto", "legacy"] = "auto"
    _streamable_http = False

    def __init__(self, tool_prefix: str | None = None) -> None:
        self.tool_prefix = tool_prefix
        self._bound: ContextVar[_BoundSession | None] = ContextVar("mcp_session", default=None)
        self._exit_stack: ContextVar[AsyncExitStack | None] = ContextVar("mcp_exit_stack", default=None)
        self._session: ContextVar[MCPSession | None] = ContextVar("mcp_run_session", default=None)

    @property
    def session(self) -> ClientSession | None:
        bound = self._bound.get()
        return bound.session if bound else None

    @session.setter
    def session(self, session: ClientSession | None) -> None:
        self._bound.set(_BoundSession(session, session, self._streamable_http) if session is not None else None)

    @abc.abstractmethod
    def _create_streams(self) -> Transport:
        pass

    def _streams(self, http_errors: _HttpErrors) -> Transport:
        """The transport of one connection; an HTTP one records in `http_errors` the statuses the SDK drops."""
        return self._create_streams()

    def _read_timeout(self) -> float | None:
        """Seconds a server has to answer one request (`read_timeout`); no limit unless asked."""
        return getattr(self, "params", {}).get("read_timeout")

    @asynccontextmanager
    async def _open_client(self) -> AsyncIterator[_BoundSession]:
        from mcp import Client

        connected = False
        http_errors: _HttpErrors = {}
        try:
            async with Client(
                self._streams(http_errors),
                mode=self._connect_mode,
                cache=None,
                read_timeout_seconds=self._read_timeout(),
            ) as client:
                connected = True
                yield _BoundSession(client.session, client, self._streamable_http, http_errors)
        except Exception as e:
            cause = _root_cause(e)
            status = None if connected else _http_error(cause, http_errors, (LOST_HTTP_STATUS, NO_SUCH_ENDPOINT))
            if status is not None:
                # The SDK only says "Server returned an error response" or "Not Found": name the server and the status.
                raise MCPConnectionError(f"MCP server {self.name}: connection failed: {status}") from e
            if connected or not isinstance(cause, (OSError, TimeoutError, _transport_errors())):
                raise
            if not isinstance(e, BaseExceptionGroup):
                # The error keeps its type (`ConnectError`, `FileNotFoundError`); its traceback names the server.
                e.add_note(f"MCP server {self.name}: connection failed")
                raise
            # A bare "unhandled errors in a TaskGroup" says nothing: name the server and the cause.
            raise MCPConnectionError(
                f"MCP server {self.name}: connection failed: {type(cause).__name__}: {cause}"
            ) from e

    async def open_session(self) -> MCPSession:
        """Open a session to keep for several operations; `bind_session` gives it to the current context."""
        return await MCPSession.open(self)

    @contextmanager
    def bind_session(self, session: MCPSession) -> Iterator[None]:
        """Route the discovery and the tool calls of the current context through `session`."""
        token = self._session.set(session)
        try:
            yield
        finally:
            self._session.reset(token)

    def _run_session(self) -> _BoundSession | None:
        session = self._session.get()
        return session.bound if session is not None and session.usable() else None

    def _client(self) -> AbstractAsyncContextManager[_BoundSession]:
        """The connection of a discovery or of a discovered tool's call.

        The session of the run when one is bound (see `bind_session`), else the
        explicit session (`connect()`) when it may be shared, else a connection
        opened for this one operation.
        """
        bound = self._run_session() or self._shared_session()
        return nullcontext(bound) if bound is not None else self._open_client()

    def _shared_session(self) -> _BoundSession | None:
        """The explicit session of the current task, when its operations may share it."""
        return self._bound.get()

    async def aget_tools(self) -> list[BaseTool]:
        async with self._client() as client:
            definitions = await client.list_tools()
        return [self._as_tool(tool) for tool in definitions]

    def _as_tool(self, mcp_tool: MCPToolDef) -> BaseTool:
        async def call(**kwargs: Any) -> str:
            async with self._client() as client:
                result = await client.call_tool(mcp_tool.name, kwargs or None)
            return _result_to_str(result)

        return _MCPTool(
            _mcp_name=f"{self.tool_prefix}_{mcp_tool.name}" if self.tool_prefix else mcp_tool.name,
            _mcp_description=mcp_tool.description or "",
            _mcp_parameters=mcp_tool.input_schema,
            function=call,
        )

    async def connect(self) -> None:
        """Open an explicit session for list_tools() and call_tool() in the current task."""
        stack = AsyncExitStack()
        client = await stack.enter_async_context(self._open_client())
        stack.callback(self._bound.reset, self._bound.set(client))
        stack.callback(self._exit_stack.reset, self._exit_stack.set(stack))

    async def cleanup(self) -> None:
        stack = self._exit_stack.get()
        if stack is not None:
            await stack.aclose()

    def _request_client(self) -> AbstractAsyncContextManager[_BoundSession]:
        session = self._run_session()
        if session is not None:
            return nullcontext(session)
        if self._bound.get() is None:
            raise RuntimeError(f"MCP server {self.name} not connected. Call connect() first.")
        bound = self._shared_session()
        return nullcontext(bound) if bound is not None else self._open_client()

    async def list_tools(self) -> list[MCPToolDef]:
        async with self._request_client() as client:
            return await client.list_tools()

    async def call_tool(self, tool_name: str, arguments: dict[str, Any] | None) -> CallToolResult:
        async with self._request_client() as client:
            return await client.call_tool(tool_name, arguments)

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.cleanup()


def _transport_errors() -> type[BaseException]:
    import httpx2

    return httpx2.HTTPError


class _HttpMCPServer(_SessionMCPServer):
    params: MCPServerSseParams

    def _shared_session(self) -> _BoundSession | None:
        # Headers given as a function change with the caller: an explicit session an
        # application keeps open may serve several users, so each operation opens its
        # own connection, with its own credentials and its own listing.
        if callable(self.params.get("headers")):
            return None
        return super()._shared_session()

    def _streams(self, http_errors: _HttpErrors) -> Transport:
        return self._create_streams(http_errors)

    def _is_server(self, url: Any) -> bool:
        """Whether `url` is on the origin of the MCP server, and not on the one of its authorization server."""
        import httpx2

        server = httpx2.URL(self.params["url"])
        return (url.scheme, url.host, url.port) == (server.scheme, server.host, server.port)

    def _http_client(
        self,
        timeout: Any,
        first_headers: _Headers | None = None,
        http_errors: _HttpErrors | None = None,
        **options: Any,
    ) -> Any:
        """The HTTP client of one connection.

        Headers given as a function are asked for again before every HTTP
        request to the server, so the session an agent keeps for a whole run
        still sends a fresh token with each tool call. `first_headers` are the
        ones already resolved for the first request.

        `http_errors` receives the status of the requests the server refused,
        which the SDK leaves out of the error it raises.
        """
        import httpx2

        if options.get("auth") is None:
            options["auth"] = self.params.get("auth")
        hooks: dict[str, list] = {}
        source = self.params.get("headers")
        if callable(source):
            resolved = [first_headers] if first_headers is not None else []

            async def refresh(request: Any) -> None:
                # The requests an `auth` sends to its authorization server keep their own headers.
                if self._is_server(request.url):
                    request.headers.update(resolved.pop() if resolved else await _resolve_headers(source) or {})

            hooks["request"] = [refresh]
        else:
            options["headers"] = dict(source) if source else None

        if http_errors is not None:

            async def record(response: Any) -> None:
                if not self._is_server(response.request.url):
                    return
                try:
                    request_id = json.loads(response.request.content).get("id")
                except Exception:
                    return
                if request_id is None:
                    return
                # A request an `auth` sends again keeps its id: its success clears the 401 it answered.
                http_errors.pop(request_id, None)
                if response.status_code >= 400:
                    http_errors[request_id] = _describe_status(response)
                    while len(http_errors) > MAX_HTTP_ERRORS:
                        del http_errors[next(iter(http_errors))]

            hooks["response"] = [record]
        return httpx2.AsyncClient(timeout=timeout, event_hooks=hooks, **options)


class MCPServerSse(_HttpMCPServer):
    """MCP server using HTTP + SSE transport."""

    _connect_mode = "legacy"

    def __init__(
        self,
        params: MCPServerSseParams,
        name: str | None = None,
        tool_prefix: str | None = None,
    ) -> None:
        super().__init__(tool_prefix)
        self.params = params
        self._name = name or f"sse:{params['url']}"

    @property
    def name(self) -> str:
        return self._name

    @asynccontextmanager
    async def _create_streams(self, http_errors: _HttpErrors | None = None):
        from mcp.client.sse import sse_client

        # Our own client when the headers are a function: it asks for them at every request.
        headers = await _resolve_headers(self.params.get("headers"))
        options = {}
        if callable(self.params.get("headers")):
            options["httpx_client_factory"] = lambda headers=None, timeout=None, auth=None: self._http_client(
                timeout, headers, auth=auth
            )
        async with sse_client(
            url=self.params["url"],
            headers=headers,
            auth=self.params.get("auth"),
            timeout=self.params.get("timeout", 5),
            sse_read_timeout=self.params.get("sse_read_timeout", DEFAULT_SSE_READ_TIMEOUT),
            **options,
        ) as streams:
            yield streams


class MCPServerStreamableHttp(_HttpMCPServer):
    """MCP server using the Streamable HTTP transport."""

    _streamable_http = True

    def __init__(
        self, params: MCPServerStreamableHttpParams, name: str | None = None, tool_prefix: str | None = None
    ) -> None:
        super().__init__(tool_prefix)
        self.params = params
        self._name = name or f"streamable_http:{params['url']}"

    @property
    def name(self) -> str:
        return self._name

    @asynccontextmanager
    async def _create_streams(self, http_errors: _HttpErrors | None = None):
        import httpx2
        from mcp.client.streamable_http import streamable_http_client

        timeout = httpx2.Timeout(
            self.params.get("timeout", 30),
            read=self.params.get("sse_read_timeout", DEFAULT_SSE_READ_TIMEOUT),
        )
        async with self._http_client(timeout, http_errors=http_errors) as client:
            async with streamable_http_client(
                self.params["url"], http_client=client, terminate_on_close=self.params.get("terminate_on_close", True)
            ) as streams:
                yield streams


class MCPServerStdio(_SessionMCPServer):
    """MCP server using stdio transport."""

    def __init__(
        self,
        params: MCPServerStdioParams,
        name: str | None = None,
        tool_prefix: str | None = None,
    ) -> None:
        super().__init__(tool_prefix)
        self.params = params
        self._name = name or f"stdio:{params['command']}"

    @property
    def name(self) -> str:
        return self._name

    def _create_streams(self):
        from mcp.client.stdio import StdioServerParameters, stdio_client

        server_params = StdioServerParameters(
            command=self.params["command"],
            args=self.params.get("args", []),
            env=self.params.get("env", None),
            cwd=self.params.get("cwd", None),
            encoding=self.params.get("encoding", "utf-8"),
            encoding_error_handler=self.params.get("encoding_error_handler", "strict"),
        )
        return stdio_client(server_params)

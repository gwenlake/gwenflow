"""Credentials of an HTTP MCP server: OAuth through `auth`, and what a refusal looks like."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest
from mcp.client.auth.extensions.client_credentials import ClientCredentialsOAuthProvider
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import Context
from mcp.server.mcpserver import MCPServer as SDKServer
from mcp.types import ListToolsResult
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from gwenflow import Agent, ChatOpenAI
from gwenflow.tools import MCPServerSse, MCPServerStreamableHttp
from gwenflow.tools.mcp import MCPConnectionError, _MCPTool
from gwenflow.types import ModelResponse, TextContent, ToolCall

ISSUER = "https://auth.test"
RESOURCE = "http://127.0.0.1:9000/mcp"


class _Storage:
    """Where an OAuth provider keeps its token: in memory, for one process."""

    def __init__(self):
        self.tokens = None
        self.client = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.client

    async def set_client_info(self, client):
        self.client = client


@pytest.fixture
def protected(monkeypatch):
    """An MCP server that asks for a bearer token, and the authorization server that issues it.

    Both are ASGI applications: requests are routed by host, on the transport
    the client would open a socket with.
    """
    state = SimpleNamespace(valid=set(), issued=[], authorization_requests=[], calls=[], refuse_client=False)

    async def metadata(request):
        state.authorization_requests.append(dict(request.headers))
        return JSONResponse(
            {
                "issuer": ISSUER,
                "token_endpoint": f"{ISSUER}/token",
                "authorization_endpoint": f"{ISSUER}/authorize",
                "grant_types_supported": ["client_credentials"],
                "response_types_supported": ["code"],
                "token_endpoint_auth_methods_supported": ["client_secret_basic"],
            }
        )

    async def token(request):
        state.authorization_requests.append(dict(request.headers))
        if state.refuse_client:
            return JSONResponse({"error": "invalid_client"}, status_code=401)
        value = f"token-{len(state.issued) + 1}"
        state.issued.append(value)
        state.valid.add(value)
        return JSONResponse({"access_token": value, "token_type": "Bearer", "expires_in": 3600})

    authorization = Starlette(
        routes=[
            Route("/.well-known/oauth-authorization-server", metadata),
            Route("/token", token, methods=["POST"]),
        ]
    )

    class Verifier:
        async def verify_token(self, token):
            return AccessToken(token=token, client_id="gwenflow", scopes=[]) if token in state.valid else None

    backend = SDKServer(
        "protected",
        auth=AuthSettings(issuer_url=ISSUER, resource_server_url=RESOURCE, validate_token_resource=False),
        token_verifier=Verifier(),
    )

    @backend.tool()
    def whoami(ctx: Context) -> str:
        headers = ctx.request_context.request.headers
        state.calls.append((headers["authorization"], headers.get("x-tenant")))
        return headers["authorization"]

    state.app = backend.streamable_http_app(stateless_http=True, json_response=True)
    transports = {
        "auth.test": httpx2.ASGITransport(app=authorization),
        "127.0.0.1": httpx2.ASGITransport(app=state.app),
    }

    async def dispatch(self, request):
        return await transports[request.url.host].handle_async_request(request)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", dispatch)
    monkeypatch.setattr(_MCPTool, "_max_attempts", lambda self: 1)  # no pause between the attempts of a refused call
    return state


def _two_calls(server, before_second_call=lambda: None):
    """An agent whose model calls `whoami`, then calls it again, then answers."""
    agent = Agent(llm=ChatOpenAI(api_key="test"), mcp_servers=[server])
    agent.history.tokenizer_fn = len
    turns = iter(
        [
            ModelResponse(parts=[ToolCall(id="c1", name="whoami", arguments="{}")], finish_reason="tool_calls"),
            ModelResponse(
                parts=[ToolCall(id="c2", name="whoami", arguments='{"again": true}')], finish_reason="tool_calls"
            ),
            ModelResponse(parts=[TextContent(content="done")], finish_reason="stop"),
        ]
    )
    asked = []

    async def reply(input):
        asked.append(1)
        if len(asked) == 2:
            before_second_call()
        return next(turns)

    agent.llm.ainvoke = reply
    return agent


def _run(protected, *agents):
    """Run the agents one after the other; the response and the tool results of the first one."""

    async def run():
        async with asyncio.timeout(20), protected.app.router.lifespan_context(protected.app):
            return [await agent.arun("who am I?") for agent in agents]

    responses = asyncio.run(run())
    return responses[0], [m.content for m in agents[0].history.messages if m.role == "tool"]


def test_server_asking_for_credentials_fails_with_its_name_and_the_status(protected):
    server = MCPServerStreamableHttp({"url": RESOURCE}, name="docs")

    async def run():
        async with asyncio.timeout(20), protected.app.router.lifespan_context(protected.app):
            with pytest.raises(MCPConnectionError, match="MCP server docs: connection failed: HTTP 401 Unauthorized"):
                await server.aget_tools()

    asyncio.run(run())


def test_credentials_refused_by_the_authorization_server_fail_with_the_server_name(protected):
    """A wrong client id or secret: the SDK only raised an `ExceptionGroup` around `OAuthTokenError`."""
    protected.refuse_client = True
    auth = ClientCredentialsOAuthProvider(
        server_url=RESOURCE, issuer=ISSUER, storage=_Storage(), client_id="gwenflow", client_secret="wrong"
    )
    server = MCPServerStreamableHttp({"url": RESOURCE, "auth": auth}, name="docs")

    async def run():
        async with asyncio.timeout(20), protected.app.router.lifespan_context(protected.app):
            with pytest.raises(MCPConnectionError, match="MCP server docs: connection failed: OAuthTokenError.*401"):
                await server.aget_tools()

    asyncio.run(run())


def test_wrong_url_fails_with_its_name_and_the_status(monkeypatch):
    async def dispatch(self, request):
        return httpx2.Response(404, text="Not Found")

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", dispatch)
    server = MCPServerStreamableHttp({"url": "http://127.0.0.1:9000/nope"}, name="docs")

    with pytest.raises(MCPConnectionError, match="MCP server docs: connection failed: HTTP 404 Not Found"):
        asyncio.run(server.aget_tools())


@pytest.mark.parametrize("headers_function", [True, False], ids=["headers-function", "static-headers"])
def test_auth_gets_a_token_and_renews_the_one_revoked_during_a_run(protected, headers_function):
    """The OAuth provider answers the 401: the second call succeeds with a new token."""
    tenants = iter(range(100))
    headers = (lambda: {"X-Tenant": f"t{next(tenants)}"}) if headers_function else {"X-Tenant": "t"}
    provider = ClientCredentialsOAuthProvider(
        server_url=RESOURCE, storage=_Storage(), client_id="gwenflow", client_secret="secret", issuer=ISSUER
    )
    server = MCPServerStreamableHttp({"url": RESOURCE, "auth": provider, "headers": headers})

    # The second agent runs later, with the token the provider kept in its storage.
    response, results = _run(
        protected, _two_calls(server, before_second_call=protected.valid.clear), _two_calls(server)
    )

    assert response.finish_reason == "stop"
    assert protected.issued == ["token-1", "token-2"]
    assert [json.loads(result)["result"] for result in results] == ["Bearer token-1", "Bearer token-2"]
    # The headers of the MCP server go to the MCP server only, and are asked for at every request.
    tenants_seen = [tenant for _, tenant in protected.calls]
    assert all(tenants_seen) and len(tenants_seen) == 4
    assert len(set(tenants_seen)) == (4 if headers_function else 1)
    assert protected.authorization_requests
    assert not any("x-tenant" in headers for headers in protected.authorization_requests)


def test_call_refused_during_a_run_tells_the_model_the_status(protected):
    """Without `auth` nothing renews the token: the model reads why the call failed."""
    protected.valid.add("static")
    server = MCPServerStreamableHttp({"url": RESOURCE, "headers": {"Authorization": "Bearer static"}})

    response, results = _run(protected, _two_calls(server, before_second_call=protected.valid.clear))

    assert response.finish_reason == "stop"
    assert json.loads(results[0])["result"] == "Bearer static"
    assert results[1].startswith("Error executing tool 'whoami': Server returned an error response")
    assert "HTTP 401 Unauthorized" in results[1]


def test_sse_server_gives_auth_to_its_transport(monkeypatch):
    seen = []
    session = AsyncMock()
    session.list_tools.return_value = ListToolsResult(tools=[])

    @asynccontextmanager
    async def streams(url, **options):
        seen.append(options.get("auth"))
        yield object(), object()

    @asynccontextmanager
    async def client(transport, **options):
        async with transport:
            yield SimpleNamespace(session=session)

    monkeypatch.setattr("mcp.client.sse.sse_client", streams)
    monkeypatch.setattr("mcp.Client", client)
    auth = httpx2.BasicAuth("user", "password")

    asyncio.run(MCPServerSse({"url": "https://x", "auth": auth}).aget_tools())
    asyncio.run(MCPServerSse({"url": "https://x"}).aget_tools())

    assert seen == [auth, None]


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("MCP_TEST_URL"), reason="MCP_TEST_URL is not set.")
def test_live_streamable_http_server_lists_its_tools_within_a_run_session():
    """Against a real server: `MCP_TEST_URL=https://... [MCP_TEST_TOKEN=...] pytest -k live`."""
    token = os.environ.get("MCP_TEST_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    server = MCPServerStreamableHttp({"url": os.environ["MCP_TEST_URL"], "headers": headers}, name="live")

    async def run():
        async with asyncio.timeout(60):
            session = await server.open_session()
            try:
                with server.bind_session(session):
                    return await server.aget_tools()
            finally:
                await session.close()

    assert asyncio.run(run())

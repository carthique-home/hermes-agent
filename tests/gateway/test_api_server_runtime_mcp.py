"""``POST /v1/runtime/mcp``: Hermes's tools for a runtime turn's external agent (MCP, streamable HTTP).

Pins: the API server's key admits, the session token selects; every JSON-RPC shape an MCP client sends
(initialize with version negotiation, notifications, ping, tools/list, tools/call) and every refusal
(no key, no token, unknown token, malformed message, unknown method, a call between turns); a long
call keeps its connection alive with comments and still delivers its one result.
"""

from __future__ import annotations

import json
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from agent import external_runtime_tools as tools
from gateway.config import PlatformConfig
from gateway.platforms import api_server_runtime_mcp as mcp
from gateway.platforms.api_server import APIServerAdapter

KEY = "k" * 40
TOKEN = "t" * 64
SPECS = [{"name": "memory", "description": "Remember", "inputSchema": {"type": "object", "properties": {}}}]


@pytest.fixture(autouse=True)
def _bindings():
    tools._reset_for_tests()
    yield
    tools._reset_for_tests()


def _bind(run=None):
    tools._bindings[TOKEN] = tools._Binding("default", "s1", list(SPECS), run)


def _app() -> web.Application:
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._api_key = KEY
    app = web.Application()
    app.router.add_post("/v1/runtime/mcp", adapter._handle_runtime_mcp)
    return app


async def _post(client, body, *, token=TOKEN, key=KEY, raw=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if token:
        headers["X-Hermes-Runtime-Token"] = token
    return await client.post("/v1/runtime/mcp", data=raw if raw is not None else json.dumps(body), headers=headers)


def _rpc(method, mid=1, **params):
    return {"jsonrpc": "2.0", "id": mid, "method": method, "params": params}


def _events(text: str) -> tuple[list[dict], int]:
    """(data payloads, keepalive comments) of an event stream."""
    data = [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]
    return data, sum(1 for line in text.splitlines() if line.startswith(": keepalive"))


@pytest.mark.asyncio
async def test_the_api_key_admits_and_the_token_selects():
    _bind()
    async with TestClient(TestServer(_app())) as client:
        assert (await _post(client, _rpc("ping"), key="")).status == 401
        assert (await _post(client, _rpc("ping"), key="wrong" * 8)).status == 401
        # Not 401: that is the API server's key being refused, which the peer route blames on itself.
        r = await _post(client, _rpc("ping"), token="")
        assert r.status == 400 and (await r.json())["error"] == "missing_token"
        r = await _post(client, _rpc("ping"), token="x" * 64)
        assert r.status == 404 and (await r.json())["error"] == "unknown_session"
        r = await _post(client, _rpc("ping", mid=7))
        assert r.status == 200 and await r.json() == {"jsonrpc": "2.0", "id": 7, "result": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize("asked,expect", [("2025-06-18", "2025-06-18"), ("2025-03-26", "2025-03-26"),
                                          ("1999-01-01", "2025-06-18"), (None, "2025-06-18")])
async def test_initialize_speaks_the_client_s_version_when_it_can(asked, expect):
    _bind()
    async with TestClient(TestServer(_app())) as client:
        body = await (await _post(client, _rpc("initialize", protocolVersion=asked, capabilities={}))).json()
    result = body["result"]
    assert result["protocolVersion"] == expect
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "hermes" and "only while" in result["instructions"]


@pytest.mark.asyncio
async def test_notifications_are_accepted_and_tools_are_listed():
    _bind()
    async with TestClient(TestServer(_app())) as client:
        r = await _post(client, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert r.status == 202 and await r.text() == ""
        body = await (await _post(client, _rpc("tools/list"))).json()
    assert body["result"]["tools"] == SPECS


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,status,code", [
    ("not json", 400, -32700), ("[1, 2]", 400, -32600), ('{"jsonrpc": "1.0", "id": 1, "method": "ping"}', 400, -32600),
    ('{"jsonrpc": "2.0", "id": 1}', 400, -32600),
])
async def test_malformed_messages_are_refused(raw, status, code):
    _bind()
    async with TestClient(TestServer(_app())) as client:
        r = await _post(client, None, raw=raw)
        assert r.status == status and (await r.json())["error"]["code"] == code


@pytest.mark.asyncio
async def test_an_unknown_method_is_a_json_rpc_error():
    _bind()
    async with TestClient(TestServer(_app())) as client:
        body = await (await _post(client, _rpc("resources/list"))).json()
    assert body["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_a_call_during_the_turn_runs_and_answers_in_one_event():
    seen = []
    _bind(lambda name, args, call_id: seen.append((name, args)) or '{"ok": true}')
    async with TestClient(TestServer(_app())) as client:
        r = await _post(client, _rpc("tools/call", mid=3, name="memory", arguments={"note": "x"}))
        assert r.status == 200 and r.headers["Content-Type"].startswith("text/event-stream")
        data, _ = _events(await r.text())
    assert seen == [("memory", {"note": "x"})]
    assert data == [{"jsonrpc": "2.0", "id": 3,
                     "result": {"content": [{"type": "text", "text": '{"ok": true}'}], "isError": False}}]


@pytest.mark.asyncio
async def test_a_call_between_turns_or_to_an_unknown_tool_is_the_call_s_error():
    _bind(None)
    async with TestClient(TestServer(_app())) as client:
        between, _ = _events(await (await _post(client, _rpc("tools/call", name="memory", arguments={}))).text())
        _bind(lambda *a: "never")
        unknown, _ = _events(await (await _post(client, _rpc("tools/call", name="terminal", arguments={}))).text())
        bad, _ = _events(await (await _post(client, _rpc("tools/call", name="memory", arguments="x"))).text())
    assert between[0]["result"]["isError"] is True and "no turn running" in between[0]["result"]["content"][0]["text"]
    assert unknown[0]["result"]["isError"] is True and "no tool 'terminal'" in unknown[0]["result"]["content"][0]["text"]
    assert bad[0]["error"]["code"] == -32602


@pytest.mark.asyncio
async def test_a_turn_held_by_another_process_is_answered_through_it(tmp_path, monkeypatch):
    """A managed worker's turn: the token is not held here, but registered; the call goes to the
    worker's loopback server with its key, and comes back as this route's answer."""
    import http.server
    import threading
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda **_: tmp_path)
    seen = []

    class Worker(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.headers["X-Hermes-Runtime-Key"], self.headers["X-Hermes-Runtime-Token"], body["method"]))
            out = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"from": "worker"}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    token = "a" * 64
    tools._register(token, server.server_address[1], "worker-key")
    try:
        async with TestClient(TestServer(_app())) as client:
            listed = await (await _post(client, _rpc("tools/list"), token=token)).json()
            called, _ = _events(await (await _post(client, _rpc("tools/call", name="memory", arguments={}),
                                                   token=token)).text())
            note = await _post(client, {"jsonrpc": "2.0", "method": "notifications/initialized"}, token=token)
    finally:
        server.shutdown()
    assert listed["result"] == {"from": "worker"} and called[0]["result"] == {"from": "worker"}
    assert note.status == 202
    assert seen == [("worker-key", token, "tools/list"), ("worker-key", token, "tools/call")]


@pytest.mark.asyncio
async def test_a_long_call_keeps_the_connection_alive_then_answers(monkeypatch):
    monkeypatch.setattr(mcp, "KEEPALIVE_S", 0.05)
    _bind(lambda name, args, call_id: time.sleep(0.3) or "slow but done")
    async with TestClient(TestServer(_app())) as client:
        data, keepalives = _events(await (await _post(client, _rpc("tools/call", name="memory", arguments={}))).text())
    assert keepalives >= 2
    assert data[0]["result"]["content"][0]["text"] == "slow but done"

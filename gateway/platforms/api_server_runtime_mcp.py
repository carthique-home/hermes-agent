"""``POST /v1/runtime/mcp``: this gateway's Hermes tools, as an MCP server for an external runtime's agent.

The other half of ``agent/external_runtime_tools.py``. A runtime profile's turn runs on another
agent; its provider hands that agent this route (with the session's token) as an MCP server, and
the agent calls Hermes's tools back through it while the turn runs — in this process, or in the
one running the turn (a managed worker), which this route forwards to over loopback.

Streamable HTTP, stateless: each request is one JSON-RPC message. ``initialize``, ``ping`` and
``tools/list`` answer as JSON; ``tools/call`` answers as an event stream with a keepalive comment
every :data:`KEEPALIVE_S`, because a tool can take minutes (a delegation, a clarify the person has not
answered yet) and the hops between the agent and this server (its sandbox's proxy, the mesh) close a
connection that stays silent. Notifications are accepted with 202. There is no server-initiated
traffic and no MCP session: the token in ``X-Hermes-Runtime-Token`` is the session.

Admission is the API server's own (its key; the Webapp's ``/api/peer/`` route forwards with it for a
pass holder); the token then names the one Hermes session whose tools are reachable.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Optional

from aiohttp import web

from agent import external_runtime_tools as runtime_tools

logger = logging.getLogger(__name__)

TOKEN_HEADER = runtime_tools.TOKEN_HEADER
KEEPALIVE_S = 15.0
PROTOCOL_VERSIONS = runtime_tools.PROTOCOL_VERSIONS


def _json(payload: dict, status: int = 200) -> web.Response:
    return web.json_response(payload, status=status, headers={"Cache-Control": "no-store"})


def _unknown() -> web.Response:
    return _json({"error": "unknown_session", "detail": "This token names no Hermes session served here."}, 404)


def _answerer(token: str) -> Optional[Callable[[dict], Optional[dict]]]:
    """How to answer for *token*: in this process when its turn is here, else by forwarding to the
    process that registered it; None when nobody holds it."""
    try:
        runtime_tools.tools(token)
        return lambda message: runtime_tools.respond(token, message)
    except runtime_tools.NoSuchSession:
        pass
    ep = runtime_tools.endpoint(token)
    if ep is None:
        return None
    return lambda message: runtime_tools.forward(ep, token, message)


async def handle(request: web.Request) -> web.StreamResponse:
    """Called after the API server admitted the request."""
    token = request.headers.get(TOKEN_HEADER, "").strip()
    if not token:
        # 400, not 401: a 401 from this server means its key was refused, which the Webapp's peer
        # route reports as its own fault (peer_gateway_auth), not the caller's.
        return _json({"error": "missing_token", "detail": f"{TOKEN_HEADER} is required."}, 400)
    try:
        message = await request.json()
    except (ValueError, UnicodeDecodeError):
        return _json({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}, 400)
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return _json({"jsonrpc": "2.0", "id": None,
                      "error": {"code": -32600, "message": "Invalid Request: one JSON-RPC message"}}, 400)
    answer = await asyncio.to_thread(_answerer, token)
    if answer is None:
        return _unknown()
    if message.get("id") is None:  # a notification (initialized, cancelled): nothing to answer
        return web.Response(status=202)
    loop = asyncio.get_running_loop()
    if message["method"] != "tools/call":
        try:
            reply = await loop.run_in_executor(None, answer, message)
        except runtime_tools.NoSuchSession:
            return _unknown()
        return web.Response(status=202) if reply is None else _json(reply)
    return await _streamed(request, loop.run_in_executor(None, answer, message), message)


async def _streamed(request: web.Request, work: "asyncio.Future[Any]", message: dict) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-store",
                                           "X-Accel-Buffering": "no"})
    await response.prepare(request)
    name = (message.get("params") or {}).get("name")
    while True:
        done, _ = await asyncio.wait({work}, timeout=KEEPALIVE_S)
        if done:
            break
        try:
            await response.write(b": keepalive\n\n")
        except (ConnectionResetError, RuntimeError):
            # The caller left; the tool runs to its end regardless (it may be past its point of no
            # return), and its result is dropped.
            logger.info("runtime MCP: caller left during %s; the call runs on", name)
            return response
    try:
        payload = work.result()
    except runtime_tools.NoSuchSession:
        payload = {"jsonrpc": "2.0", "id": message.get("id"), "result": {
            "content": [{"type": "text", "text": "This token names no Hermes session served here."}],
            "isError": True}}
    except Exception as exc:  # the process holding the turn failed to answer
        logger.warning("runtime MCP: %s could not be answered", name, exc_info=True)
        payload = {"jsonrpc": "2.0", "id": message.get("id"), "result": {
            "content": [{"type": "text", "text": f"Hermes could not run {name}: {type(exc).__name__}"}],
            "isError": True}}
    try:
        await response.write(f"event: message\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode())
        await response.write_eof()
    except (ConnectionResetError, RuntimeError):
        logger.info("runtime MCP: caller left before %s's result was delivered", name)
    return response

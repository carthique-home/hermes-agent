"""This session's Hermes tools, for an external runtime's agent to call back into, over MCP.

A runtime profile's turn runs on another agent (``agent/external_runtime_provider.py``), which has
its own tools but not Hermes's: memory, skills, todo, clarify, delegation, kanban, cron, messaging,
the profile's MCP servers and connectors. :func:`serving` publishes them for the length of one turn,
and the API server's ``POST /v1/runtime/mcp`` (``gateway/platforms/api_server_runtime_mcp.py``) is
the MCP server that agent is handed.

    token      HMAC of (profile, session) under a key kept in the Hermes root (0600, made once): the
               same for every turn of a session and across gateway restarts, so an agent session
               resumed on a later turn, whose MCP server still holds the token it was started with,
               keeps working. It names one Hermes session and nothing more.
    a call     runs ``invoke_tool`` on the turn's live agent with the turn thread's context (approval
               callbacks, session, profile scope) replayed: the same approval gate, hooks and
               middleware as a tool the loop itself calls, answered on the person's surfaces.
    no turn    the token still lists the session's tools (an agent lists them when its session
               starts), but a call is refused: Hermes runs a tool only inside one of its turns.

A TURN IN ANOTHER PROCESS. Some turns run outside the process that serves the API (a managed
worker: a kanban card's turn, for one). Such a process serves its own turns' tools on a loopback
port, to callers holding its per-process key, and registers each published token in
``<hermes root>/runtime_tools/`` (0700; one 0600 file per token naming port and key). The API
server answers a token it does not hold itself by forwarding to that port (:func:`forward`), so the
agent's one MCP server reaches its turn wherever the turn runs.

The external agent reports its own tool calls, so the provider shows them; this module shows nothing.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterator, Optional

logger = logging.getLogger(__name__)

#: The API server route.
PATH = "/v1/runtime/mcp"
TOKEN_HEADER = "X-Hermes-Runtime-Token"
#: The header a process serving its own turns on loopback requires.
LOCAL_KEY_HEADER = "X-Hermes-Runtime-Key"
#: MCP protocol revisions served: the client's own when it is one of them.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "hermes", "title": "Hermes", "version": "1"}
#: Names only what every published set keeps: a provider withholds tools from it (publish's exclude —
#: a runtime with its own subagents is not given delegate_task), and naming one it lacks sent an agent
#: looking for it. tools/list is what this session actually has.
INSTRUCTIONS = (
    "Hermes's own tools for the conversation you are in — memory, skills, the person's task board, "
    "scheduling, messaging, asking the person a question; tools/list says exactly which you have. Use "
    "them where your own tools do not reach. They run only while you are answering a turn.")
_KEY_FILE = "runtime_tools.key"
_REGISTRY_DIR = "runtime_tools"
_lock = threading.Lock()
_key_cache: Optional[bytes] = None


@dataclass
class _Binding:
    profile: str
    session_id: str
    #: MCP tool definitions (name, description, inputSchema), as of the session's latest turn.
    specs: list[dict[str, Any]]
    #: Runs one call on the live turn; None between turns.
    run: Optional[Callable[[str, dict, str], str]]


_bindings: dict[str, _Binding] = {}
#: Whether this process serves the API route itself. One that does not serves its turns' tools on
#: a loopback port of its own (:func:`_local_server`) and registers them for the one that does.
_served = False
_local: Optional[tuple[int, str]] = None


class NoSuchSession(LookupError):
    """The token names no session this gateway has served."""


def mark_served(on: bool = True) -> None:
    """Called by the API server when it starts (and stops) serving ``/v1/runtime/mcp``."""
    global _served
    _served = on


def served() -> bool:
    return _served


def _root():
    from hermes_constants import get_default_hermes_root
    return get_default_hermes_root()


def _key() -> bytes:
    global _key_cache
    if _key_cache is not None:
        return _key_cache
    path = _root() / _KEY_FILE
    with _lock:
        if _key_cache is None:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                with os.fdopen(fd, "w") as f:
                    f.write(secrets.token_hex(32))
            _key_cache = bytes.fromhex(path.read_text().strip())
    return _key_cache


def token_for(profile: str, session_id: str) -> str:
    return hmac.new(_key(), f"runtime-tools\0{profile}\0{session_id}".encode(), hashlib.sha256).hexdigest()


def _specs(agent: Any, exclude: Collection[str]) -> list[dict[str, Any]]:
    out = []
    for tool in getattr(agent, "tools", None) or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        name = fn.get("name") if isinstance(fn, dict) else None
        if not name or name in exclude:
            continue
        schema = fn.get("parameters") or {"type": "object", "properties": {}}
        out.append({"name": name, "description": fn.get("description") or f"Hermes {name}",
                    "inputSchema": schema})
    return out


# ── the registry of turns served by other processes ─────────────────────────

def _registry_file(token: str):
    return _root() / _REGISTRY_DIR / f"{token}.json"


def _register(token: str, port: int, key: str) -> None:
    d = _root() / _REGISTRY_DIR
    d.mkdir(mode=0o700, exist_ok=True)
    tmp = d / f".{token}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"port": port, "key": key, "pid": os.getpid()}, f)
    os.replace(tmp, _registry_file(token))


def _unregister(token: str) -> None:
    try:
        entry = json.loads(_registry_file(token).read_text())
        if entry.get("pid") == os.getpid():
            _registry_file(token).unlink()
    except (OSError, ValueError):
        pass


def endpoint(token: str) -> Optional[tuple[int, str]]:
    """(port, key) of the process serving *token*'s turn, when another process registered it."""
    if not token or not all(c in "0123456789abcdef" for c in token) or len(token) != 64:
        return None
    try:
        entry = json.loads(_registry_file(token).read_text())
        return int(entry["port"]), str(entry["key"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def forward(ep: tuple[int, str], token: str, message: dict) -> Optional[dict]:
    """*message* answered by the process at *ep* (blocking for a call's duration: off the loop)."""
    import urllib.error
    import urllib.request

    port, key = ep
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/", data=json.dumps(message).encode(), method="POST",
        headers={"Content-Type": "application/json", TOKEN_HEADER: token, LOCAL_KEY_HEADER: key})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback: never a proxy
    try:
        with opener.open(request, timeout=None) as resp:
            body = resp.read()
            return json.loads(body) if body.strip() else None
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise NoSuchSession(token) from exc
        raise
    except OSError as exc:
        # The process is gone (a finished or crashed worker): its turn is over.
        logger.info("runtime tools: the process serving a turn is gone (%s)", exc)
        try:
            _registry_file(token).unlink()
        except OSError:
            pass
        return _gone(message)


def _gone(message: dict) -> Optional[dict]:
    if message.get("method") == "tools/call":
        return _rpc(message.get("id"), result={"content": [{"type": "text", "text": _NO_TURN}], "isError": True})
    raise NoSuchSession("gone")


def _local_server() -> tuple[int, str]:
    """This process's loopback MCP server for its own turns: started once, on demand."""
    global _local
    with _lock:
        if _local is not None:
            return _local
        import http.server

        key = secrets.token_hex(32)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 -- http.server's name
                if not hmac.compare_digest(self.headers.get(LOCAL_KEY_HEADER, ""), key):
                    return self._send(403, {"error": "forbidden"})
                try:
                    message = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                except ValueError:
                    return self._send(400, {"error": "invalid_json"})
                try:
                    answer = respond(self.headers.get(TOKEN_HEADER, ""), message)
                except NoSuchSession:
                    return self._send(404, {"error": "unknown_session"})
                if answer is None:
                    return self._send(202, None)
                self._send(200, answer)

            def _send(self, status, payload):
                body = b"" if payload is None else json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, name="runtime-tools-local", daemon=True).start()
        _local = (server.server_address[1], key)
        return _local


# ── the protocol, wherever the turn is ──────────────────────────────────────

_NO_TURN = ("This Hermes session has no turn running, and Hermes runs its tools only inside one. "
            "Call it during a turn.")


def _rpc(mid: Any, *, result: Any = None, error: Optional[dict] = None) -> dict:
    return {"jsonrpc": "2.0", "id": mid, **({"error": error} if error is not None else {"result": result})}


def respond(token: str, message: dict) -> Optional[dict]:
    """The JSON-RPC answer to one MCP *message* for a turn held in THIS process; None for a
    notification. A tools/call blocks for the tool's duration. NoSuchSession for a token this
    process does not hold."""
    method, mid = message.get("method"), message.get("id")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    specs = tools(token)                       # NoSuchSession before anything else
    if mid is None:
        return None
    if method == "initialize":
        asked = params.get("protocolVersion")
        return _rpc(mid, result={"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[1],
                                 "capabilities": {"tools": {"listChanged": False}},
                                 "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS})
    if method == "ping":
        return _rpc(mid, result={})
    if method == "tools/list":
        return _rpc(mid, result={"tools": specs})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return _rpc(mid, error={"code": -32602, "message": "tools/call needs a name and object arguments"})
        text, is_error = call(token, name, args)
        return _rpc(mid, result={"content": [{"type": "text", "text": text}], "isError": bool(is_error)})
    return _rpc(mid, error={"code": -32601, "message": f"Method not found: {method}"})


# ── the turn ────────────────────────────────────────────────────────────────

@contextmanager
def serving(agent: Any, *, profile: str, session_id: str, task_id: str) -> Iterator[Callable[..., Optional[str]]]:
    """For the turn this runs in: yields ``publish(exclude) -> token``, which makes the session's tools
    callable (minus ``exclude``) until the turn ends. Enter it ON the turn's thread: the context a call
    runs with is captured here."""
    from agent.agent_runtime_helpers import invoke_tool
    from tools.context import propagate_context_to_thread

    def call_on_turn(name: str, args: dict, call_id: str) -> str:
        return invoke_tool(agent, name, args, task_id, tool_call_id=call_id)

    # The agent may call several tools at once, each on a thread of its own.
    run = propagate_context_to_thread(call_on_turn, concurrent=True)
    published: list[str] = []
    registered: list[str] = []

    def publish(exclude: Collection[str] = ()) -> Optional[str]:
        token = token_for(profile, session_id)
        if not _served:
            try:
                port, key = _local_server()
                _register(token, port, key)
                registered.append(token)
            except OSError:
                logger.warning("runtime tools: this process cannot serve its turn's tools", exc_info=True)
                return None
        with _lock:
            _bindings[token] = _Binding(profile, session_id, _specs(agent, frozenset(exclude)), run)
        published.append(token)
        return token

    try:
        yield publish
    finally:
        with _lock:
            for token in published:
                if (bound := _bindings.get(token)) is not None and bound.run is run:
                    bound.run = None
        for token in registered:
            _unregister(token)


def tools(token: str) -> list[dict[str, Any]]:
    with _lock:
        bound = _bindings.get(token)
    if bound is None:
        raise NoSuchSession(token)
    return list(bound.specs)


def call(token: str, name: str, args: dict) -> tuple[str, bool]:
    """``(result text, is_error)`` of one call. Blocks for the tool's duration: run it off the loop."""
    with _lock:
        bound = _bindings.get(token)
    if bound is None:
        raise NoSuchSession(token)
    if not any(spec["name"] == name for spec in bound.specs):
        return f"Hermes has no tool {name!r} for this session.", True
    run = bound.run
    if run is None:
        return _NO_TURN, True
    try:
        return run(name, args if isinstance(args, dict) else {}, f"rt_{uuid.uuid4().hex[:16]}"), False
    except Exception as exc:  # a tool's own fault: the agent gets it as the call's error
        logger.warning("runtime tool %s failed (session=%s)", name, bound.session_id, exc_info=True)
        return f"{type(exc).__name__}: {exc}", True


def _reset_for_tests(*, served: bool = True) -> None:
    global _key_cache, _served
    with _lock:
        _bindings.clear()
        _key_cache = None
        _served = served

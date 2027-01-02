"""Run a profile's turn on an external external runtime (``agent/external_runtime_provider.py``).

``bind_profile_runtime`` runs at the start of every turn: when the active profile's config carries an
``external_runtime`` section the agent is bound to it (``api_mode`` = ``external_runtime``, and Hermes-side
compression and background review off — the external agent owns its own context). The conversation
loop then hands the turn to :func:`run_external_runtime_turn` before any model call, the same place the
codex app-server runtime takes its turns.

Around the provider's turn, core keeps what it keeps for every turn: the user's row is already in
the transcript, the provider's rows are appended and flushed to the session DB, streaming reaches
every surface through the agent's own callbacks, and permissions go through Hermes's approval gate.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable, Collection, Mapping, Optional, Sequence

from agent.external_runtime_provider import (
    ExternalRuntimeProvider, RuntimeHost, RuntimeTools, RuntimeTurnRequest, RuntimeTurnResult,
)
from agent.external_runtime_registry import EXTERNAL_RUNTIME_API_MODE, configured_provider_name, runtime_section
from agent.external_runtime_tools import PATH as TOOLS_PATH

logger = logging.getLogger(__name__)

#: ``sessions.model_config`` key of a runtime's per-session state: ``{"provider": name, "state": {...}}``.
RUNTIME_STATE_MODEL_CONFIG_KEY = "external_runtime_state"


def _call_guarded(fn: Any, fail_msg: str, *args: Any, **kwargs: Any) -> None:
    """A display hook that raises must never tear down the turn."""
    if fn is None:
        return
    try:
        fn(*args, **kwargs)
    except Exception:
        logger.debug(fail_msg, exc_info=True)


# ── binding ──────────────────────────────────────────────────────────────────


def bind_profile_runtime(agent: Any, config: Mapping[str, Any] | None = None) -> Optional[Mapping[str, Any]]:
    """Bind ``agent`` to its profile's ``external_runtime`` section, or unbind it; returns the section.

    Read per turn, so a profile that gains or loses the section takes effect on its next turn
    without a gateway restart. ``config`` is for tests; otherwise the active profile's config."""
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly() or {}
        except Exception:
            logger.debug("external_runtime: config unreadable; leaving the agent as it is", exc_info=True)
            return getattr(agent, "_external_runtime", None)
    # A detached fork of a runtime session (background review, /btw) answers on the profile's own
    # model: it must never take a turn on the external agent, whose session belongs to the parent.
    section = None if getattr(agent, "_persist_disabled", False) is True else runtime_section(config)
    previous = getattr(agent, "_external_runtime", None)
    if section is None:
        if previous is not None:
            # The profile dropped its runtime: restore what binding switched off.
            saved = getattr(agent, "_external_runtime_saved", {}) or {}
            for attr, value in saved.items():
                setattr(agent, attr, value)
            agent._external_runtime = None
            agent._external_runtime_saved = {}
        return None
    if previous is None:
        agent._external_runtime_saved = {
            attr: getattr(agent, attr, None) for attr in ("api_mode", "compression_enabled", "skip_background_review")}
    agent._external_runtime = dict(section)
    agent.api_mode = EXTERNAL_RUNTIME_API_MODE
    agent.compression_enabled = False
    # Review follows only a provider that asks for it, and never where the agent was built without it (cron,
    # a managed worker).
    agent.skip_background_review = bool(agent._external_runtime_saved.get("skip_background_review")) \
        or not _reviews_turns(section)
    return section


def _reviews_turns(section: Mapping[str, Any]) -> bool:
    """Whether the section's provider asks for Hermes's background review after its turns."""
    from agent import external_runtime_registry as registry

    provider = registry.get_provider(configured_provider_name(section) or "")
    return bool(getattr(provider, "background_review", False))


def is_runtime_bound(agent: Any) -> bool:
    return getattr(agent, "_external_runtime", None) is not None


def model_api_mode(agent: Any) -> str:
    """The api_mode of the agent's own model: what binding replaced, while bound. Anything that still
    calls a model for a runtime session (the review fork, /btw, titles) runs on this."""
    mode = str(getattr(agent, "api_mode", "") or "")
    if mode != EXTERNAL_RUNTIME_API_MODE:
        return mode
    return str((getattr(agent, "_external_runtime_saved", None) or {}).get("api_mode") or "")


# ── the live session, as a provider sees it ──────────────────────────────────


class _ExternalRuntimeHost(RuntimeHost):
    """``RuntimeHost`` over a live AIAgent: the same callbacks the codex runtime drives.

    Built on the turn's thread. A provider calls back from threads of its own (an event loop, a
    reader), where the turn's ContextVars and approval callbacks are absent, so everything that puts a
    question to the person (approvals, clarify) runs with the turn thread's context replayed: without
    it the gateway's approval queue cannot tell which session is asking."""

    def __init__(self, agent: Any, provider_name: str,
                 publish_tools: Optional[Callable[[Collection[str]], Optional[str]]] = None) -> None:
        from tools.context import propagate_context_to_thread

        self._agent = agent
        self._provider = provider_name
        self._lock = threading.Lock()
        self._state: Optional[dict[str, Any]] = None
        self._state_changed = False
        self._publish_tools = publish_tools
        # Concurrent: a permission and a question can be put to the person at the same time.
        self._in_turn = propagate_context_to_thread(lambda fn, *args, **kwargs: fn(*args, **kwargs), concurrent=True)
        self._plan_ids = 0
        self._reasoning_open = False
        self._steered = False
        #: Text streamed since the last tool boundary, which the next tool call seals.
        self._segment_open = False

    def emit_text(self, delta: str) -> None:
        if isinstance(delta, str) and delta:
            _call_guarded(getattr(self._agent, "_touch_activity", None), "_touch_activity raised",
                          f"external runtime {self._provider}: text")
            _call_guarded(getattr(self._agent, "_fire_stream_delta", None), "_fire_stream_delta raised", delta)
            self._segment_open = True

    def _seal_segment(self) -> None:
        """The native loop's tool boundary (``agent/turn_tool_round``): what streamed before a tool call is
        commentary, sealed as its own segment, and the reply that follows starts a new one. Unsealed, a
        surface that streams drafts (Slack through Iris) grew one draft from commentary and reply alike,
        which the final reply then failed to match, so the answer was posted twice (found live)."""
        if not self._segment_open:
            return
        self._segment_open = False
        callback = getattr(self._agent, "stream_delta_callback", None)
        if callback is not None:
            # Display only: the TTS stream callback must never get None (its end of stream).
            _call_guarded(callback, "stream_delta_callback raised", None)
        try:
            self._agent._stream_needs_break = True   # one paragraph break before the reply's first text
        except AttributeError:
            pass

    def emit_tool(self, tool_id: str, title: str, status: str, *, detail: str = "",
                  args: Optional[Mapping[str, Any]] = None) -> None:
        name = str(title or "tool")[:200]
        shown = dict(args) if isinstance(args, Mapping) else {}
        _call_guarded(getattr(self._agent, "_touch_activity", None), "_touch_activity raised",
                      f"external runtime {self._provider}: tool {status}")
        if status == "started":
            self._seal_segment()
            # The native loop's order: the call is being generated, then it starts.
            _call_guarded(getattr(self._agent, "tool_gen_callback", None), "tool_gen_callback raised", name)
            _call_guarded(getattr(self._agent, "tool_progress_callback", None), "tool_progress_callback raised",
                          "tool.started", name, detail or None, shown, tool_call_id=tool_id)
            _call_guarded(getattr(self._agent, "tool_start_callback", None), "tool_start_callback raised",
                          tool_id, name, shown)
        elif status in ("completed", "failed"):
            _call_guarded(getattr(self._agent, "tool_progress_callback", None), "tool_progress_callback raised",
                          "tool.completed", name, None, None, duration=None, is_error=status == "failed",
                          result=detail, tool_call_id=tool_id)
            _call_guarded(getattr(self._agent, "tool_complete_callback", None), "tool_complete_callback raised",
                          tool_id, name, shown, detail)

    def emit_interim(self, text: str) -> None:
        if isinstance(text, str) and text.strip() and getattr(self._agent, "show_commentary", True):
            _call_guarded(getattr(self._agent, "_emit_interim_assistant_message", None),
                          "_emit_interim_assistant_message raised", {"role": "assistant", "content": text})

    def emit_reasoning(self, delta: str) -> None:
        if isinstance(delta, str) and delta:
            _call_guarded(getattr(self._agent, "_touch_activity", None), "_touch_activity raised",
                          f"external runtime {self._provider}: reasoning")
            if not self._reasoning_open:
                # As the native loop does when a reasoning block begins: surfaces mark the turn thinking.
                self._reasoning_open = True
                _call_guarded(getattr(self._agent, "reasoning_started_callback", None),
                              "reasoning_started_callback raised")
            _call_guarded(getattr(self._agent, "_fire_reasoning_delta", None), "_fire_reasoning_delta raised", delta)

    def emit_reasoning_done(self, text: str) -> None:
        self._reasoning_open = False
        if isinstance(text, str) and text.strip():
            _call_guarded(getattr(self._agent, "tool_progress_callback", None), "tool_progress_callback raised",
                          "reasoning.available", "_thinking", text.strip()[:4000], None)

    def emit_status(self, text: str) -> None:
        if isinstance(text, str):
            _call_guarded(getattr(self._agent, "_touch_activity", None), "_touch_activity raised",
                          f"external runtime {self._provider}: status")
            _call_guarded(getattr(self._agent, "thinking_callback", None), "thinking_callback raised", text[:300])

    def emit_plan(self, entries: Sequence[Mapping[str, Any]]) -> None:
        """The plan as a todo snapshot, the shape every surface already renders for Hermes's own todo
        tool (``todo.updated``). Revisions are milliseconds, so a later plan always supersedes an
        earlier one, across turns too."""
        from tools.todo_tool import TODO_SCHEMA, normalize_status

        todos = [{"id": str(i + 1), "content": str(e.get("content") or "").strip()[:2000],
                  "status": normalize_status(e.get("status")) or "pending"}
                 for i, e in enumerate(entries or ()) if isinstance(e, Mapping) and str(e.get("content") or "").strip()]
        snapshot = json.dumps({"todos": todos, "revision": int(time.time() * 1000)}, ensure_ascii=False)
        name = TODO_SCHEMA["name"]
        with self._lock:
            self._plan_ids += 1
            tool_id = f"plan-{self._plan_ids}"
        _call_guarded(getattr(self._agent, "tool_start_callback", None), "tool_start_callback raised",
                      tool_id, name, {"todos": todos})
        _call_guarded(getattr(self._agent, "tool_progress_callback", None), "tool_progress_callback raised",
                      "tool.completed", name, None, None, duration=None, is_error=False, result=snapshot)
        _call_guarded(getattr(self._agent, "tool_complete_callback", None), "tool_complete_callback raised",
                      tool_id, name, {"todos": todos}, snapshot)

    def ask(self, questions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        callback = getattr(self._agent, "clarify_callback", None)
        if callback is None:
            return {"responses": [], "outcome": "undelivered"}
        try:
            from tools.clarify_tool import clarify_tool

            raw = self._in_turn(clarify_tool, [dict(q) for q in questions], callback=callback)
            result = json.loads(raw)
        except Exception:
            logger.warning("external runtime %s: clarify failed", self._provider, exc_info=True)
            return {"responses": [], "outcome": "error"}
        if not isinstance(result, dict) or "error" in result:
            logger.warning("external runtime %s: clarify refused the questions: %s", self._provider, result)
            return {"responses": [], "outcome": "error"}
        return result

    def hermes_tools(self, *, exclude: Collection[str] = ()) -> Optional[RuntimeTools]:
        if self._publish_tools is None:
            return None
        try:
            token = self._publish_tools(exclude)
            return RuntimeTools(token=token, path=TOOLS_PATH) if token else None
        except Exception:
            logger.warning("external runtime %s: Hermes tools could not be published", self._provider, exc_info=True)
            return None

    def take_steer(self) -> str:
        drain = getattr(self._agent, "_drain_pending_steer", None)
        if drain is None:
            return ""
        try:
            text = drain()
        except Exception:
            logger.debug("external runtime %s: steer drain raised", self._provider, exc_info=True)
            return ""
        if text:
            self._steered = True
        return text or ""

    def request_approval(self, tool: str, reason: str, rule_key: str) -> bool:
        try:
            from approval.gate import request_tool_approval

            return bool(self._in_turn(request_tool_approval, tool, reason, rule_key=rule_key).get("approved"))
        except Exception:
            logger.warning("external runtime %s: approval gate failed; refusing", self._provider, exc_info=True)
            return False

    def interrupted(self) -> bool:
        return bool(getattr(self._agent, "_interrupt_requested", False))

    def session_state(self) -> dict[str, Any]:
        with self._lock:
            if self._state is None:
                self._state = _read_runtime_state(self._agent, self._provider)
            return dict(self._state)

    def set_session_state(self, state: Optional[Mapping[str, Any]]) -> None:
        with self._lock:
            self._state = dict(state) if state else {}
            self._state_changed = True

    def pending_state(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            return self._state_changed, dict(self._state or {})


def _session_store(agent: Any) -> Any:
    from agent.agent_init_session import agent_interface

    return agent_interface(agent)


def _read_runtime_state(agent: Any, provider: str) -> dict[str, Any]:
    db, session_id = getattr(agent, "_session_db", None), getattr(agent, "session_id", None)
    if db is None or not session_id:
        return {}
    try:
        store = _session_store(agent)
        getter = store.sessions.get_model_config_value if store is not None else db.get_session_model_config_value
        value = getter(session_id, RUNTIME_STATE_MODEL_CONFIG_KEY)
    except Exception:
        logger.debug("external runtime state unreadable (session=%s)", session_id, exc_info=True)
        return {}
    if isinstance(value, Mapping) and value.get("provider") == provider and isinstance(value.get("state"), Mapping):
        return dict(value["state"])
    return {}


def _write_runtime_state(agent: Any, provider: str, state: dict[str, Any]) -> None:
    db, session_id = getattr(agent, "_session_db", None), getattr(agent, "session_id", None)
    if db is None or not session_id:
        return
    try:
        store = _session_store(agent)
        patcher = store.sessions.patch_model_config if store is not None else db.patch_session_model_config
        patcher(session_id, {RUNTIME_STATE_MODEL_CONFIG_KEY: {"provider": provider, "state": state} if state else None})
    except Exception:
        logger.warning("external runtime state could not be stored (session=%s)", session_id, exc_info=True)


# ── the turn ─────────────────────────────────────────────────────────────────


def _text_of(user_message: Any) -> str:
    """The text of the user's turn (list content keeps its text parts)."""
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        return "\n".join(str(p.get("text") or "") for p in user_message
                         if isinstance(p, Mapping) and p.get("type") in ("text", "input_text")).strip()
    return str(user_message or "")


def _prior_history(messages: list[dict[str, Any]], current_idx: Any) -> list[dict[str, str]]:
    end = current_idx if isinstance(current_idx, int) and 0 <= current_idx <= len(messages) else len(messages)
    rows = []
    for m in messages[:end]:
        role, content = m.get("role"), m.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            rows.append({"role": role, "content": content})
    return rows


def _session_title(agent: Any) -> str:
    title = str(getattr(agent, "_session_title_hint", "") or "").strip()
    if title:
        return title
    db, session_id = getattr(agent, "_session_db", None), getattr(agent, "session_id", None)
    if not (db and session_id):
        return ""
    try:
        store = _session_store(agent)
        return str((store.sessions.get_title(session_id) if store is not None
                    else db.get_session_title(session_id)) or "").strip()
    except Exception:
        return ""


def _room_of(agent: Any) -> str:
    """The Group Chat a turn is in (:attr:`RuntimeTurnRequest.room_id`): a room member's session is titled
    ``Group: <room_id>`` (``tui_gateway.hosted_room_driver.room_session_title``). A legacy Desktop group
    session put the room's display name there instead, which is no room id: "" for it, as for any other."""
    title = _session_title(agent)
    if not title.startswith("Group: "):
        return ""
    try:
        from gateway.hosted_rooms import _room_id
        from persistence.gateway.hosted_rooms import HostedRoomError

        return _room_id(title.removeprefix("Group: ").strip())
    except HostedRoomError:
        return ""
    except Exception:
        logger.debug("external runtime: room id unavailable", exc_info=True)
        return ""


def _bot_protocol(agent: Any) -> str:
    """Bot Mode's protocol, in exactly the sessions the system prompt would carry it (the canonical Bot Chat)."""
    try:
        from agent.system_prompt import _agent_home
        from bots.roster_probe import BOT_CHAT_TITLE, get_bot_mode_protocol_section

        if _session_title(agent) != BOT_CHAT_TITLE:
            return ""
        return get_bot_mode_protocol_section(_agent_home(agent)) or ""
    except Exception:
        logger.debug("external runtime: bot protocol unavailable", exc_info=True)
        return ""


def _profile_name(agent: Any) -> str:
    try:
        from agent.system_prompt import _agent_home
        from hermes_constants import profile_layout_name

        home = _agent_home(agent)
        return (profile_layout_name(home) if home is not None else None) or "default"
    except Exception:
        return "default"


def _resolve_provider(section: Mapping[str, Any]) -> tuple[Optional[ExternalRuntimeProvider], str]:
    """(provider, "") or (None, why the turn cannot run)."""
    from agent import external_runtime_registry as registry

    name = configured_provider_name(section)
    if not name:
        return None, "This profile's external_runtime section names no provider."
    provider = registry.get_provider(name)
    if provider is None:
        return None, (f"External runtime '{name}' is not available: no plugin registered it in this profile. "
                      "This profile's turns run only on that runtime, so nothing was run.")
    try:
        available = bool(provider.is_available())
    except Exception as exc:
        available, why = False, str(exc)
    else:
        why = ""
    if not available:
        return None, f"External runtime '{name}' reports unavailable{f': {why}' if why else ''}; nothing was run."
    try:
        refusal = provider.validate_settings(section)
    except Exception as exc:
        refusal = f"its settings could not be checked: {exc}"
    if refusal:
        return None, f"External runtime '{name}' cannot run this profile: {refusal}"
    return provider, ""


def _redact_row(message: dict[str, Any]) -> None:
    if message.get("role") != "assistant":
        return
    try:
        from agent.reasoning_summaries import redact_reasoning_fields
        from agent.redact_phone_policy import redact_assistant_reply

        if isinstance(message.get("content"), str) and message["content"]:
            message["content"] = redact_assistant_reply(message["content"])
        redact_reasoning_fields(message)
    except Exception:
        logger.debug("external runtime: redaction skipped", exc_info=True)


def _persist(agent: Any, rows: list[dict[str, Any]], messages: list[dict[str, Any]]) -> bool:
    """Append the runtime's rows and flush them; True when they are durable in the session DB."""
    from agent.message_metadata import append_message

    for row in rows:
        _redact_row(row)
        append_message(messages, row)
    if getattr(agent, "_session_db", None) is None:
        return False
    try:
        return agent._flush_messages_to_session_db(messages) is True
    except Exception:
        logger.warning("external runtime: transcript flush failed (session=%s)", getattr(agent, "session_id", None),
                       exc_info=True)
        return False


def _consume_interrupt(agent: Any, active: bool) -> tuple[bool, Any, Optional[str]]:
    """``(interrupted, its message, the steer to hand back)``, the interrupt cleared. As at the native loop's
    turn end, a /steer the provider never took becomes the next user turn (dropped after the person's Stop)."""
    interrupted = bool(active and getattr(agent, "_interrupt_requested", False))
    message = getattr(agent, "_interrupt_message", None) if interrupted else None
    if callable(getattr(agent, "_settle_turn_end_steer", None)) or callable(getattr(agent, "_drain_pending_steer", None)):
        try:
            from agent.turn_interrupt_exit import settle_turn_end

            return interrupted, message, settle_turn_end(agent).leftover
        except Exception:
            logger.debug("external runtime: turn-end steer settlement raised", exc_info=True)
    if interrupted:
        _call_guarded(getattr(agent, "clear_interrupt", None), "clear_interrupt raised")
    return interrupted, message, None


def _result(agent: Any, messages: list[dict[str, Any]], *, final_response: str, completed: bool, error: Any,
            interrupt: tuple[bool, Any, Optional[str]], api_calls: int, **extra: Any) -> dict[str, Any]:
    user_interrupted, interrupt_message, leftover_steer = interrupt
    # An error the person did not cause by stopping the turn is a FAILED turn, as on the native loop:
    # the gateway then never suppresses the final send as "already streamed" and closes the turn.
    failed = bool(error) and not user_interrupted
    return {
        "final_response": final_response, "messages": messages, "api_calls": api_calls,
        "completed": completed, "partial": not completed, "interrupted": user_interrupted,
        **({"failed": True} if failed else {}),
        **({"interrupt_message": interrupt_message} if interrupt_message else {}),
        **({"pending_steer": leftover_steer} if leftover_steer else {}),
        "error": error, **extra,
    }


def _hermes_context(agent: Any) -> str:
    """What Hermes's own system prompt carries about the profile and its person
    (:attr:`RuntimeTurnRequest.context`): the persona, the skills index, memory and the user profile.
    Each piece is the native prompt's own builder; one that fails is left out. A SOUL.md nobody wrote
    (the seeded default, which says it is Hermes) is no persona of the external agent's."""
    from agent import prompt_builder as pb
    from agent import system_prompt as sp
    from hermes_sdk.services import is_default_soul

    def persona() -> list[Any]:
        soul = pb.load_soul_md(None, home_override=sp._agent_home(agent))
        return [soul] if isinstance(soul, str) and not is_default_soul(soul) else []

    pieces = (
        ("persona", persona),
        ("skills", lambda: [sp._skills_prompt(agent)]),
        ("memory", lambda: sp._memory_parts(agent)),
    )
    parts: list[str] = []
    for label, build in pieces:
        try:
            parts.extend(p.strip() for p in build() if isinstance(p, str) and p.strip())
        except Exception:
            logger.debug("external runtime: %s context unavailable", label, exc_info=True)
    return "\n\n".join(parts)


def _content_parts(user_message: Any) -> tuple[Mapping[str, Any], ...]:
    """The user's message as content parts when it carries anything but text (an image); else ()."""
    if not isinstance(user_message, list):
        return ()
    parts = tuple(p for p in user_message if isinstance(p, Mapping))
    return parts if any(p.get("type") not in ("text", "input_text") for p in parts) else ()


def run_external_runtime_turn(agent: Any, *, user_message: Any, messages: list[dict[str, Any]],
                           current_turn_user_idx: Any = None, turn_id: Any = None,
                           effective_task_id: Any = None, original_user_message: Any = None,
                           should_review_memory: bool = False) -> dict[str, Any]:
    """Run this turn on the profile's runtime. The user's row is ALREADY in ``messages``."""
    section = getattr(agent, "_external_runtime", None) or {}
    provider, why = _resolve_provider(section)
    name = configured_provider_name(section) or "(none)"
    if provider is None:
        logger.warning("external runtime turn refused (session=%s): %s", getattr(agent, "session_id", None), why)
        return _result(agent, messages, final_response=why, completed=False, error=why,
                       interrupt=_consume_interrupt(agent, True), api_calls=0)
    from agent import external_runtime_tools

    profile = _profile_name(agent)
    session_id = str(getattr(agent, "session_id", "") or "")
    with external_runtime_tools.serving(agent, profile=profile, session_id=session_id,
                                        task_id=str(effective_task_id or session_id or "default")) as publish:
        host = _ExternalRuntimeHost(agent, name, publish if session_id else None)
        request = RuntimeTurnRequest(
            profile=profile, session_id=session_id,
            user_input=_text_of(user_message), settings=dict(section),
            source=str(getattr(agent, "platform", "") or ""),
            turn_author=getattr(agent, "_turn_author", None) or None,
            bot_protocol=_bot_protocol(agent),
            user_content=_content_parts(user_message) if provider.accepts_attachments else (),
            history=tuple(_prior_history(messages, current_turn_user_idx)),
            context=_hermes_context(agent),
            room_id=_room_of(agent),
        )
        turn, failure = _provider_turn(provider, request, host, name)
    if failure is not None:
        return _result(agent, messages, final_response=failure, completed=False, error=failure,
                       interrupt=_consume_interrupt(agent, True), api_calls=0)
    result = _finish_turn(agent, messages, turn, host, name)
    _after_turn(agent, turn, messages, result["final_response"], steered=host._steered,
                original_user_message=user_message if original_user_message is None else original_user_message,
                should_review_memory=should_review_memory)
    return result


def _provider_turn(provider: ExternalRuntimeProvider, request: RuntimeTurnRequest, host: RuntimeHost,
                   name: str) -> tuple[Optional[RuntimeTurnResult], Optional[str]]:
    """``(result, None)``, or ``(None, the turn's error)`` when the provider itself faulted."""
    try:
        turn = provider.run_turn(request, host)
        if not isinstance(turn, RuntimeTurnResult):
            raise TypeError(f"run_turn returned {type(turn).__name__}, not RuntimeTurnResult")
        return turn, None
    except Exception as exc:
        logger.exception("external runtime %s turn failed", name)
        return None, f"External runtime '{name}' failed: {exc}"


def _finish_turn(agent: Any, messages: list[dict[str, Any]], turn: RuntimeTurnResult,
                 host: "_ExternalRuntimeHost", name: str) -> dict[str, Any]:
    interrupt = _consume_interrupt(agent, True)
    final = turn.final_text or ""
    rows = [dict(r) for r in turn.projected_messages] or ([{"role": "assistant", "content": final}] if final else [])
    durable = _persist(agent, rows, messages)
    changed, state = host.pending_state()
    # Bound only with the transcript it belongs to: a session id stored for rows that were lost would
    # resume an external session the person's history no longer shows.
    if changed and (durable or not state):
        _write_runtime_state(agent, name, state)
    interrupted = interrupt[0] or turn.interrupted
    completed = not turn.interrupted and turn.error is None
    if turn.error and not interrupted:
        # What the turn delivered AND why it stopped, as the native loop words a failed turn
        # (turn_recovery._with_delivered_partial). Showing only the text hid the failure: found live,
        # a turn that ran out its time answered with its last line and nothing to say it had stopped.
        from agent.turn_recovery import _with_delivered_partial

        shown, _ = _with_delivered_partial(str(turn.error), str(turn.error), final)
    else:
        shown = final if final or completed else (turn.error or "")
    if not durable and getattr(agent, "_session_db", None) is not None:
        logger.warning("external runtime %s turn was delivered but could NOT be persisted (session=%s)",
                       name, getattr(agent, "session_id", None))
    # The agent is the sole persister of this turn's rows (as on the codex path): a gateway re-write
    # would insert the user's row a second time.
    return _result(agent, messages, final_response=shown, completed=completed, error=turn.error,
                   interrupt=(interrupted, interrupt[1], interrupt[2]), api_calls=1,
                   agent_persisted=True, external_runtime=name,
                   **({"usage": dict(turn.usage)} if turn.usage else {}))


def _after_turn(agent: Any, turn: RuntimeTurnResult, messages: list[dict[str, Any]], final: str, *,
                steered: bool, original_user_message: Any, should_review_memory: bool) -> None:
    """What the native loop's finalizer does once a turn has reached the person, as the codex runtime
    mirrors it: steers the agent took are marked read, external memory synced, the title settled, and
    (where the provider asks, ``background_review``) the memory/skill review forked off the transcript."""
    completed = not turn.interrupted and turn.error is None
    if steered and completed:
        from agent.interrupt_control import note_model_response

        _call_guarded(note_model_response, "note_model_response raised", agent)
    review_memory = review_skills = False
    try:
        from agent.background_review import with_owed_background_review
        from agent.review_signals import restart_skill_review_count

        agent._iters_since_skill = int(getattr(agent, "_iters_since_skill", 0) or 0) + int(turn.tool_iterations or 0)
        if not getattr(agent, "skip_background_review", True):
            review_memory = bool(should_review_memory)
            review_skills = (0 < int(getattr(agent, "_skill_nudge_interval", 0) or 0) <= agent._iters_since_skill
                             and "skill_manage" in (getattr(agent, "valid_tool_names", None) or ()))
            if not turn.interrupted:  # an interrupted turn keeps its reviews due
                if review_memory:
                    agent._turns_since_memory = 0
                if review_skills:
                    restart_skill_review_count(agent)
            review_memory, review_skills = with_owed_background_review(agent, review_memory, review_skills)
    except Exception:
        logger.debug("external runtime: review bookkeeping raised", exc_info=True)
    if completed:
        _call_guarded(getattr(agent, "_sync_external_memory_for_turn", None), "external memory sync raised",
                      original_user_message=original_user_message, final_response=final, interrupted=False,
                      messages=messages)
    try:
        from agent.title_generator import settle_title_from_answer
        from agent.turn_context import start_deferred_title_upgrade

        start_deferred_title_upgrade(agent)
        settle_title_from_answer(agent, final, stopped=not completed)
    except Exception:
        logger.debug("external runtime: title settlement raised", exc_info=True)
    if final and not turn.interrupted and (review_memory or review_skills):
        _call_guarded(getattr(agent, "_spawn_background_review", None), "background review spawn raised",
                      messages_snapshot=list(messages), review_memory=review_memory, review_skills=review_skills)

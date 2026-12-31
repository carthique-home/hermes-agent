"""Agent Runtime Provider ABC: a profile whose turns run on an external agent.

An external runtime executes a whole turn — the agent's own reasoning, tools and permissions — outside
Hermes's model loop, for a profile whose config carries an ``external_runtime`` section::

    external_runtime:
      provider: <name>        # a registered ExternalRuntimeProvider
      ...                     # the provider's own settings, passed through unread

Core keeps everything around the turn: the session and its transcript, the profile's identity in
Bot Mode (roster, Bot Chat, DMs, Group Chats), streaming to every surface, the approval gate and
interrupts. The provider only runs the turn: it receives a :class:`RuntimeTurnRequest` and a
:class:`RuntimeHost` (its line back into the live session) and returns a :class:`RuntimeTurnResult`.

The codex app-server (``api_mode: codex_app_server``) is the in-tree runtime with the same shape;
this is the open seam for others — an ACP agent, a hosted agent service — without forking the loop.

Providers register via :meth:`PluginContext.register_external_runtime_provider`. A configured provider
that is not registered, or reports unavailable, fails the turn closed with a named error: a runtime
profile never falls back to Hermes's own model loop, which would answer as the wrong agent.

A runtime turn holds the live session's stream, approval and interrupt callbacks, so providers run
in-process only (``plugins.isolation: host`` refuses the registrar).

The external agent is not cut off from Hermes: :meth:`RuntimeHost.hermes_tools` hands it this
session's own tools (memory, skills, todo, clarify, delegation, kanban, cron, messaging, the
profile's MCP servers and connectors) as an MCP server it can call back into while a turn runs
(``agent/external_runtime_tools.py``), each call through the same approval gate and hooks as a
tool Hermes's own loop calls. :attr:`RuntimeTurnRequest.context` carries what Hermes would tell its own
model about the profile and its person, :meth:`RuntimeHost.take_steer` the person's mid-turn ``/steer``.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Collection, Mapping, Optional, Sequence

from agent.provider_base import ProviderBase


@dataclass(frozen=True)
class RuntimeTools:
    """Where an external agent reaches this Hermes session's own tools: an MCP server (streamable
    HTTP, JSON-RPC) at ``path`` on this gateway's API server, authenticated by ``token`` in the
    ``X-Hermes-Runtime-Token`` header on top of whatever admits the caller to the API server (its key,
    or a peer pass through the Webapp's ``/api/peer/`` route). The token is stable for the session, so
    an agent session resumed on a later turn keeps working; calls are served only while one of the
    session's turns is running."""

    token: str
    path: str
    #: The header the token rides in.
    header: str = "X-Hermes-Runtime-Token"


class RuntimeHost(abc.ABC):
    """The live session, as one runtime turn sees it. Implemented by core (``agent/external_runtime.py``).

    Every method is safe to call from any thread and never raises into the provider: a surface that
    cannot show an event drops it. The non-abstract methods have inert defaults, so a host written
    against an earlier version of this interface still works.
    """

    @abc.abstractmethod
    def emit_text(self, delta: str) -> None:
        """Stream a chunk of the agent's reply to every surface watching this session."""

    @abc.abstractmethod
    def emit_tool(self, tool_id: str, title: str, status: str, *, detail: str = "",
                  args: Optional[Mapping[str, Any]] = None) -> None:
        """Show the agent's tool activity: ``status`` is ``started``, ``completed`` or ``failed``;
        ``args`` (on ``started``) are the call's input as the agent reported it, ``detail`` (on
        completion) its output."""

    @abc.abstractmethod
    def emit_interim(self, text: str) -> None:
        """Show interim commentary that is not the final reply."""

    def emit_reasoning(self, delta: str) -> None:
        """Stream a chunk of the agent's thinking, where a surface shows reasoning."""

    def emit_reasoning_done(self, text: str) -> None:
        """One block of the agent's thinking is over: *text* is all of it (surfaces that show reasoning
        per block, rather than streamed, get it here)."""

    def emit_status(self, text: str) -> None:
        """The turn's live status line ("⏳ waiting on <agent> — <what it is doing>…"; "" clears it):
        what every surface shows while no reply streams, as it does during a native turn's model wait.
        Surfaces recognise the ``⏳ waiting on`` / ``⏳ still waiting on`` forms as a named wait."""

    def emit_plan(self, entries: Sequence[Mapping[str, Any]]) -> None:
        """Show the agent's current plan as the session's task list: the WHOLE plan each time, entries
        of ``{content, status}`` with status ``pending``, ``in_progress`` or ``completed``."""

    def ask(self, questions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Put 1-5 questions to the person on one card (Hermes's clarify): each ``{question,
        choices?, multi_select?}``, at most 4 choices. Blocks until answered. Returns clarify's result,
        ``{responses: [{question, status, user_response}], outcome}``; an ``outcome`` other than
        ``submitted`` means nobody answered (cron, a single query, a dismissed card)."""
        return {"responses": [], "outcome": "undelivered"}

    def hermes_tools(self, *, exclude: Collection[str] = ()) -> Optional[RuntimeTools]:
        """This session's Hermes tools as an MCP server for the external agent (:class:`RuntimeTools`),
        minus ``exclude`` (tool names the agent has its own of: a shell, files); None when this host
        cannot serve them."""
        return None

    def take_steer(self) -> str:
        """What the person added while this turn runs (Hermes's ``/steer``), taken: the text, or "" when
        nothing is waiting. A provider polls it and hands the text to its agent mid-turn, as the native
        loop does at its next tool boundary; a steer left untaken at the turn's end becomes the next turn."""
        return ""

    @abc.abstractmethod
    def request_approval(self, tool: str, reason: str, rule_key: str) -> bool:
        """Put a permission the agent asks for to the person, through Hermes's approval gate.

        Blocks until answered. False when refused, and when nobody can answer (cron, a single
        query, a surface with no user): runtime permissions fail closed, like Hermes's own."""

    @abc.abstractmethod
    def interrupted(self) -> bool:
        """Whether the person interrupted this turn; the provider should cancel and return."""

    @abc.abstractmethod
    def session_state(self) -> dict[str, Any]:
        """This provider's durable state for this Hermes session (e.g. the external session id)."""

    @abc.abstractmethod
    def set_session_state(self, state: Optional[Mapping[str, Any]]) -> None:
        """Replace that state (``None`` clears it). Persisted only with a durable transcript."""


@dataclass(frozen=True)
class RuntimeTurnRequest:
    """One turn for a runtime profile. Plain data."""

    profile: str
    session_id: str
    user_input: str
    settings: Mapping[str, Any]
    #: The surface the turn came from (``cli``, ``webapp``, ``bot_room``, a messaging platform).
    source: str = ""
    #: Who is speaking when it is not the person: a Bot's DM, a room member (``agent/turn_author``).
    turn_author: Optional[Mapping[str, Any]] = None
    #: Bot Mode's protocol for this profile (its handle, teammates, the single-reply contract);
    #: "" outside a canonical Bot Chat. A provider passes it to its agent as standing instructions.
    bot_protocol: str = ""
    #: Files bound to the turn; only offered to a provider whose ``accepts_attachments`` is True.
    attachments: Sequence[Mapping[str, Any]] = ()
    #: The user's message as content parts when it carries more than text (an image the person sent:
    #: ``{"type": "image_url", "image_url": {"url": "data:…"}}``); () for a text-only message, which
    #: ``user_input`` holds. Only offered to a provider whose ``accepts_attachments`` is True.
    user_content: Sequence[Mapping[str, Any]] = ()
    #: The session's prior transcript (role/content rows), for a provider starting a fresh external
    #: session that should not begin blind.
    history: Sequence[Mapping[str, Any]] = ()
    #: What Hermes's own system prompt carries about this profile and its person: the persona
    #: (SOUL.md), memory and user profile, and the skills index; "" when there is none. A provider
    #: gives it to a fresh external session once, as standing context (a resumed one already has it).
    context: str = ""
    #: The Group Chat this turn is in: a room member's session (``Group: <room_id>``) carries its room's
    #: id; "" for every other turn. A provider may run a group's members together (one agent per room).
    room_id: str = ""


@dataclass
class RuntimeTurnResult:
    """The outcome of one runtime turn."""

    final_text: str = ""
    #: Rows to append to the transcript after the user's message (assistant text, tool summaries),
    #: in the chat-completions shape. Empty means one assistant row of ``final_text``.
    projected_messages: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    #: A turn that could not complete; shown to the person and recorded as the turn's error.
    error: Optional[str] = None
    tool_iterations: int = 0
    usage: Optional[Mapping[str, Any]] = None


class ExternalRuntimeProvider(ProviderBase):
    """Abstract base class for an external external runtime.

    :attr:`name` is the ``external_runtime.provider`` value.
    """

    #: Whether turns may carry the room's bound files (:attr:`RuntimeTurnRequest.attachments`).
    accepts_attachments: bool = False
    #: Whether Hermes's background memory/skill review follows this runtime's turns, as it follows
    #: its own: a fork on the profile's own model reads the turn's transcript and saves what is worth
    #: keeping. Off by default; a runtime whose agent keeps its own memory has no use for it.
    background_review: bool = False

    def is_available(self) -> bool:
        """Whether this runtime can run here. MUST NOT make network calls. False fails the turn closed."""
        return True

    def validate_settings(self, settings: Mapping[str, Any]) -> str:
        """Why ``settings`` (the profile's ``external_runtime`` section) cannot run, or "" when they can.
        Checked before every turn; a refusal fails the turn with this text."""
        return ""

    @abc.abstractmethod
    def run_turn(self, request: RuntimeTurnRequest, host: RuntimeHost) -> RuntimeTurnResult:
        """Run one turn to completion (synchronously) and return its result.

        Stream through ``host`` as the agent works; poll ``host.interrupted()`` and cancel promptly.
        Raise only for a fault in the provider itself: core turns it into the turn's error."""

    def close_session(self, profile: str, session_id: str) -> None:
        """Release anything held for a Hermes session (it was deleted or reset). Optional."""

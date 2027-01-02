"""External external runtimes: a profile whose turns run on a registered ExternalRuntimeProvider.

Pins the contract of ``agent/external_runtime*.py``:

* the registrar is a scoped provider row, and in-process only (``plugins.isolation: host`` refuses it);
* a profile's ``external_runtime`` section binds the agent per turn (api_mode, compression and review off)
  and unbinding restores what binding changed;
* a bound turn runs on the provider through the REAL ``run_conversation`` — the model is never called —
  and the provider's rows and per-session state are durable together;
* every refusal (no provider, unregistered, unavailable, bad settings, provider fault) fails the turn
  closed with a named error and still never calls the model;
* the host bridges approvals (failing closed), interrupts, streaming, and Bot Mode's protocol only in
  the canonical Bot Chat;
* the rest of a native turn holds: Hermes's context for the profile, /steer (taken, or handed back as
  the next turn), background review where the provider asks, and detached forks on the profile's model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import external_runtime, external_runtime_registry as registry
from agent.external_runtime_provider import (
    ExternalRuntimeProvider, RuntimeHost, RuntimeTurnRequest, RuntimeTurnResult,
)
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    registry._reset_for_tests()
    yield
    registry._reset_for_tests()


class _Provider(ExternalRuntimeProvider):
    """Records each request; each turn emits, keeps a counter in session state and replies."""

    def __init__(self, name="fake", *, available=True, refusal="", raises=None, reply="hello from the agent",
                 error=None, interrupted=False, ask=None):
        self._name, self.available, self.refusal, self.raises = name, available, refusal, raises
        self.reply, self.error, self.interrupted_result, self.ask = reply, error, interrupted, ask
        self.requests: list[RuntimeTurnRequest] = []
        self.states: list[dict] = []
        self.approvals: list[bool] = []

    @property
    def name(self):
        return self._name

    def is_available(self):
        return self.available

    def validate_settings(self, settings):
        return self.refusal

    def run_turn(self, request, host):
        self.requests.append(request)
        if self.raises:
            raise self.raises
        state = host.session_state()
        self.states.append(state)
        host.emit_text("hel")
        host.emit_tool("t1", "run cell", "started")
        host.emit_tool("t1", "run cell", "completed", detail="ok")
        if self.ask:
            self.approvals.append(host.request_approval("worker", self.ask, "rule:x"))
        host.set_session_state({"external_session": state.get("external_session") or "S1",
                                "turns": int(state.get("turns", 0)) + 1})
        return RuntimeTurnResult(final_text=self.reply, error=self.error, interrupted=self.interrupted_result)


def _register(provider):
    registry.register_provider(provider)
    return provider


def _make_agent(tmp: Path, *, session_id="s1"):
    home = tmp / "home"
    (home / "logs").mkdir(parents=True, exist_ok=True)
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("run_agent._hermes_home", home),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent.client.chat.completions.create.side_effect = AssertionError("the model must not be called")
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.save_trajectories = False
    db = storage_handle(tmp / "db")
    seed_session(db, session_id, "tui", model="test/model")
    agent._session_db = agent.persistence = db
    agent._session_db_created = True
    agent.session_id = session_id
    agent._last_flushed_db_idx = 0
    agent._flushed_db_message_ids = set()
    agent._flushed_db_message_session_id = None
    agent._persist_disabled = False
    return agent


def _run(agent, config, text="do the thing", history=None):
    with patch("hermes_cli.config.load_config_readonly", return_value=config):
        return agent.run_conversation(text, conversation_history=history or [])


RUNTIME = {"external_runtime": {"provider": "fake", "agent": "worker-1"}}


# ── registrar ────────────────────────────────────────────────────────────────

def test_registrar_row_and_isolation_refusal():
    from hermes_cli.plugin_isolation import HOST_UNSUPPORTED_CTX_METHODS
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_registrars import _ROWS_BY_METHOD

    row = _ROWS_BY_METHOD["register_external_runtime_provider"]
    assert row[2] == "agent.external_runtime_registry"
    assert row[3] == "agent.external_runtime_provider:ExternalRuntimeProvider"
    assert hasattr(PluginContext, "register_external_runtime_provider")
    assert "register_external_runtime_provider" in HOST_UNSUPPORTED_CTX_METHODS


def test_registry_is_case_insensitive_scoped_and_typed():
    p = _register(_Provider("Vantage"))
    assert registry.get_provider("vantage") is p
    registry.register_provider(_Provider("other"), scope="/tmp/some-profile")
    assert registry.get_provider("other") is None
    with pytest.raises(TypeError):
        registry.register_provider(object())


# ── binding ──────────────────────────────────────────────────────────────────

def test_bind_and_unbind_restore_what_binding_changed():
    agent = SimpleNamespace(api_mode="chat_completions", compression_enabled=True, skip_background_review=False)
    assert external_runtime.bind_profile_runtime(agent, RUNTIME) == RUNTIME["external_runtime"]
    assert (agent.api_mode, agent.compression_enabled, agent.skip_background_review) == ("external_runtime", False, True)
    assert external_runtime.is_runtime_bound(agent)
    external_runtime.bind_profile_runtime(agent, RUNTIME)  # idempotent: the saved originals are not overwritten
    external_runtime.bind_profile_runtime(agent, {})
    assert (agent.api_mode, agent.compression_enabled, agent.skip_background_review) == ("chat_completions", True, False)
    assert not external_runtime.is_runtime_bound(agent)


@pytest.mark.parametrize("section", [None, "vantage", 3, [], {}, {"provider": ""}, {"provider": 7}])
def test_a_malformed_section_still_binds_and_fails_closed(tmp_path, section):
    agent = _make_agent(tmp_path)
    result = _run(agent, {"external_runtime": section})
    assert result["completed"] is False
    assert "names no provider" in result["error"]
    agent.client.chat.completions.create.assert_not_called()


def test_no_section_is_hermes_s_own_loop(tmp_path):
    agent = _make_agent(tmp_path)
    _register(_Provider())
    agent.client.chat.completions.create.side_effect = RuntimeError("model called")
    _run(agent, {})
    assert agent.client.chat.completions.create.called
    assert not external_runtime.is_runtime_bound(agent)


# ── the turn, end to end ─────────────────────────────────────────────────────

def test_turn_runs_on_the_provider_and_is_durable(tmp_path):
    p = _register(_Provider())
    agent = _make_agent(tmp_path)
    result = _run(agent, RUNTIME)
    assert result["completed"] is True and result["final_response"] == "hello from the agent"
    assert result["external_runtime"] == "fake" and result["agent_persisted"] is True
    req = p.requests[0]
    assert (req.user_input, req.session_id, req.settings["agent"]) == ("do the thing", "s1", "worker-1")
    rows = [(m["role"], m["content"]) for m in conversation(agent._session_db, "s1")]
    assert rows == [("user", "do the thing"), ("assistant", "hello from the agent")]
    assert external_runtime._read_runtime_state(agent, "fake") == {"external_session": "S1", "turns": 1}
    agent.client.chat.completions.create.assert_not_called()


def test_session_state_and_history_carry_to_the_next_turn(tmp_path):
    p = _register(_Provider())
    agent = _make_agent(tmp_path)
    first = _run(agent, RUNTIME, "first")
    _run(agent, RUNTIME, "second", history=first["messages"])
    assert p.states == [{}, {"external_session": "S1", "turns": 1}]
    assert [h["content"] for h in p.requests[1].history] == ["first", "hello from the agent"]
    assert external_runtime._read_runtime_state(agent, "fake")["turns"] == 2


def test_state_is_per_session(tmp_path):
    p = _register(_Provider())
    a = _make_agent(tmp_path / "a", session_id="sa")
    b = _make_agent(tmp_path / "b", session_id="sb")
    _run(a, RUNTIME)
    _run(b, RUNTIME)
    assert p.states == [{}, {}]


def test_state_of_another_provider_is_not_handed_over(tmp_path):
    _register(_Provider())
    agent = _make_agent(tmp_path)
    _run(agent, RUNTIME)
    assert external_runtime._read_runtime_state(agent, "other") == {}


def test_state_is_not_bound_when_the_transcript_is_not_durable(tmp_path, monkeypatch):
    _register(_Provider())
    agent = _make_agent(tmp_path)
    monkeypatch.setattr(agent, "_flush_messages_to_session_db", lambda messages: False)
    result = _run(agent, RUNTIME)
    assert result["final_response"] == "hello from the agent"
    assert external_runtime._read_runtime_state(agent, "fake") == {}


# ── refusals ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("provider,config,expect", [
    (None, RUNTIME, "no plugin registered it"),
    (_Provider(available=False), RUNTIME, "reports unavailable"),
    (_Provider(refusal="agent 'x' is not a sandbox"), RUNTIME, "cannot run this profile: agent 'x' is not a sandbox"),
    (_Provider(raises=RuntimeError("socket closed")), RUNTIME, "failed: socket closed"),
])
def test_refusals_fail_closed_and_never_call_the_model(tmp_path, provider, config, expect):
    if provider is not None:
        _register(provider)
    agent = _make_agent(tmp_path)
    result = _run(agent, config)
    assert result["completed"] is False and expect in result["error"]
    agent.client.chat.completions.create.assert_not_called()


def test_a_provider_returning_the_wrong_type_is_an_error(tmp_path):
    class Bad(_Provider):
        def run_turn(self, request, host):
            return "text"
    _register(Bad())
    result = _run(_make_agent(tmp_path), RUNTIME)
    assert result["completed"] is False and "not RuntimeTurnResult" in result["error"]


def test_a_runtime_error_is_reported_not_raised(tmp_path):
    _register(_Provider(reply="", error="agent stopped"))
    result = _run(_make_agent(tmp_path), RUNTIME)
    assert result["completed"] is False and result["error"] == "agent stopped"
    assert result["final_response"] == "agent stopped"
    assert result["failed"] is True


def test_a_failed_turn_shows_what_it_said_and_why_it_stopped(tmp_path):
    """Found live: a turn that ran out its time answered with its last line and nothing to say it had
    stopped, and a streamed one would have been suppressed as already delivered. A failed turn is
    worded as the native loop's (delivered text, then the error) and marked failed, so the gateway
    sends it; the error stays distinct from the reply (the retention contract)."""
    _register(_Provider(reply="Let me hand the browser over to you.",
                        error="worker-1 could not complete the turn (TimeoutError: did not finish within 1800s)"))
    result = _run(_make_agent(tmp_path), RUNTIME)
    assert result["failed"] is True and result["completed"] is False
    assert result["final_response"] == ("Let me hand the browser over to you.\n\n"
                                        "worker-1 could not complete the turn (TimeoutError: did not finish within 1800s)")
    assert result["error"] != result["final_response"]


def test_a_turn_the_person_stopped_is_not_a_failure(tmp_path):
    _register(_Provider(reply="partial", error="stopped mid-call", interrupted=True))
    result = _run(_make_agent(tmp_path), RUNTIME)
    assert result["final_response"] == "partial" and "failed" not in result
    assert result["interrupted"] is True


@pytest.mark.parametrize("provider", [None, _Provider(raises=RuntimeError("socket closed"))])
def test_a_refused_or_faulted_turn_is_a_failure(tmp_path, provider):
    if provider is not None:
        _register(provider)
    result = _run(_make_agent(tmp_path), RUNTIME)
    assert result["failed"] is True and result["final_response"] == result["error"]


# ── the host ─────────────────────────────────────────────────────────────────

def _host(**agent_attrs):
    agent = SimpleNamespace(**{"_interrupt_requested": False, **agent_attrs})
    return external_runtime._ExternalRuntimeHost(agent, "fake"), agent


@pytest.mark.parametrize("gate,expect", [({"approved": True}, True), ({"approved": False}, False), ({}, False)])
def test_approvals_go_through_hermes_s_gate(monkeypatch, gate, expect):
    calls = []
    monkeypatch.setattr("approval.gate.request_tool_approval",
                        lambda tool, reason, rule_key="": calls.append((tool, reason, rule_key)) or gate)
    host, _ = _host()
    assert host.request_approval("worker", "run rm", "rule:1") is expect
    assert calls == [("worker", "run rm", "rule:1")]


def test_an_approval_gate_fault_refuses(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no gate")
    monkeypatch.setattr("approval.gate.request_tool_approval", boom)
    host, _ = _host()
    assert host.request_approval("worker", "x", "r") is False


def test_streaming_reaches_the_agent_s_callbacks_and_survives_a_broken_hook():
    seen = []
    host, _ = _host(_fire_stream_delta=seen.append, _touch_activity=lambda *_: None,
                    tool_progress_callback=lambda *a, **k: seen.append(("progress", a[0], a[1])),
                    tool_start_callback=lambda *a: (_ for _ in ()).throw(RuntimeError("broken hook")),
                    tool_complete_callback=lambda *a: seen.append(("done", a[1], a[3])),
                    _emit_interim_assistant_message=lambda m: seen.append(("interim", m["content"])),
                    show_commentary=True)
    host.emit_text("abc")
    host.emit_text("")
    host.emit_tool("t", "cell", "started")
    host.emit_tool("t", "cell", "failed", detail="boom")
    host.emit_interim("thinking…")
    assert seen == ["abc", ("progress", "tool.started", "cell"), ("progress", "tool.completed", "cell"),
                    ("done", "cell", "boom"), ("interim", "thinking…")]


def test_text_before_a_tool_call_is_sealed_as_its_own_segment_as_the_native_loop_does():
    """Found live over Iris: commentary and reply grew one Slack draft, which the final reply (only
    what followed the last tool) did not match, so the answer was posted twice."""
    seen = []
    host, agent = _host(_fire_stream_delta=lambda t: seen.append(("text", t)),
                        stream_delta_callback=lambda t: seen.append(("display", t)), _touch_activity=lambda *_: None)
    host.emit_tool("t0", "cell", "started")              # nothing streamed yet: nothing to seal
    host.emit_text("Let me check. ")
    host.emit_tool("t1", "cell", "started")
    host.emit_tool("t1", "cell", "completed", detail="2")
    host.emit_tool("t2", "cell", "started")              # no text since the last seal
    host.emit_text("It is 2.")
    assert seen == [("text", "Let me check. "), ("display", None), ("text", "It is 2.")]
    assert agent._stream_needs_break is True


def test_interrupt_is_visible_to_the_provider_and_consumed():
    class Interruptible(_Provider):
        def run_turn(self, request, host):
            self.saw = host.interrupted()
            return RuntimeTurnResult(final_text="", interrupted=True)
    p = _register(Interruptible())
    agent = SimpleNamespace(_external_runtime=RUNTIME["external_runtime"], _interrupt_requested=True,
                            _interrupt_message="stop", session_id="s", _session_db=None, platform="cli")
    agent.clear_interrupt = lambda: setattr(agent, "_interrupt_requested", False)
    result = external_runtime.run_external_runtime_turn(agent, user_message="x", messages=[])
    assert p.saw is True
    assert result["interrupted"] is True and result["completed"] is False
    assert result["interrupt_message"] == "stop" and agent._interrupt_requested is False


def test_bot_protocol_only_in_the_canonical_bot_chat(monkeypatch):
    monkeypatch.setattr("bots.roster_probe.get_bot_mode_protocol_section", lambda home=None: "## Messaging other agents")
    assert external_runtime._bot_protocol(SimpleNamespace(_session_title_hint="Bot Chat")) == "## Messaging other agents"
    assert external_runtime._bot_protocol(SimpleNamespace(_session_title_hint="Group: r · t1")) == ""
    assert external_runtime._bot_protocol(SimpleNamespace(_session_title_hint="")) == ""


@pytest.mark.parametrize("title,expect", [
    ("Group: room-7f3a", "room-7f3a"),               # a room member's session: its room's id
    ("Group: room-7f3a ", "room-7f3a"),
    ("Group: Weekend plans", ""),                    # a legacy Desktop group: a display name, no room id
    ("Group: ", ""),
    ("Bot Chat", ""),
    ("Groups: room-7f3a", ""),
    ("", ""),
])
def test_a_turn_knows_its_group_chat_only_from_a_room_member_s_session(title, expect):
    assert external_runtime._room_of(SimpleNamespace(_session_title_hint=title)) == expect


def test_the_request_carries_the_turn_s_room(tmp_path):
    p = _register(_Provider())
    agent = _make_agent(tmp_path)
    agent._session_title_hint = "Group: room-7f3a"
    _run(agent, RUNTIME)
    agent._session_title_hint = "a chat"
    _run(agent, RUNTIME, "again")
    assert [r.room_id for r in p.requests] == ["room-7f3a", ""]


@pytest.mark.parametrize("content,expect", [
    ("plain", "plain"),
    ([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}, {"type": "input_text", "text": "b"}], "a\nb"),
    (None, ""),
])
def test_user_input_text(content, expect):
    assert external_runtime._text_of(content) == expect


def test_reasoning_and_plan_reach_the_surfaces_as_hermes_s_own_do():
    import json
    seen = []
    host, _ = _host(_fire_reasoning_delta=lambda t: seen.append(("reasoning", t)), _touch_activity=lambda *_: None,
                    tool_start_callback=lambda *a: seen.append(("start", a[0], a[1])),
                    tool_progress_callback=lambda *a, **k: None,
                    tool_complete_callback=lambda *a: seen.append(("done", a[0], a[1], json.loads(a[3]))))
    host.emit_reasoning("weighing it")
    host.emit_reasoning("")
    host.emit_plan([{"content": "read the logs", "status": "completed"}, {"content": "fix", "status": "in-progress"},
                    {"content": "  ", "status": "pending"}, "junk", {"content": "ship"}])
    host.emit_plan([])
    assert seen[0] == ("reasoning", "weighing it")
    start, done = seen[1], seen[2]
    from tools.todo_tool import is_todo_tool_name
    assert start[:2] == ("start", "plan-1") and done[:2] == ("done", "plan-1")
    assert is_todo_tool_name(start[2]) and done[2] == start[2]
    assert done[3]["todos"] == [{"id": "1", "content": "read the logs", "status": "completed"},
                                {"id": "2", "content": "fix", "status": "in_progress"},
                                {"id": "5", "content": "ship", "status": "pending"}]
    cleared = seen[4][3]
    assert cleared["todos"] == [] and cleared["revision"] >= done[3]["revision"] >= 1


def test_a_runtime_turn_gives_every_surface_the_signals_a_native_turn_does():
    """The status line (thinking_callback), reasoning start and block (reasoning.available, which the
    API stream carries), tool generation, and tool events with their call ids."""
    seen = []
    host, _ = _host(_touch_activity=lambda *_: None, thinking_callback=lambda t: seen.append(("status", t)),
                    reasoning_started_callback=lambda: seen.append(("reasoning.started",)),
                    _fire_reasoning_delta=lambda t: seen.append(("delta", t)),
                    tool_gen_callback=lambda name: seen.append(("generating", name)),
                    tool_progress_callback=lambda *a, **k: seen.append(("progress", a[0], a[1], k.get("tool_call_id"))),
                    tool_start_callback=lambda *a: None, tool_complete_callback=lambda *a: None)
    host.emit_status("⏳ waiting on worker-1…")
    host.emit_reasoning("hm")
    host.emit_reasoning("m")
    host.emit_reasoning_done("hmm")
    host.emit_reasoning("again")
    host.emit_tool("t9", "run cell", "started")
    host.emit_tool("t9", "run cell", "completed", detail="2")
    host.emit_status("")
    assert seen == [("status", "⏳ waiting on worker-1…"), ("reasoning.started",), ("delta", "hm"), ("delta", "m"),
                    ("progress", "reasoning.available", "_thinking", None), ("reasoning.started",), ("delta", "again"),
                    ("generating", "run cell"), ("progress", "tool.started", "run cell", "t9"),
                    ("progress", "tool.completed", "run cell", "t9"), ("status", "")]


def test_tool_args_reach_the_cards():
    seen = []
    host, _ = _host(_touch_activity=lambda *_: None, tool_progress_callback=lambda *a, **k: None,
                    tool_start_callback=lambda *a: seen.append(a), tool_complete_callback=lambda *a: seen.append(a))
    host.emit_tool("t", "run_cell", "started", args={"code": "1+1"})
    host.emit_tool("t", "run_cell", "completed", detail="2", args={"code": "1+1"})
    assert seen == [("t", "run_cell", {"code": "1+1"}), ("t", "run_cell", {"code": "1+1"}, "2")]


def test_ask_puts_clarify_to_the_person_and_returns_its_result():
    asked = []

    def clarify(questions):
        asked.append(questions)
        return {"answers": {"q0": "Allow", "q1": "This session"}, "outcome": "submitted"}
    host, _ = _host(clarify_callback=clarify)
    result = host.ask([{"question": "Allow the backend?", "choices": ["Allow", "Deny"]},
                       {"question": "For how long?", "choices": ["Once", "This session"]}])
    assert result["outcome"] == "submitted"
    assert [r["user_response"] for r in result["responses"]] == ["Allow", "This session"]
    assert [q["question"] for q in asked[0]] == ["Allow the backend?", "For how long?"]


def test_ask_with_nobody_to_answer_or_bad_questions_is_not_an_answer():
    assert _host()[0].ask([{"question": "x"}])["outcome"] == "undelivered"
    host, _ = _host(clarify_callback=lambda q: {"answers": {}, "outcome": "submitted"})
    assert host.ask([])["outcome"] == "error"
    assert host.ask([{"question": "x", "choices": ["a", "b", "c", "d", "e"]}])["outcome"] == "submitted"  # capped at 4


def test_questions_to_the_person_carry_the_turn_s_context_to_any_thread(monkeypatch):
    """A provider asks from its own threads; the gateway's approval queue keys on the turn's
    ContextVars, which a plain thread does not have."""
    import contextvars
    import threading
    marker = contextvars.ContextVar("marker", default="none")
    marker.set("the turn")
    seen = []
    monkeypatch.setattr("approval.gate.request_tool_approval",
                        lambda tool, reason, rule_key="": seen.append(marker.get()) or {"approved": True})
    host, _ = _host(clarify_callback=lambda q: seen.append(marker.get()) or {"answers": {}, "outcome": "cancelled"})
    t = threading.Thread(target=lambda: (host.request_approval("w", "r", "k"), host.ask([{"question": "q"}])))
    t.start()
    t.join()
    assert seen == ["the turn", "the turn"]


# ── Hermes's tools for the external agent ────────────────────────────────────

@pytest.fixture
def _tools_root(tmp_path, monkeypatch):
    from agent import external_runtime_tools
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda **_: tmp_path)
    external_runtime_tools._reset_for_tests()
    yield external_runtime_tools
    external_runtime_tools._reset_for_tests()


_TOOLS = [{"type": "function", "function": {"name": "memory", "description": "Remember things",
                                            "parameters": {"type": "object", "properties": {"note": {"type": "string"}}}}},
          {"type": "function", "function": {"name": "terminal", "description": "Run a command", "parameters": {}}}]


def test_an_external_agent_calls_hermes_tools_back_during_the_turn_only(tmp_path, monkeypatch, _tools_root):
    import threading
    calls = []
    monkeypatch.setattr("agent.agent_runtime_helpers.invoke_tool",
                        lambda agent, name, args, task_id, tool_call_id=None: calls.append(
                            (name, args, task_id, tool_call_id.startswith("rt_"))) or '{"saved": true}')

    class CallsBack(_Provider):
        def run_turn(self, request, host):
            self.bridge = host.hermes_tools(exclude={"terminal"})
            out = {}
            # From another thread, as the API server's executor calls it.
            t = threading.Thread(target=lambda: out.update(
                listed=_tools_root.tools(self.bridge.token),
                result=_tools_root.call(self.bridge.token, "memory", {"note": "milk"}),
                excluded=_tools_root.call(self.bridge.token, "terminal", {})))
            t.start()
            t.join()
            self.out = out
            return RuntimeTurnResult(final_text="noted")
    p = _register(CallsBack())
    agent = _make_agent(tmp_path)
    agent.tools = _TOOLS
    assert _run(agent, RUNTIME)["completed"] is True
    assert p.bridge.path == "/v1/runtime/mcp" and p.bridge.header == "X-Hermes-Runtime-Token"
    assert [t["name"] for t in p.out["listed"]] == ["memory"]
    assert p.out["listed"][0]["inputSchema"]["properties"] == {"note": {"type": "string"}}
    assert p.out["result"] == ('{"saved": true}', False)
    assert p.out["excluded"][1] is True and "no tool 'terminal'" in p.out["excluded"][0]
    assert calls == [("memory", {"note": "milk"}, calls[0][2], True)] and calls[0][2]
    # After the turn: still listed (an agent lists them when its session starts), never run.
    assert [t["name"] for t in _tools_root.tools(p.bridge.token)] == ["memory"]
    text, is_error = _tools_root.call(p.bridge.token, "memory", {"note": "eggs"})
    assert is_error and "no turn running" in text and len(calls) == 1


def test_an_agent_calls_two_hermes_tools_at_once(tmp_path, monkeypatch, _tools_root):
    """Found live: an agent's parallel calls (skills_list beside another) both entered the turn's one
    captured context, and the second failed with "cannot enter context: ... is already entered"."""
    import threading
    both_in = threading.Barrier(2, timeout=10)

    def tool(agent, name, args, task_id, tool_call_id=None):
        both_in.wait()                                    # both calls are inside a tool at the same time
        return f'{{"{name}": true}}'
    monkeypatch.setattr("agent.agent_runtime_helpers.invoke_tool", tool)

    class Parallel(_Provider):
        def run_turn(self, request, host):
            token = host.hermes_tools().token
            self.results = {}
            threads = [threading.Thread(target=lambda n=n: self.results.update({n: _tools_root.call(token, n, {})}))
                       for n in ("memory", "skills")]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return RuntimeTurnResult(final_text="ok")
    p = _register(Parallel())
    agent = _make_agent(tmp_path)
    agent.tools = _TOOLS + [{"type": "function", "function": {"name": "skills", "description": "List skills",
                                                                "parameters": {}}}]
    assert _run(agent, RUNTIME)["completed"] is True
    assert p.results == {"memory": ('{"memory": true}', False), "skills": ('{"skills": true}', False)}


def test_the_tools_token_is_one_session_s_and_stable(tmp_path, monkeypatch, _tools_root):
    class Publishes(_Provider):
        tokens: list = []

        def run_turn(self, request, host):
            self.tokens.append(host.hermes_tools().token)
            return RuntimeTurnResult(final_text="ok")
    p = _register(Publishes())
    a = _make_agent(tmp_path / "a", session_id="sa")
    b = _make_agent(tmp_path / "b", session_id="sb")
    _run(a, RUNTIME)
    _run(a, RUNTIME)
    _run(b, RUNTIME)
    assert p.tokens[0] == p.tokens[1] != p.tokens[2]
    assert len(p.tokens[0]) == 64
    _tools_root._reset_for_tests()  # a restarted gateway: same key file, same token
    assert _tools_root.token_for("default", "sa") == p.tokens[0]
    with pytest.raises(_tools_root.NoSuchSession):
        _tools_root.tools("f" * 64)


def test_a_turn_in_a_process_without_the_api_serves_its_tools_on_loopback_for_the_turn(
        tmp_path, monkeypatch, _tools_root):
    """A managed worker runs the turn; the API server forwards to it. During the turn the token is
    registered (port + per-process key, 0600) and the loopback server answers only that key; after
    it, the registration is gone."""
    import json
    import stat
    import urllib.error
    import urllib.request
    _tools_root._reset_for_tests(served=False)
    monkeypatch.setattr("agent.agent_runtime_helpers.invoke_tool",
                        lambda agent, name, args, task_id, tool_call_id=None: f"ran {name} {args}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(ep, token, message, key=None):
        req = urllib.request.Request(f"http://127.0.0.1:{ep[0]}/", data=json.dumps(message).encode(), method="POST",
                                     headers={"X-Hermes-Runtime-Token": token, "X-Hermes-Runtime-Key": key or ep[1],
                                              "Content-Type": "application/json"})
        return opener.open(req, timeout=10)

    class InWorker(_Provider):
        def run_turn(self, request, host):
            self.token = host.hermes_tools().token
            self.ep = _tools_root.endpoint(self.token)
            reg = _tools_root._registry_file(self.token)
            self.mode = stat.S_IMODE(reg.stat().st_mode), stat.S_IMODE(reg.parent.stat().st_mode)
            self.forwarded = _tools_root.forward(self.ep, self.token, {
                "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "memory", "arguments": {"n": 1}}})
            try:
                post(self.ep, self.token, {"jsonrpc": "2.0", "id": 1, "method": "ping"}, key="0" * 64)
            except urllib.error.HTTPError as exc:
                self.wrong_key = exc.code
            return RuntimeTurnResult(final_text="ok")
    p = _register(InWorker())
    agent = _make_agent(tmp_path)
    agent.tools = _TOOLS
    assert _run(agent, RUNTIME)["completed"] is True
    assert p.mode == (0o600, 0o700)
    assert p.forwarded["result"] == {"content": [{"type": "text", "text": "ran memory {'n': 1}"}], "isError": False}
    assert p.wrong_key == 403
    assert _tools_root.endpoint(p.token) is None                 # unregistered with the turn
    # A stale registration (the worker died): the call is the turn's end, not a hang.
    _tools_root._register(p.token, 9, "k")
    gone = _tools_root.forward((9, "k"), p.token, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                                   "params": {"name": "memory", "arguments": {}}})
    assert gone["result"]["isError"] is True and _tools_root.endpoint(p.token) is None
    with pytest.raises(_tools_root.NoSuchSession):
        _tools_root.forward((9, "k"), p.token, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})


@pytest.mark.parametrize("token", ["", "x" * 64, "../" + "a" * 61, "A" * 64])
def test_a_registry_lookup_takes_only_a_token_shaped_name(_tools_root, token):
    assert _tools_root.endpoint(token) is None


def test_a_tool_fault_is_the_call_s_error_not_the_turn_s(tmp_path, monkeypatch, _tools_root):
    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr("agent.agent_runtime_helpers.invoke_tool", boom)

    class CallsBack(_Provider):
        def run_turn(self, request, host):
            self.result = _tools_root.call(host.hermes_tools().token, "memory", {})
            return RuntimeTurnResult(final_text="ok")
    p = _register(CallsBack())
    agent = _make_agent(tmp_path)
    agent.tools = _TOOLS
    assert _run(agent, RUNTIME)["completed"] is True
    assert p.result == ("RuntimeError: disk full", True)


def test_images_are_offered_only_to_a_provider_that_accepts_them(tmp_path):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    message = [{"type": "text", "text": "what is this?"}, image]
    plain = _register(_Provider())
    agent = SimpleNamespace(_external_runtime=RUNTIME["external_runtime"], _interrupt_requested=False,
                            session_id="", _session_db=None, platform="cli")
    external_runtime.run_external_runtime_turn(agent, user_message=message, messages=[])
    assert plain.requests[0].user_content == () and plain.requests[0].user_input == "what is this?"
    registry._reset_for_tests()
    sees = _register(_Provider())
    sees.accepts_attachments = True
    external_runtime.run_external_runtime_turn(agent, user_message=message, messages=[])
    external_runtime.run_external_runtime_turn(agent, user_message=[{"type": "text", "text": "hi"}], messages=[])
    assert sees.requests[0].user_content == tuple(message) and sees.requests[1].user_content == ()


def test_prior_history_stops_at_the_current_user_row():
    msgs = [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"},
            {"role": "tool", "content": "t"}, {"role": "assistant", "content": ""}, {"role": "user", "content": "now"}]
    assert external_runtime._prior_history(msgs, 4) == [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}]
    assert len(external_runtime._prior_history(msgs, None)) == 3


# ── the rest of a native turn: context, steers, review, forks ────────────────

def test_a_turn_carries_hermes_s_context_for_the_profile(tmp_path, monkeypatch):
    """Persona, skills index and memory, built by the native prompt's own builders; a builder that
    fails is left out, and so is the default identity (it names Hermes, not the profile's agent)."""
    monkeypatch.setattr("agent.prompt_builder.load_soul_md", lambda ctx, home_override=None: "You are Ada.")
    monkeypatch.setattr("agent.system_prompt._skills_prompt", lambda agent: "## Skills\n- deploy")
    monkeypatch.setattr("agent.system_prompt._memory_parts", lambda agent: ["MEMORY: likes teal", "  "])
    p = _register(_Provider())
    agent = _make_agent(tmp_path)
    _run(agent, RUNTIME)
    assert p.requests[0].context == "You are Ada.\n\n## Skills\n- deploy\n\nMEMORY: likes teal"
    from hermes_cli.default_soul import DEFAULT_SOUL_MD
    monkeypatch.setattr("agent.prompt_builder.load_soul_md", lambda ctx, home_override=None: DEFAULT_SOUL_MD)
    monkeypatch.setattr("agent.system_prompt._skills_prompt", lambda agent: 1 / 0)
    _run(agent, RUNTIME, "again")
    assert p.requests[1].context == "MEMORY: likes teal"     # the seeded SOUL.md says it is Hermes: left out


def test_a_steer_reaches_the_provider_and_an_untaken_one_becomes_the_next_turn(tmp_path):
    class Steered(_Provider):
        def run_turn(self, request, host):
            agent.steer("look at the logs first")
            self.took = host.take_steer()
            self.again = host.take_steer()
            agent.steer("and then the metrics")       # never taken
            return RuntimeTurnResult(final_text="done")
    p = _register(Steered())
    agent = _make_agent(tmp_path)
    result = _run(agent, RUNTIME)
    assert (p.took, p.again) == ("look at the logs first", "")
    assert result["completed"] is True and result["pending_steer"] == "and then the metrics"
    assert _host()[0].take_steer() == ""             # an agent without a steer buffer has none


def test_a_redirect_during_a_runtime_turn_is_a_steer(tmp_path):
    """The TUI and the apps redirect what is typed mid-turn; a runtime turn has no model request to cut
    short, so the text becomes a steer the provider takes, and with no live turn nothing is accepted."""
    import threading
    _register(_Provider())
    agent = _make_agent(tmp_path)
    external_runtime.bind_profile_runtime(agent, RUNTIME)
    agent._execution_thread_id = None
    assert agent.redirect("too late") is False
    agent._execution_thread_id = threading.get_ident()
    assert agent.redirect("use the staging cluster") is True
    assert agent._interrupt_requested is False                  # nothing was cut short
    assert external_runtime._ExternalRuntimeHost(agent, "fake").take_steer() == "use the staging cluster"


def test_background_review_follows_a_runtime_turn_only_where_the_provider_asks(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(AIAgent, "_spawn_background_review", lambda self, **kw: spawned.append(kw))
    monkeypatch.setattr("agent.turn_context.memory_review_due", lambda agent: True)
    plain = _register(_Provider())
    agent = _make_agent(tmp_path)
    _run(agent, RUNTIME)
    assert agent.skip_background_review is True and spawned == []
    plain.background_review = True
    _run(agent, RUNTIME, "second")
    assert agent.skip_background_review is False
    assert len(spawned) == 1 and spawned[0]["review_memory"] is True
    assert [m["role"] for m in spawned[0]["messages_snapshot"]][-2:] == ["user", "assistant"]


def test_review_never_follows_where_the_agent_was_built_without_it():
    _register(_Provider()).background_review = True
    cron = SimpleNamespace(api_mode="chat_completions", compression_enabled=True, skip_background_review=True)
    external_runtime.bind_profile_runtime(cron, RUNTIME)
    assert cron.skip_background_review is True
    live = SimpleNamespace(api_mode="chat_completions", compression_enabled=True, skip_background_review=False)
    external_runtime.bind_profile_runtime(live, RUNTIME)
    assert live.skip_background_review is False


def test_a_detached_fork_answers_on_the_profile_s_own_model():
    """The review fork and /btw share the parent's session; on a runtime profile they must run on its
    model, never take a turn on the external agent, whose session is the parent's."""
    fork = SimpleNamespace(api_mode="chat_completions", compression_enabled=True, skip_background_review=True,
                           _persist_disabled=True)
    assert external_runtime.bind_profile_runtime(fork, RUNTIME) is None
    assert not external_runtime.is_runtime_bound(fork) and fork.api_mode == "chat_completions"
    parent = SimpleNamespace(api_mode="chat_completions", compression_enabled=True, skip_background_review=False)
    external_runtime.bind_profile_runtime(parent, RUNTIME)
    assert parent.api_mode == "external_runtime"
    assert external_runtime.model_api_mode(parent) == "chat_completions"


def test_the_main_runtime_reports_the_model_s_api_mode_while_bound(tmp_path):
    _register(_Provider())
    agent = _make_agent(tmp_path)
    native = agent._current_main_runtime()["api_mode"]
    external_runtime.bind_profile_runtime(agent, RUNTIME)
    assert agent.api_mode == "external_runtime"
    assert agent._current_main_runtime()["api_mode"] == native

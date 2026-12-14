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
  the canonical Bot Chat.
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


@pytest.mark.parametrize("content,expect", [
    ("plain", "plain"),
    ([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}, {"type": "input_text", "text": "b"}], "a\nb"),
    (None, ""),
])
def test_user_input_text(content, expect):
    assert external_runtime._text_of(content) == expect


def test_prior_history_stops_at_the_current_user_row():
    msgs = [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"},
            {"role": "tool", "content": "t"}, {"role": "assistant", "content": ""}, {"role": "user", "content": "now"}]
    assert external_runtime._prior_history(msgs, 4) == [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}]
    assert len(external_runtime._prior_history(msgs, None)) == 3

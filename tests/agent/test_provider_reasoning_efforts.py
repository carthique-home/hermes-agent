"""Provider-wide ``reasoning_efforts``: one endpoint's effort vocabulary for every model it serves.

A vLLM endpoint serving a base model and per-user LoRA adapters (``Qwen/Qwen4-35B-A3B`` and
``Qwen/Qwen4-35B-A3B:<user>``) cannot list each adapter id in config ahead of time, yet the chat
template — and so the accepted levels — is the base model's. ``providers.<name>.reasoning_efforts``
declares it once; a model's own ``models.<model>.reasoning_efforts`` still wins.

Contract under test (behavior only):
  (a) a provider-wide list applies to a model the entry does not list, on the wire;
  (b) a per-model list wins over the provider-wide one;
  (c) the normalizer keeps the key (no "unknown config keys" warning, survives the legacy shape);
  (d) no declaration anywhere → ``medium`` continues to go out (non-regression).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from agent.transports.chat_completions import ChatCompletionsTransport
from providers import get_provider_profile

BASE_URL = "http://127.0.0.1:29590/v1"
ADAPTER = "Qwen/Qwen4-35B-A3B:alice"
PROFILE = "custom:vantage"


def _write(body: str) -> None:
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("providers:\n  vantage:\n" f"    base_url: {BASE_URL}\n" + body)


def _wired(model: str, reasoning_config=None) -> str | None:
    profile = get_provider_profile(PROFILE)
    config = profile.default_reasoning_config(model) if reasoning_config is None else reasoning_config
    kwargs = ChatCompletionsTransport().build_kwargs(
        model, [{"role": "user", "content": "hi"}], tools=None, provider_profile=profile,
        reasoning_config=config, base_url=BASE_URL)
    return kwargs.get("reasoning_effort")


PROVIDER_WIDE = "    reasoning_efforts: [low, high, xhigh]\n"


def test_provider_wide_levels_cover_a_model_the_entry_does_not_list():
    _write(PROVIDER_WIDE + "    models: [Qwen/Qwen4-35B-A3B]\n")
    assert _wired(ADAPTER) == "low"  # the unset default medium, clamped: never the 400-producing level
    assert _wired(ADAPTER, {"enabled": True, "effort": "medium"}) == "low"
    assert _wired(ADAPTER, {"enabled": True, "effort": "max"}) == "xhigh"
    assert _wired(ADAPTER, {"enabled": False, "effort": "none"}) == "none"  # thinking off stays off


def test_the_deployed_shape_clamps_on_every_route_hermes_builds():
    """vantage-hermes /etc/hermes: the provider named by ``model.provider``, its ``models`` a list, the
    levels endpoint-wide. Found live: every request went out with ``medium`` and was refused (400)
    before the reactive clamp retried — the declaring-entries filter dropped an entry whose only
    declaration was endpoint-wide."""
    from agent.reasoning_effort import declared_reasoning_efforts, effort_declaring_entries

    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        f"model:\n  provider: vantage\n  default: {ADAPTER}\n"
        f"providers:\n  vantage:\n    base_url: {BASE_URL}\n" + PROVIDER_WIDE + f"    models: [{ADAPTER}]\n")
    assert len(effort_declaring_entries("custom", BASE_URL)) == 1
    assert declared_reasoning_efforts("custom", ADAPTER, BASE_URL) == ("low", "high", "xhigh")
    for name in ("custom", "vantage", PROFILE):
        profile = get_provider_profile(name)
        kwargs = ChatCompletionsTransport().build_kwargs(
            ADAPTER, [{"role": "user", "content": "hi"}], tools=None, provider_profile=profile,
            reasoning_config={"enabled": True, "effort": "medium"}, base_url=BASE_URL)
        assert kwargs.get("reasoning_effort") == "low", name


def test_provider_wide_levels_with_no_models_list_at_all():
    _write(PROVIDER_WIDE)
    assert _wired(ADAPTER, {"enabled": True, "effort": "minimal"}) == "low"


def test_a_models_own_levels_win():
    _write(PROVIDER_WIDE + f"    models:\n      {ADAPTER}:\n        reasoning_efforts: [medium, high]\n")
    assert _wired(ADAPTER, {"enabled": True, "effort": "medium"}) == "medium"
    assert _wired("Qwen/Qwen4-35B-A3B:bob", {"enabled": True, "effort": "medium"}) == "low"


def test_typos_and_internal_levels_in_the_provider_list_never_reach_the_wire():
    _write("    reasoning_efforts: [hgih, ultra, high]\n")
    assert _wired(ADAPTER, {"enabled": True, "effort": "ultra"}) == "high"


def test_no_declaration_keeps_the_medium_default():
    _write("    context_length: 262144\n")
    assert _wired(ADAPTER) == "medium"


def test_the_normalizer_keeps_the_key_without_warning(caplog):
    from hermes_cli.config_providers import (_custom_provider_entry_to_provider_config,
                                             _normalize_custom_provider_entry)
    entry = {"base_url": BASE_URL, "reasoning_efforts": ["low", "high"]}
    with caplog.at_level(logging.WARNING):
        normalized = _normalize_custom_provider_entry(entry, provider_key="vantage-test-unique")
    assert normalized["reasoning_efforts"] == ["low", "high"]
    assert not [r for r in caplog.records if "unknown config keys" in r.getMessage()]
    assert _custom_provider_entry_to_provider_config(entry, provider_key="v")["reasoning_efforts"] == ["low", "high"]
    assert "reasoning_efforts" not in _normalize_custom_provider_entry(
        {"base_url": BASE_URL, "reasoning_efforts": "low"}, provider_key="v")  # not a list: ignored

"""A bundled platform plugin that declares hooks loads at discovery; one without stays deferred.

Bundled ``kind: platform`` plugins are deferred until their platform starts (heavy SDKs). A platform
plugin's lifecycle hooks (``provides_hooks``) serve every turn of the home, though — the mobile
connector's reply push hangs on ``post_llm_call``/``on_session_end`` — and a deferred plugin never runs
``register()``, so in a home that never starts its platform (a profile's Bot, multiplexed in one gateway)
its hooks were silently absent.
"""

from __future__ import annotations

from hermes_cli.plugins_discovery import gate_manifest
from hermes_cli.plugins_manifest import PluginManifest


def _platform(name: str, **kw) -> PluginManifest:
    return PluginManifest(name=name, source="bundled", kind="platform", path=f"/plugins/{name}", key=name, **kw)


def test_a_hooking_platform_loads_now_and_a_plain_one_is_deferred():
    hooking = _platform("hermes-mobile-app-connector", provides_hooks=["post_llm_call", "on_session_end"])
    plain = _platform("telegram")
    assert gate_manifest(hooking, set(), None).action == "load_now"
    assert gate_manifest(plain, set(), None).action == "defer"


def test_a_disabled_hooking_platform_still_does_not_load():
    hooking = _platform("hermes-mobile-app-connector", provides_hooks=["post_llm_call"])
    gate = gate_manifest(hooking, {"hermes-mobile-app-connector"}, None)
    assert gate.action == "placeholder" and gate.error == "disabled via config"

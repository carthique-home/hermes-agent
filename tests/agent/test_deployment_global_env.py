"""``HERMES_GLOBAL_ENV_PREFIXES``: a deployment's own process-global env prefixes.

Under multiplexing a served profile's ``${VAR}`` reads only that profile's secrets (#84079), so a
managed scope's references to the deployment's non-secret settings (a model id, an endpoint the
launch wrapper resolves at start) stayed literal in every profile but the launch one: a profile's
turn went out with ``model=${VANTAGE_HERMES_MODEL}``. The launch environment can now name prefixes
that every profile reads from the process environment. It is a launch-only key: no user-writable
layer (a ``.env``, a secret source, the ``.env`` writers) can set it, so a profile cannot widen it
into reading another profile's secrets.
"""
import os

import pytest

import hermes_constants
from agent import secret_scope as ss
from hermes_cli import profile_env


@pytest.fixture(autouse=True)
def _reset():
    ss.set_multiplex_active(False)
    profile_env._deployment_global_prefixes.cache_clear()
    yield
    ss.set_multiplex_active(False)


def _in_profile_scope(name):
    """``get_secret(name)`` as a multiplexed profile's turn reads it (its own empty scope)."""
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({})
    try:
        return ss.get_secret(name)
    finally:
        ss.reset_secret_scope(token)


def test_a_named_prefix_reads_the_launch_environment_in_every_profile(monkeypatch):
    monkeypatch.setenv("VANTAGE_HERMES_MODEL", "Qwen/Qwen4-35B-A3B:alice")
    monkeypatch.setenv("HERMES_GLOBAL_ENV_PREFIXES", "VANTAGE_")
    assert _in_profile_scope("VANTAGE_HERMES_MODEL") == "Qwen/Qwen4-35B-A3B:alice"


def test_unnamed_it_stays_a_profile_secret_as_before(monkeypatch):
    monkeypatch.setenv("VANTAGE_HERMES_MODEL", "Qwen/Qwen4-35B-A3B:alice")
    monkeypatch.delenv("HERMES_GLOBAL_ENV_PREFIXES", raising=False)
    assert _in_profile_scope("VANTAGE_HERMES_MODEL") is None


def test_several_prefixes_and_spacing(monkeypatch):
    monkeypatch.setenv("HERMES_GLOBAL_ENV_PREFIXES", " ACME_ ,VANTAGE_")
    assert profile_env.is_global_env("ACME_REGION") and profile_env.is_global_env("VANTAGE_X")
    assert not profile_env.is_global_env("ACMEX_REGION")


@pytest.mark.parametrize("raw", ["", ",", "A_", "AB_", "vantage_", "VANTAGE", "*", "V*_", "_", "VANTAGE_X Y_"])
def test_a_malformed_prefix_makes_nothing_global(monkeypatch, raw):
    """An upper-case word of 3+ characters and ``_`` only: never every name, never a stray family."""
    monkeypatch.setenv("HERMES_GLOBAL_ENV_PREFIXES", raw)
    for name in ("OPENAI_API_KEY", "A_SECRET", "AB_TOKEN", "VANTAGE_HERMES_MODEL", "vantage_x"):
        assert not profile_env.is_global_env(name), (raw, name)


def test_a_named_prefix_never_reaches_a_secret_it_does_not_name(monkeypatch):
    monkeypatch.setenv("HERMES_GLOBAL_ENV_PREFIXES", "VANTAGE_")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-launch-profile")
    assert _in_profile_scope("OPENAI_API_KEY") is None
    assert not profile_env.is_global_env("API_SERVER_KEY")


@pytest.mark.parametrize("name", ["HERMES_GLOBAL_ENV_PREFIXES", "hermes_global_env_prefixes"])
def test_it_is_launch_only(name):
    assert hermes_constants.is_launch_only_env_key(name)


def test_a_user_env_file_cannot_set_it(tmp_path, monkeypatch):
    from hermes_cli.env_loader import load_hermes_dotenv
    home = tmp_path / "hermes"
    home.mkdir()
    (home / ".env").write_text("HERMES_GLOBAL_ENV_PREFIXES=OPENAI_\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_GLOBAL_ENV_PREFIXES", raising=False)
    load_hermes_dotenv(hermes_home=home)
    assert "HERMES_GLOBAL_ENV_PREFIXES" not in os.environ
    assert not profile_env.is_global_env("OPENAI_API_KEY")

"""A relay delivery refused because the gateway was still starting is admitted once it serves.

Found live: the relay connects while the gateway still reserves its profiles and builds their
authorities, and the connector replays its buffer at once; admitted then, a Slack DM was refused
``profile_mismatch`` — permanent, so ACKed and lost, with no answer and no error to the person.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from gateway.relay import inbound_admission
from persistence.core.errors import AuthorityRefusal

pytestmark = pytest.mark.asyncio


def _event():
    return SimpleNamespace(source=SimpleNamespace(platform=SimpleNamespace(value="slack"), chat_id="D1"))


def _admission(monkeypatch, runner, *, reason="profile_mismatch"):
    """admit_producer refusing *reason* while *runner* does not serve, admitting once it does."""
    calls = []

    async def admit_producer(adapter, event):
        calls.append(getattr(runner, "_running", None))
        if not getattr(runner, "_running", True):
            raise AuthorityRefusal(reason)
        return object()
    monkeypatch.setattr("gateway.platforms.webhook_ingress.admit_producer", admit_producer)
    return calls


async def test_a_delivery_refused_during_startup_is_admitted_once_the_gateway_serves(monkeypatch, caplog):
    runner = SimpleNamespace(_running=False, _draining=False)
    calls = _admission(monkeypatch, runner)

    async def finish_starting():
        await asyncio.sleep(0.6)
        runner._running = True
    starting = asyncio.create_task(finish_starting())
    with caplog.at_level(logging.INFO, logger="gateway.relay.adapter"):
        await inbound_admission._admit(SimpleNamespace(), runner, _event())
    await starting
    assert calls == [False, True]                          # refused, waited, admitted
    assert "admitting it again" in caplog.text and "not replayed" not in caplog.text


@pytest.mark.parametrize("runner", [SimpleNamespace(_running=True, _draining=False),
                                    SimpleNamespace(_running=False, _draining=True)])
async def test_a_refusal_from_a_serving_or_stopping_gateway_is_final_at_once(monkeypatch, caplog, runner):
    async def refuse(adapter, event):
        raise AuthorityRefusal("profile_mismatch")
    monkeypatch.setattr("gateway.platforms.webhook_ingress.admit_producer", refuse)
    with caplog.at_level(logging.WARNING, logger="gateway.relay.adapter"):
        assert await asyncio.wait_for(inbound_admission._admit(SimpleNamespace(), runner, _event()), 1) is None
    assert "refused (profile_mismatch)" in caplog.text and "not replayed" in caplog.text


async def test_other_permanent_refusals_during_startup_are_not_waited_on(monkeypatch, caplog):
    runner = SimpleNamespace(_running=False, _draining=False)
    calls = _admission(monkeypatch, runner, reason="permission_denied")
    with caplog.at_level(logging.WARNING, logger="gateway.relay.adapter"):
        await asyncio.wait_for(inbound_admission._admit(SimpleNamespace(), runner, _event()), 1)
    assert calls == [False]
    assert "refused (permission_denied)" in caplog.text


async def test_a_gateway_that_never_serves_does_not_hold_the_delivery_forever(monkeypatch, caplog):
    monkeypatch.setattr(inbound_admission, "STARTUP_WAIT_S", 0.3)
    runner = SimpleNamespace(_running=False, _draining=False)
    calls = _admission(monkeypatch, runner)
    with caplog.at_level(logging.WARNING, logger="gateway.relay.adapter"):
        await asyncio.wait_for(inbound_admission._admit(SimpleNamespace(), runner, _event()), 2)
    assert calls == [False]
    assert "not replayed" in caplog.text


async def test_a_runner_without_lifecycle_flags_is_taken_as_serving(monkeypatch):
    assert await inbound_admission._served_after_waiting(SimpleNamespace()) is False

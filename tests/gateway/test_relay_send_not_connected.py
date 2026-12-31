"""A reply sent while the relay socket is down is sent again as it was, never as the plain-text fallback.

Found live: the connector restarted for a deploy at the moment a reply went out; the transport refused
the send before writing anything ("relay transport not connected"), the refusal did not read as
retryable, and the reply reached Slack as "(Response formatting failed, plain text:)". A send that
wrote nothing is safe to repeat; one that still cannot go out stays a failed ledger row for the
relay's reconnect replay. A refusal because THIS gateway is closing is not waited on.
"""
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor
from gateway.relay.obligation_replay import RELAY_NOT_CONNECTED
from gateway.relay.ws_transport import WebSocketRelayTransport

CHAT = "D0001"
FALLBACK_MARK = "Response formatting failed"


def _adapter(monkeypatch, results):
    transport = WebSocketRelayTransport("wss://connector.example/relay", "slack", "bot")
    send = AsyncMock(side_effect=list(results))
    monkeypatch.setattr(transport, "send_outbound", send)
    adapter = RelayAdapter(PlatformConfig(enabled=True), CapabilityDescriptor(
        contract_version=CONTRACT_VERSION, platform="slack", label="Slack", max_message_length=4000,
        supports_draft_streaming=False, supports_edit=True, supports_threads=True,
        markdown_dialect="slack", len_unit="chars", supported_ops=("send",),
    ), transport=transport)
    monkeypatch.setattr("gateway.platforms.base.asyncio.sleep", AsyncMock())    # no real backoff
    return adapter, send


def _texts(send):
    return [call.args[0].get("content") or "" for call in send.await_args_list]


@pytest.mark.asyncio
async def test_a_send_refused_for_no_socket_is_sent_again_as_it_was(monkeypatch):
    adapter, send = _adapter(monkeypatch, [
        {"success": False, "error": RELAY_NOT_CONNECTED},
        {"success": True, "message_id": "m1"},
    ])
    result = await adapter._send_with_retry(CHAT, "*It's Wednesday*, sunrise 7:21 am.")
    assert result.success and result.message_id == "m1"
    texts = _texts(send)
    assert len(texts) == 2
    assert not any(FALLBACK_MARK in t for t in texts)
    assert texts[0] == texts[1]                                   # the same reply, formatting and all


@pytest.mark.asyncio
async def test_still_no_socket_after_the_retries_is_a_failure_for_the_replay_not_a_fallback(monkeypatch):
    adapter, send = _adapter(monkeypatch, [{"success": False, "error": RELAY_NOT_CONNECTED}] * 4)
    result = await adapter._send_with_retry(CHAT, "the answer")
    assert not result.success and result.error == RELAY_NOT_CONNECTED   # a failed ledger row: replayed on reconnect
    assert not any(FALLBACK_MARK in t for t in _texts(send))


@pytest.mark.asyncio
async def test_this_gateway_closing_is_not_waited_on(monkeypatch):
    adapter, send = _adapter(monkeypatch, [
        {"success": False, "error": "relay transport closed"},
        {"success": False, "error": "relay transport closed"},
    ])
    await adapter._send_with_retry(CHAT, "bye")
    assert send.await_count <= 2                                  # no backoff loop during a stop
    assert not adapter._is_retryable_error("relay transport closed")
    assert adapter._is_retryable_error(RELAY_NOT_CONNECTED)
    assert adapter._is_retryable_error("ConnectionResetError: peer")   # the base patterns still hold

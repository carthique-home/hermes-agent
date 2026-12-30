"""A phone app message whose turn was lost in a crash settles like a chat message, told through its transcript.

The phone (``surface_v1.client.kind: mobile``) offers no Retry / Discard beside a lost turn, so a paused
``unknown`` row blocked the person's chat until someone ran /discard: live, a Bot Chat sat a day behind one.
It is never re-run (its effects are unknown); its transcript says so, and the queue behind it runs. A
Desktop/TUI message lost in the same execution still needs a person's decision, so that execution pauses.
Real runner, authority and SQLite through the production boot path, as test_lost_chat_turn_settles.
"""
import asyncio

import pytest

from tests.gateway.test_lost_chat_turn_settles import _crashed_chat, _notices_sent

PHONE = {'client': {'kind': 'mobile', 'name': 'hermes-mobile-ios', 'version': '1.0.1'}}


async def _lose_a_phone_message(booted_dead, ref, *, with_viewer=False):
    """Submit a phone message (and optionally a Desktop viewer's) and claim it as running when the owner died."""
    from gateway.session_contract import SessionActor, Submission
    phone = SessionActor('phone', booted_dead.profile_id, frozenset({'session:submit'}), 'owner')
    await booted_dead.submit(phone, Submission(request_id='phone 1', ref=ref, intent='queue',
                                               payload={'text': 'what changed today?', 'client': PHONE['client']}))
    batch = ()
    if with_viewer:
        viewer = SessionActor('desktop-viewer', booted_dead.profile_id, frozenset({'session:submit'}), 'viewer')
        await booted_dead.submit(viewer, Submission(request_id='viewer 1', ref=ref, intent='queue',
                                                    payload={'text': 'and tomorrow?'}))
    rows = booted_dead.persistence.admissions.list(session_id=ref.session_id)
    head = next(r for r in rows if r.request_id == 'phone 1')
    if with_viewer:
        batch = tuple(r.admission_id for r in rows if r.request_id == 'viewer 1')
    return booted_dead.persistence.admissions.claim(
        epoch=booted_dead.epoch, session_id=ref.session_id, head=head.admission_id, batch=batch)


@pytest.mark.asyncio
async def test_a_lost_phone_message_settles_with_a_transcript_notice_and_the_chat_goes_on(tmp_path, monkeypatch):
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from gateway.session_unattended_unknown import is_mobile_turn, settle_unattended_unknown
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        booted._schedule = lambda ref: None
        await recover_profile_native_sessions(runner, booted)     # the chat's own lost turn settles first
        await _notices_sent(booted)
        sent.clear()
        ref = rows['42'].follower.ref
        repo = booted.persistence.admissions
        ran = repo.claim(epoch=booted.epoch, session_id=ref.session_id)  # the follower ran and finished…
        repo.settle(epoch=booted.epoch, admission_id=ran.admission_id, generation=ran.generation, outcome='completed')
        lost = await _lose_a_phone_message(booted, ref)            # …then a phone message was running
        repo.mark_unknown(epoch=booted.epoch, admission_id=lost.admission_id, generation=lost.generation)
        record = repo.get(admission_id=lost.admission_id)
        assert record.status == 'unknown'
        from gateway.session_authority import admission_row
        assert is_mobile_turn(admission_row(record))

        assert await settle_unattended_unknown(booted, ref), 'a lost phone message must not pause the chat'
        await _notices_sent(booted)
        settled = repo.get(admission_id=lost.admission_id)
        assert (settled.status, settled.outcome) == ('terminal', 'interrupted')
        assert sent == [], 'no adapter speaks to the phone: the transcript carries the notice'
        assert not any(r.status == 'unknown' for r in repo.list(session_id=ref.session_id))


@pytest.mark.asyncio
async def test_a_phone_message_lost_with_a_desktop_message_still_pauses(tmp_path, monkeypatch):
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_unattended_unknown import settle_unattended_unknown
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        booted._schedule = lambda ref: None
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        ref = rows['42'].follower.ref
        repo = booted.persistence.admissions
        ran = repo.claim(epoch=booted.epoch, session_id=ref.session_id)
        repo.settle(epoch=booted.epoch, admission_id=ran.admission_id, generation=ran.generation, outcome='completed')
        lost = await _lose_a_phone_message(booted, ref, with_viewer=True)
        repo.mark_unknown(epoch=booted.epoch, admission_id=lost.admission_id, generation=lost.generation)
        assert not await settle_unattended_unknown(booted, ref)
        assert repo.get(admission_id=lost.admission_id).status == 'unknown', 'a viewer decides: Retry / Discard'


def test_only_a_phone_client_is_a_phone_turn():
    from gateway.session_unattended_unknown import is_mobile_turn
    assert is_mobile_turn({'payload': {'surface_v1': PHONE}})
    for row in ({'payload': {'surface_v1': {'client': {'kind': 'desktop'}}}},
                {'payload': {'text': 'x'}},
                {'payload': {'surface_v1': {'client': 'mobile'}}},
                {'payload': {'surface_v1': PHONE}, 'request_id': 'hosted:task,1'}):
        assert not is_mobile_turn(row), row

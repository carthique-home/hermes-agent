"""OAuth callbacks that already signed someone in, remembered briefly.

A sign-in can reach ``/auth/callback`` twice with the same ``code`` and ``state``: the Android
app's custom tab opens the callback a second time a moment after the first (#147738). Providers
accept an authorization code once, so redeeming it again fails with ``invalid_grant``, and that
error was what the visible tab showed although the sign-in had worked. ``routes.auth_callback``
records each completed ``state`` here (the random value it minted into its own PKCE cookie, checked
against the query first) and answers a repeat without redeeming the code again. The repeat is
recognised by ``state`` alone: the first callback's response already deleted the PKCE cookie, so a
browser that honours that sends none. Only digests of ``state``, the browser sign-in's landing
path and the native sign-in's redirect to the app are kept, for :data:`TTL_SECONDS`; nothing here
grants a session. The redirect carries the app's one-time code, which stays as harmless as it is
in ``native_flow``'s own store: single use, bound to the app's PKCE verifier, gone with its TTL.

A repeat can also arrive INSTEAD of the browser following the first answer: the iOS app's sign-in
sheet loads the callback again within seconds, the first answer's hop to the app's loopback is
lost, and the app never sees its code (#147738: ``native_code_issued`` and then nothing). So while
that code is unredeemed the repeat sends the same redirect again — never a new code — and only
once it is redeemed or expired does the repeat get the "return to the app" page.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

#: How long a completed callback is recognised; a duplicate tab arrives within about a second.
TTL_SECONDS = 120.0
_MAX_ENTRIES = 1024


@dataclass(frozen=True)
class CompletedSignIn:
    """What a repeat of a completed callback needs: whether the sign-in was native (the app
    holds it) and, for a browser sign-in, the landing URL its first callback redirected to; for a
    native one, the loopback redirect (with the app's one-time code) it answered with."""
    native: bool
    landing: str = ""
    app_redirect: str = ""


_lock = threading.Lock()
#: digest of the PKCE ``state`` -> (expiry on the monotonic clock, the completed sign-in)
_completed: OrderedDict[bytes, tuple[float, CompletedSignIn]] = OrderedDict()


def _digest(state: str) -> bytes:
    return hashlib.sha256(state.encode()).digest()


def record(state: str, sign_in: CompletedSignIn) -> None:
    """Remember that the callback carrying *state* completed *sign_in*."""
    now = time.monotonic()
    with _lock:
        _completed[_digest(state)] = (now + TTL_SECONDS, sign_in)
        _completed.move_to_end(_digest(state))
        while _completed and (len(_completed) > _MAX_ENTRIES or next(iter(_completed.values()))[0] <= now):
            _completed.popitem(last=False)


def completed(state: str) -> Optional[CompletedSignIn]:
    """The sign-in the callback carrying *state* completed, or ``None`` when none did within
    :data:`TTL_SECONDS`."""
    with _lock:
        entry = _completed.get(_digest(state))
    if entry is None or entry[0] <= time.monotonic():
        return None
    return entry[1]

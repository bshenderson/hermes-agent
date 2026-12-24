"""Native owner decisions for the local managed source-adoption controller."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid

from gateway.owner_identity import host_owner_subject
from persistence.core.errors import AuthorityRefusal

KEY_PREFIX = "gateway.rollout_decision.v1:"
_OFFER = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*)-([0-9a-f]{32})")
_HEX32 = re.compile(r"[0-9a-f]{32}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_CHALLENGE = re.compile(r"[A-Za-z0-9_-]{32}")


def _refuse(reason="permission_denied"):
    raise AuthorityRefusal(reason)


def _private(path, kind):
    info = path.lstat()
    return kind(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077


def _offer(home, name, base, target, challenge, origin):
    match = _OFFER.fullmatch(name)
    root = home / ".local/state/homelab/operator-source-adoptions"
    directory = root / name
    path = directory / "receipt.json"
    try:
        if not (_private(root, stat.S_ISDIR) and _private(directory, stat.S_ISDIR)
                and _private(path, stat.S_ISREG)):
            _refuse()
        with path.open(encoding="utf-8") as stream:
            offer = json.load(stream)
    except (OSError, ValueError):
        _refuse()
    now = time.time()
    if not (isinstance(offer, dict) and offer.get("approval_mode") == "native-rollout-v1"
            and offer.get("phase") in ("prepared", "approved") and offer.get("pair") == match[1]
            and offer.get("attempt") == match[2] and offer.get("origin") == origin
            and offer.get("base") == base and offer.get("target") == target
            and isinstance(offer.get("product_pins"), dict)
            and isinstance(offer.get("created"), (int, float))
            and isinstance(offer.get("expires"), (int, float))):
        _refuse()
    if not offer["created"] <= now < offer["expires"] or offer["expires"] - offer["created"] > 600:
        _refuse("stale_generation")
    expected = offer.get("challenge_sha256")
    if not isinstance(expected, str) or not hmac.compare_digest(expected, hashlib.sha256(challenge.encode()).hexdigest()):
        _refuse()
    return {key: offer[key] for key in ("attempt", "pair", "origin", "base", "target",
                                       "created", "expires", "product_pins", "challenge_sha256")}


def _decision(meta, key, binding, action, request_id, *, epoch, instance):
    raw = meta.get(key)
    previous = json.loads(raw) if raw else None
    if previous is not None:
        if previous.get("binding") != binding or previous.get("epoch") != epoch or previous.get("instance") != instance:
            _refuse("stale_generation")
        if previous.get(action + "_request") == request_id:
            return previous
        if action == "approve" or previous.get("release_request") is not None or previous.get("approve_request") == request_id:
            _refuse("admission_conflict")
    elif action == "release":
        _refuse("not_found")

    def encode(sequence):
        now = time.time()
        if not binding["created"] <= now < binding["expires"]:
            _refuse("stale_generation")
        if previous is None:
            value = {"binding": binding, "epoch": epoch, "instance": instance, "decision_id": uuid.uuid4().hex,
                     "approve_request": request_id, "accepted_at": now, "sequence": sequence}
        else:
            # Conservative: require a quiet Gateway between the decision and its release.
            if sequence != previous["sequence"]:
                _refuse("admission_conflict")
            value = {**previous, "release_request": request_id, "released_at": now}
        return json.dumps(value, separators=(",", ":"), sort_keys=True)

    if not meta.set_at_admission_boundary(key, encode, expected=raw, create_only=raw is None):
        _refuse("admission_conflict")
    return json.loads(meta.get(key))


async def respond(connection, ref, params):
    """Do not enqueue a model prompt. Persist the decision before acknowledging it."""
    if os.name != "posix":
        _refuse()
    home = Path.home().resolve()
    authority = connection.authority
    actor = connection.actor
    if (not connection.native_owner or connection._operator is not True
            or connection._identity.get("relayed_login") is True
            or actor.subject != host_owner_subject()
            or actor.profile_id != str((home / ".hermes").resolve())):
        _refuse()
    # Profile and conversation are minted by the authenticated native Gateway connection.
    name, base, target, challenge, request_id, action = (
        params[key] for key in ("offer", "base", "target", "challenge", "request_id", "action"))
    if (not all(isinstance(x, str) for x in (name, base, target, challenge, request_id))
            or len(name) > 96 or not _OFFER.fullmatch(name) or not _HEX40.fullmatch(base)
            or not _HEX40.fullmatch(target) or not _CHALLENGE.fullmatch(challenge)
            or not _HEX32.fullmatch(request_id) or action not in ("approve", "release")):
        _refuse("invalid_params")
    binding = await asyncio.to_thread(_offer, home, name, base, target, challenge, ref.session_id)
    binding.update(principal=actor.subject, profile=actor.profile_id)
    authority.authorize(actor, ref, "session:read")
    key = KEY_PREFIX + binding["attempt"]
    meta = authority.persistence.state_meta
    current = await asyncio.to_thread(meta.get, key)
    existing = json.loads(current) if current else {}
    retry = existing.get(action + "_request") == request_id

    if not retry:
        subscription = connection.subscriptions.get(ref.session_id)
        live = authority.sessions.get(ref.session_id)
        if (not subscription or live is None or set(live.subscribers) != {subscription}):
            _refuse()
        # Do not detach on incorrect credentials, wrong identity or an unapproved release.
        if action == "release":
            if not (existing.get("binding") == binding and existing.get("epoch") == authority.epoch
                    and existing.get("instance") == authority.instance_id
                    and existing.get("release_request") is None and existing.get("approve_request") != request_id):
                _refuse()
            result = await connection.detach(ref, {"session_id": ref.session_id, "subscription_id": subscription})
            if not result["detached"] or live.subscribers:
                _refuse()

    decision = await asyncio.to_thread(_decision, meta, key, binding, action, request_id,
                                       epoch=authority.epoch, instance=authority.instance_id)
    return {"decision_id": decision["decision_id"], "state": "released" if "released_at" in decision else "approved"}

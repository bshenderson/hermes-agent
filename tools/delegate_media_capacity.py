"""Opt-in Media child capacity checks against the local admission owner."""
import http.client
import json
import errno
from contextlib import ExitStack
import re
import os
import socket
from urllib.parse import urlencode

_LIMITS = {"media-default": 1, "qwen38-27b-nvfp4-256k": 2}


def _observe(model):
    limit = _LIMITS.get(model)
    if limit is None:
        return 0, ""
    connection = http.client.HTTPConnection("127.0.0.1", 8090, timeout=2)
    try:
        connection.request("GET", "/routing/media-child-capacity?" + urlencode({"model": model}))
        reply = connection.getresponse()
        if reply.status != 200:
            return 0, ""
        payload = json.loads(reply.read(4097))
        if not isinstance(payload, dict):
            return 0, ""
        capacity, free = payload.get("capacity"), payload.get("free")
        if (payload.get("schema") == "homelab.media-child-capacity.v2" and payload.get("model") == model
                and isinstance(payload.get("observation"), str)
                and re.fullmatch(r"[0-9a-f]{24}", payload["observation"])
                and type(free) is int and type(capacity) is int and 0 <= free <= capacity <= limit):
            return free, payload["observation"]
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        connection.close()
    return 0, ""


def free_slots(model):
    return _observe(model)[0]


def _bind_position(namespace, count):
    for index in range(count):
        slot = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            slot.bind(f"\0hermes-media-child.{os.getuid()}.{namespace}.{index}")
            return slot
        except OSError as exc:
            slot.close()
            if exc.errno != errno.EADDRINUSE:
                break
    return None


def acquire_slot(model):
    free, observation = _observe(model)
    if not free:
        return None
    # Claim both a place among callers that saw this same available capacity
    # and a place in the lifetime limit across all observations.
    with ExitStack() as claims:
        observed = _bind_position(f"{model}.{observation}", free)
        if observed is None:
            return None
        claims.enter_context(observed)
        lifetime = _bind_position(model, _LIMITS[model])
        if lifetime is None:
            return None
        claims.enter_context(lifetime)
        return claims.pop_all()

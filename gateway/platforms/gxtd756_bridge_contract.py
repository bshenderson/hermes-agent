"""Closed GXTD-756 proof contract shared by the owner Action, router and gateway."""
import hashlib
import hmac
import json
import os
import re
import stat
import urllib.request

PATH = "/v1/media/krea2-bridge/proof"
OPERATION = "gxtd803-switch-krea2-20261209t0100z-a1"
MODE = "proof-only"
LIMIT = 8192
TTL = 60
MAC_HEADER = "X-GXTD756-Proof"
HEX = re.compile(r"[0-9a-f]{64}\Z")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
ORIGIN = {"subject", "chat", "user_message", "assistant_message", "input_sha256"}
REQUEST = {"operation", "mode", "intent", "request_id", "issued_at", "origin", "identity"}
IDENTITY = {"name", "email", "role", "groups"}


class Refusal(ValueError):
    """Expected refusal. Expose only a fixed status to the client."""


def enable_subject():
    subject = os.getenv("GXTD756_BRIDGE_SUBJECT", "")
    if os.getenv("GXTD756_BRIDGE_MODE") != MODE or not 0 < len(subject) <= 128:
        raise Refusal("bridge closed")
    return subject


def read_secret(variable):
    path = os.getenv(variable, "")
    if not os.path.isabs(path):
        raise Refusal("proof credential unavailable")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.geteuid())
                or info.st_mode & 0o077 or not 32 <= info.st_size <= 256):
            raise Refusal("proof credential unavailable")
        value = stream.read(257).strip()
    if not re.fullmatch(rb"[A-Za-z0-9_-]{32,128}", value):
        raise Refusal("proof credential unavailable")
    return value


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def mac(key, edge, data):
    return hmac.new(key, ("GXTD-756/" + edge + "\n").encode("ascii") + data, hashlib.sha256).hexdigest()


def authenticated(data, signature, key, edge):
    if (not 0 < len(data) <= LIMIT or not isinstance(signature, str) or not HEX.fullmatch(signature)
            or not hmac.compare_digest(signature, mac(key, edge, data))):
        raise Refusal("proof refused")
    value = json.loads(data)
    if not isinstance(value, dict) or encode(value) != data:
        raise Refusal("proof refused")
    return value


def validate(value, subject, now):
    if (set(value) != REQUEST or value["operation"] != OPERATION or value["mode"] != MODE
            or value["intent"] not in ("bind", "reconnect")
            or not isinstance(value["request_id"], str) or not UUID.fullmatch(value["request_id"])
            or type(value["issued_at"]) is not int or not 0 <= now - value["issued_at"] <= TTL):
        raise Refusal("proof refused")
    origin = value["origin"]
    if (not isinstance(origin, dict) or set(origin) != ORIGIN or origin["subject"] != subject
            or not all(isinstance(origin[key], str) and UUID.fullmatch(origin[key])
                       for key in ("chat", "user_message", "assistant_message"))
            or not isinstance(origin["input_sha256"], str) or not HEX.fullmatch(origin["input_sha256"])):
        raise Refusal("proof refused")
    identity = value["identity"]
    if (not isinstance(identity, dict) or set(identity) != IDENTITY or identity["role"] not in ("user", "admin")
            or not isinstance(identity["groups"], list) or len(identity["groups"]) > 48):
        raise Refusal("proof refused")
    fields = [identity["name"], identity["email"], *identity["groups"]]
    if not all(isinstance(s, str) and len(s) <= 256 and not any(ord(c) < 32 for c in s) for s in fields):
        raise Refusal("proof refused")
    return origin


def proof_receipt(value):
    return {key: value[key] for key in ("operation", "intent", "request_id")} | {"status": "proof_verified"}


class RefuseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def post_proof(url, data, headers):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RefuseRedirect())
    request = urllib.request.Request(url, data=data, method="POST",
                                    headers={"Content-Type": "application/json", **headers})
    with opener.open(request, timeout=8) as response:
        payload = response.read(LIMIT + 1)
        if len(payload) > LIMIT:
            raise Refusal("proof response too large")
        return json.loads(payload)

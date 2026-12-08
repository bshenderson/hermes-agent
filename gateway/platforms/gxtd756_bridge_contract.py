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
PILOT_OPERATION = "gxtd803-switch-krea2-20261210t0100z-a1"
MODE = "proof-only"
PILOT_MODE = "pilot-media"
PILOT_ACTIONS = ("submit", "retrieve")
PILOT_PATH = "/v1/media/krea2-bridge/pilot"
PILOT_RESPONSE_LIMIT = 17 * 1024 * 1024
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


def enable_subject(mode=MODE):
    subject = os.getenv("GXTD756_BRIDGE_SUBJECT", "")
    if os.getenv("GXTD756_BRIDGE_MODE") != mode or not 0 < len(subject) <= 128:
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


def operation_for(mode):
    if mode == PILOT_MODE:
        return PILOT_OPERATION
    if mode == MODE:
        return OPERATION
    raise Refusal("unknown Media bridge mode")


def validate(value, subject, now, mode=MODE):
    intents = PILOT_ACTIONS if mode == PILOT_MODE else ("bind", "reconnect")
    if (set(value) != REQUEST or value["operation"] != operation_for(mode) or value["mode"] != mode
            or value["intent"] not in intents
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


def pilot_receipt(value, result):
    """Allowlist the authenticated response and suppress private transport state."""
    job = result["job"]
    status = job["status"]
    if status not in ("pending", "running", "completed", "error"):
        raise Refusal("invalid pilot result")
    receipt = {key: value[key] for key in ("operation", "intent", "request_id")}
    receipt["status"] = status
    if result.get("prompt_id") is not None:
        prompt_id = result["prompt_id"]
        if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id):
            raise Refusal("invalid pilot prompt")
        receipt["prompt_id"] = prompt_id
    if "sample_deadline" in result:
        receipt["sample_deadline"] = result["sample_deadline"]
    if status == "completed":
        import base64
        artifact = result["artifact"]
        encoded = artifact["data_base64"]
        if (not isinstance(encoded, str) or len(encoded) > 16 * 1024 * 1024
                or artifact["content_type"] != "image/png" or artifact["filename"] != "krea2.png"):
            raise Refusal("invalid pilot artifact")
        image = base64.b64decode(encoded, validate=True)
        if (not image.startswith(b"\x89PNG\r\n\x1a\n")
                or hashlib.sha256(image).hexdigest() != artifact["sha256"]
                or type(result["within_300_seconds"]) is not bool):
            raise Refusal("invalid pilot artifact")
        receipt.update(artifact=artifact, within_300_seconds=result["within_300_seconds"])
    return receipt


def post_proof(url, data, headers, *, pilot=False):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RefuseRedirect())
    request = urllib.request.Request(url, data=data, method="POST",
                                    headers={"Content-Type": "application/json", **headers})
    limit = PILOT_RESPONSE_LIMIT if pilot else LIMIT
    with opener.open(request, timeout=40 if pilot else 8) as response:
        payload = response.read(limit + 1)
        if len(payload) > limit:
            raise Refusal("proof response too large")
        return json.loads(payload)

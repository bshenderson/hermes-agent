"""Owner-bound gateway adapter for the private GXTD-756 attempt."""
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess

from agent.chat_location import native_context, sign_context
from gateway.platforms.gxtd756_bridge_contract import (
    HEX, LIMIT, PILOT_OPERATION, PILOT_RESPONSE_LIMIT, Refusal, read_secret,
)

ROOT = "/usr/local/share/git/repos/homelab"
PYTHON = "/usr/local/lib/hermes-agent/venv/bin/python"
ATTEMPT = Path("/data/homelab-qualification/krea2-jabber2") / PILOT_OPERATION
LAUNCH = "/usr/local/share/git/review/homelab/krea2-node2-pilot-review-751747cb0fdf/node2-launch.json"


def private_json(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or not 0 < info.st_size <= LIMIT):
            raise Refusal("pilot binding unavailable")
        data = source.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise Refusal("pilot binding unavailable")
    return json.loads(data), sha256(data).hexdigest()


def bind(origin, selected, approval, approval_sha, now, intent):
    requester = {"subject": origin["subject"], "chat": origin["chat"], "message": origin["user_message"]}
    if (selected != {"operation": PILOT_OPERATION, "origin": origin} or approval.get("operation") != PILOT_OPERATION
            or approval.get("requester") != requester or not HEX.fullmatch(approval_sha)):
        raise Refusal("pilot binding differs")
    if intent == "submit":
        allowed = approval["opens"] <= now <= approval["restore_at"] - 300
    elif intent == "retrieve":
        allowed = approval["opens"] <= now <= approval["retrieval_until"]
    else:
        allowed = False
    if not allowed:
        raise Refusal("pilot window closed")
    return requester


def signed_invocation(origin, approval, approval_sha, intent, *, key, bearer, now):
    requester = approval["requester"]
    if sha256(bearer.encode()).hexdigest() != approval["bearer_sha256"]:
        raise Refusal("pilot credential differs")
    body = {"operation": PILOT_OPERATION, "approval_sha256": approval_sha, "intent": intent}
    turn = native_context(user_id=requester["subject"], metadata={
        "chat_id": requester["chat"], "message_id": origin["assistant_message"],
        "user_message_id": requester["message"],
    }, now=now)
    body["hermes_chat_context"] = sign_context(turn, body=body, user_id=requester["subject"],
                                               profile="media", key=key, now=now)
    return body


def dispatch(origin, intent, media_key, now):
    approval_path = ATTEMPT / "approval.json"
    approval, digest = private_json(approval_path)
    pinned_origin, _ = private_json(ATTEMPT / "browser-origin.json")
    if digest != os.getenv("GXTD756_PILOT_APPROVAL_SHA256"):
        raise Refusal("pilot approval differs")
    bind(origin, pinned_origin, approval, digest, now, intent)
    key = read_secret("GXTD756_PILOT_CONTEXT_KEY_FILE").decode("ascii")
    bearer = read_secret("GXTD756_PILOT_BEARER_FILE").decode("ascii")
    if len({key, bearer, media_key}) != 3:
        raise Refusal("pilot credentials must be isolated")
    signed = signed_invocation(origin, approval, digest, intent, key=key, bearer=bearer, now=now)
    environment = {
        "PATH": "/usr/bin:/bin", "PYTHONPATH": ROOT,
        "KREA2_PILOT_CONTEXT_KEY": key, "KREA2_PILOT_BEARER": bearer,
    }
    argv = [
        PYTHON, "-B", "-m", "scripts.sparkrun.krea2_pilot", intent + "-media",
        "--approval", str(approval_path), "--approval-sha256", digest, "--launch", LAUNCH,
        "--directory", str(ATTEMPT), "--execute", "--no-wait",
    ]
    reply = subprocess.run(argv, cwd=ROOT, env=environment, input=json.dumps(signed).encode(),
                           capture_output=True, timeout=35, check=True)
    if len(reply.stdout) > PILOT_RESPONSE_LIMIT:
        raise Refusal("pilot response exceeds its byte budget")
    return json.loads(reply.stdout)

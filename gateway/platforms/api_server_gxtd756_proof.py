"""Proof-only GXTD-756 gateway endpoint. This code has no pilot effect path."""
from asyncio import IncompleteReadError, to_thread, wait_for
from subprocess import SubprocessError
import time

from aiohttp import web
from agent.chat_location import accept_context, accept_media_turn
from gateway.platforms.gxtd756_bridge_contract import (
    LIMIT, MAC_HEADER, MODE, PATH, PILOT_MODE, PILOT_PATH, Refusal, authenticated, enable_subject,
    pilot_receipt, proof_receipt, read_secret, validate,
)


def http_routes(adapter):
    async def receive(request):
        pilot = request.path == "/p/media" + PILOT_PATH
        mode = PILOT_MODE if pilot else MODE
        path = PILOT_PATH if pilot else PATH
        credentials = "GXTD756_PILOT_GATEWAY_KEY_FILE" if pilot else "GXTD756_BRIDGE_GATEWAY_KEY_FILE"
        try:
            subject = enable_subject(mode)
            if request.raw_path != "/p/media" + path or request.match_info.get("profile") != "media":
                raise Refusal("proof refused")
            failure = adapter._check_auth(request)
            if failure is not None:
                return failure
            key = adapter._expected_api_key()
            signatures = request.headers.getall(MAC_HEADER, [])
            length = request.content_length
            if (not key or request.headers.getall("Transfer-Encoding", [])
                    or len(signatures) != 1 or not isinstance(length, int) or not 0 < length <= LIMIT):
                raise Refusal("proof refused")
            raw = await wait_for(request.content.readexactly(length), timeout=8)
            routed = authenticated(raw, signatures[0], read_secret(credentials), "pilot-router" if pilot else "router")
            now = time.time()
            proof = accept_media_turn(routed, profile="media", key=key, now=now)
            inner = {name: value for name, value in routed.items() if name != "hermes_media_context"}
            verified = accept_context(inner.pop("hermes_chat_context"), body=inner, profile="media", key=key, now=now)
            verified.close()
            origin = validate(inner, subject, now, mode)
            if (proof["subject"], proof["chat_id"], proof["user_message_id"], proof["message_id"]) != (
                    origin["subject"], origin["chat"], origin["user_message"], origin["assistant_message"]):
                raise Refusal("proof refused")
            if pilot:
                from gateway.platforms.api_server_gxtd756_pilot import dispatch
                result = await to_thread(dispatch, origin, inner["intent"], key, now)
                return web.json_response(pilot_receipt(inner, result), headers={"Cache-Control": "no-store"})
        except (ValueError, OSError, TypeError, KeyError, IncompleteReadError, SubprocessError):
            return web.json_response({"status": "proof_refused"}, status=403, headers={"Cache-Control": "no-store"})
        return web.json_response(proof_receipt(inner), headers={"Cache-Control": "no-store"})

    return [("POST", PATH, receive), ("POST", PILOT_PATH, receive)]

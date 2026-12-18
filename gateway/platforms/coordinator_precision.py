"""Coordinator's resident-only precision routes. Admission owns the final dispatch."""
import http.client
import json
from urllib.parse import urlencode

ELASTIC = 'qwen38-27b-nvfp4-256k'
H48 = 'qwen38-flash-next-hibrid48-solo-256k'
BOLT = 'nemotron35-74b-nvidia-24gb-tp1-256k'
ROUTES = {
    ELASTIC: ('gpu0-elastic', 'qwen38-27b-nvidia-nvfp4-fp8-256k'),
    H48: ('sparky-node1', 'myllmbox/Qwen3.8-Flash-Next-hibrid48'),
    BOLT: ('sparky-node2', 'Nemotron-3.5-Bolt'),
}
WINDOW = 65536
OUTPUT_RESERVE = 8192


def output_limit(config, agent):
    from agent.output_limits import resolve_output_limit
    return resolve_output_limit(config, model=agent.model, provider=getattr(agent, 'provider', ''),
                                requested_provider=getattr(agent, 'requested_provider', ''),
                                base_url=getattr(agent, 'base_url', ''), explicit=getattr(agent, 'max_tokens', None)) or OUTPUT_RESERVE


def applies(profile, model):
    return profile == 'homelab-coordinator' and model == ELASTIC


def _local_json(path, body=None):
    conn = http.client.HTTPConnection('127.0.0.1', 8090, timeout=2)
    try:
        conn.request('POST' if body is not None else 'GET', path,
                     json.dumps(body) if body is not None else None,
                     {'Content-Type': 'application/json'} if body is not None else {})
        reply = conn.getresponse()
        data = reply.read(65537)
        if reply.status != 200 or len(data) > 65536:
            raise ValueError('local admission observation unavailable')
        return json.loads(data)
    finally:
        conn.close()


def observe(model):
    backend, native = ROUTES[model]
    pin = None
    if model == ELASTIC:
        state = _local_json('/routing/elastic-worker')
        pin = state.get('pin') or {}
        if (state.get('available') is not True or state.get('schema') != 'homelab.elastic-worker.v1'
                or pin.get('public_id') != model or pin.get('native_model') != native or not pin.get('route_epoch')):
            return {'available': False}
        window = pin.get('context_length')
    else:
        state = _local_json('/routing/runtime?' + urlencode({'model': model}))['runtime']
        if (state.get('ok') is not True or state.get('model_status') != 'served'
                or (state.get('public_model'), state.get('backend'), state.get('model')) != (model, backend, native)):
            return {'available': False}
        window = state.get('context_length')
    if type(window) is not int or window < WINDOW:
        return {'available': False}
    # Preview the interactive (exclusive on Spark) shape, without forwarding user text.
    preview = _local_json('/admission/dry-run', {'path': '/v1/chat/completions', 'body': {
        'model': model, 'stream': True, 'max_tokens': OUTPUT_RESERVE, 'homelab_queue_timeout_seconds': 0}})
    route, slot = preview['admission'], preview.get('scheduler') or {}
    if (route.get('decision') != 'admitted' or slot.get('admitted') is not True
            or (route.get('public_model'), route.get('backend'), route.get('backend_model'),
                route.get('serialize_group')) != (model, backend, native, backend)):
        return {'available': False}
    return {'available': True, 'context_length': WINDOW, 'elastic_pin': pin}

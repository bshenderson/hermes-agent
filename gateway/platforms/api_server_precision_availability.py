"""One profile-authorized route choice before agent construction; never a retry.

The admission snapshot is advisory. A late admission refusal does not authorize
another provider attempt. General runtime and child fallback chains stay empty.
"""
from __future__ import annotations

import http.client
import json
from urllib.parse import quote

from gateway.platforms import coordinator_precision

PROFILES = frozenset({'homelab-coordinator', 'homelab-coding', 'homelab-ops',
                      'ops-admin', 'ops-engineer', 'ops-monitor'})
MODELS = frozenset({'operator-default', 'precision-default'})
ELASTIC_ENTRY_MODELS = MODELS | {'precision-responsive'}
CLOUD_PROVIDER = 'openai-codex'
CLOUD_MODEL = 'gpt-6.1-sol'
ELASTIC_MODEL = 'gemma4-31b-nvfp4-64k'
GPTOSS_MODEL = 'gptoss-120b-openai-mxfp4-tp1-128k'


class AvailabilityRefused(RuntimeError):
    """No model or tools were dispatched by this selection."""


def probe_local(base_url, model):
    """Read a fixed loopback origin only: no bearer, redirect or prompt transport."""
    if str(base_url).rstrip('/') != 'http://127.0.0.1:8090/v1':
        raise ValueError('unsupported admission origin')
    if model in coordinator_precision.ROUTES:
        return coordinator_precision.observe(model)
    if model not in MODELS | {ELASTIC_MODEL, GPTOSS_MODEL}:
        raise ValueError('unsupported admission destination')
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError('duplicate availability field')
            out[key] = value
        return out
    connection = http.client.HTTPConnection('127.0.0.1', 8090, timeout=2)
    try:
        connection.request('GET', '/routing/precision-availability?model=' + quote(model, safe=''))
        response = connection.getresponse()
        raw = response.read(4097)
        if response.status != 200 or len(raw) > 4096:
            raise ValueError('availability response refused')
        observed = json.loads(raw, object_pairs_hook=unique)
        if (not isinstance(observed, dict) or observed.get('schema') != 'homelab.precision-availability.v1'
                or observed.get('model') != model or type(observed.get('available')) is not bool):
            raise ValueError('invalid availability observation')
        return observed
    finally:
        connection.close()


def select_elastic_runtime(*, enabled, profile, model, explicit_selection, intent, probe,
                           required_context=None):
    """Local homelab grant only; selection is not admission or replay authority.

    Intent belongs to the producer configuration, never inferred from user text.
    Existing cloud grants remain solely in select_runtime, not this path.
    """
    coordinator = coordinator_precision.applies(profile, model) and intent == 'responsive'
    if enabled is not True or profile not in PROFILES or explicit_selection or (
            not coordinator and model not in ELASTIC_ENTRY_MODELS):
        return None
    if intent not in {'responsive', 'substantial'}:
        raise AvailabilityRefused('Precision producer intent must be responsive or substantial. No model or tools dispatched.')
    if required_context is not None and (type(required_context) is not int or required_context <= 0):
        raise AvailabilityRefused('Invalid precision context requirement. No model or tools dispatched.')
    # These are independent resident admission resources, not retry destinations.
    # Substantial producers keep their direct-resident policy; no cold loading.
    resident = ('precision-default', GPTOSS_MODEL)
    candidates = (ELASTIC_MODEL, *resident) if intent == 'responsive' else resident
    if coordinator:
        candidates = tuple(coordinator_precision.ROUTES)
    for candidate in candidates:
        try:
            observed = probe(candidate)
        except Exception:
            observed = None
        if isinstance(observed, dict) and observed.get('available') is True:
            window = observed.get('context_length')
            if required_context is not None and (type(window) is not int or window < required_context):
                continue
            if coordinator:
                if type(window) is not int or window < coordinator_precision.WINDOW:
                    continue
                if candidate == coordinator_precision.ELASTIC and not observed.get('elastic_pin'):
                    continue
                return {'model': candidate, 'runtime': None, 'local_no_wait': True, 'warm_only': False,
                        'context_length': min(window, coordinator_precision.WINDOW),
                        'elastic_pin': observed.get('elastic_pin'), 'coordinator': True,
                        'notice': f'Precision route: {candidate}; selected before execution.'}
            return {'model': candidate, 'runtime': None, 'local_no_wait': True,
                    'context_length': window,
                    'warm_only': candidate == ELASTIC_MODEL,
                    'notice': f'Precision route: {candidate} ({intent}); selected before execution. Later contention refuses without route replay.'}
    if coordinator:
        raise AvailabilityRefused('Coordinator precision capacity unavailable. No model or tools dispatched.')
    raise AvailabilityRefused('Precision service unavailable; Gemma/Qwen/GPT-OSS not ready. No model or tools dispatched.')


def select_runtime(*, enabled, profile, model, explicit_selection, probe, resolve):
    """Select once using server-owned scope; callbacks are readiness/auth only."""
    if enabled is not True or profile not in PROFILES or model not in MODELS or explicit_selection:
        return None
    try:
        observed = probe(model)
    except Exception:
        observed = {'available': False, 'reason': 'observation_unavailable'}
    if isinstance(observed, dict) and observed.get('available') is True:
        return {'model': model, 'runtime': None, 'notice': '', 'local_no_wait': True}
    reason = observed.get('reason') if isinstance(observed, dict) else None
    if reason not in {'backend_fenced', 'backend_unavailable', 'backend_cooldown',
                      'capacity_busy', 'observation_unavailable', 'unconfigured_model'}:
        reason = 'observation_unavailable'
    try:
        runtime = resolve(CLOUD_PROVIDER, CLOUD_MODEL)
    except Exception as exc:
        # Resolver exception messages may contain credentials; never render them.
        raise AvailabilityRefused('Precision service unavailable; approved cloud credentials could not be resolved. No model or tools dispatched.') from exc
    if not isinstance(runtime, dict) or runtime.get('provider') != CLOUD_PROVIDER:
        raise AvailabilityRefused('Precision service unavailable; approved cloud identity could not be resolved. No model or tools dispatched.')
    return {'model': CLOUD_MODEL, 'runtime': runtime, 'local_no_wait': False,
            'notice': f'Precision route: Sparky unavailable ({reason}); using {CLOUD_PROVIDER}/{CLOUD_MODEL} for this turn. Profile, tools and memory are unchanged.'}

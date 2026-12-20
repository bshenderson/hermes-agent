"""Trusted API request -> native scripted tools; no backend or rendering owner here."""
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time


EDIT_VERIFY_KEY = Path('/etc/homelab/owui-media-edit-public.pem')
NATIVE_UUID = r'[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}'


def verify_edit_attestation(token, turn, prompt):
    """Consume the OWUI service's short-lived selection for this signed Media request."""
    if (not isinstance(token, str) or len(token) > 8192 or not isinstance(turn, dict)
            or turn.get('profile') != 'media' or not isinstance(prompt, str) or not prompt.strip()):
        raise ValueError('Verified Media edit unavailable')
    try:
        import jwt
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key

        key = load_pem_public_key(EDIT_VERIFY_KEY.read_bytes())
        if not isinstance(key, Ed25519PublicKey):
            raise ValueError('Media verifier unavailable')
        expected = {
            'sub': turn['subject'], 'chat_id': turn['chat_id'], 'message_id': turn['message_id'],
            'user_message_id': turn['user_message_id'], 'action': 'comfyui-img2img-default',
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
        }
        required = ['iss', 'aud', 'iat', 'exp', 'file_id', 'source_message_id', 'artifact_id', 'sha256', *expected]
        claims = jwt.decode(token, key, algorithms=['EdDSA'], issuer='homelab-openwebui-media',
                            audience='hermes-media-edit', options={'require': required, 'strict_aud': True})
        if (set(claims) != set(required) or any(claims[k] != value for k, value in expected.items())
                or type(claims['exp']) is not int or type(claims['iat']) is not int
                or claims['exp'] - claims['iat'] != 45
                or not re.fullmatch(NATIVE_UUID, claims['file_id'])
                or not re.fullmatch(NATIVE_UUID, claims['source_message_id'])
                or not re.fullmatch(NATIVE_UUID + r':[0-9]+', claims['artifact_id'])
                or not re.fullmatch(r'[a-f0-9]{64}', claims['sha256'])):
            raise ValueError('Media edit binding mismatch')
        return claims
    except Exception:
        # Keep tokens, service key paths and native source information out of errors.
        raise ValueError('Verified Media edit unavailable') from None


def eligible(prompt):
    if not isinstance(prompt, str) or len(prompt) > 4096:
        return False
    if not re.match(r'(?i)^\s*(?:please\s+)?(?:generate|draw|render|create)\s+(?:a|an|one)\s+(?:(?:new|anime|photorealistic|realistic)\s+)?(?:image|picture|photo|illustration)\b', prompt):
        return False
    return not re.search(r'(?i)\b(?:edit|modify|upscale|video|animation|attached|reference|previous|latest|original|workflow|install|download|batch)\b|\n|;', prompt)


def default_edit(prompt):
    """This controller supports one edit with the registered graph's parameters."""
    if not isinstance(prompt, str) or len(prompt) > 4096 or not re.match(r'(?i)^\s*(?:please\s+)?(?:edit|modify)\b', prompt):
        return False
    named_workflows = re.findall(r'(?i)\bcomfyui-[a-z0-9-]+', prompt)
    if any(name.lower() != 'comfyui-img2img-default' for name in named_workflows):
        return False
    controls = (r'\b(?:seed|cfg|sampler|scheduler|checkpoint|lora|denois(?:e|ing)|batch|graph|negative.prompt|'
                r'width|height|resolution|guidance.scale|input.overrides?|model.override|inpaint|outpaint|upscale|'
                r'video|animation|mask|steps?\s*[=:]?\s*\d+|\d+\s*(?:steps?|iterations?|pixels?)|\d+\s*[x×]\s*\d+)\b'
                r'|\bwait_for_completion\s*[=:]\s*true\b|\b(?:custom|nondefault|different|alternative)\s+(?:workflow|model)\b'
                r'|\bworkflow(?:_id)?\s*[=:]\s*(?!comfyui-img2img-default\b)\S+')
    return not re.search(controls, prompt, re.IGNORECASE)


def build_prelude(agent, *, profile, turn, prompt):
    """turn is ONLY the result of accept_media_turn, never raw request JSON.

    Returns None for ordinary non-eligible work. Native run_conversation retains
    its session lease, persistence, tool grants, hooks and progress callbacks.
    """
    if profile != 'media' or not isinstance(turn, dict) or turn.get('profile') != 'media':
        return None
    edit = turn.get('verified_edit')
    edit_source = edit['artifact_id'] if edit is not None else None
    if edit_source is None and not eligible(prompt):
        return None
    from hermes_constants import get_hermes_home
    from agent.turn_scripted_prelude import PreludeFinal
    key = hashlib.sha256(json.dumps([turn['subject'], turn['chat_id'], turn['user_message_id']], separators=(',', ':')).encode()).hexdigest()
    path = Path(get_hermes_home()) / 'state' / 'media-request-actions.sqlite3'
    # This is a request-effect hold, not a backend job/status store. An existing
    # key (including interrupted/unknown work) is NEVER automatically replayed.
    def hold():
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS media_request_holds (request_key TEXT PRIMARY KEY)')
            try:
                db.execute('INSERT INTO media_request_holds VALUES (?)', (key,))
            except sqlite3.IntegrityError:
                return False
        return True

    def terminal(text):
        return PreludeFinal(text)

    def steps():
        if edit and time.time() >= min(edit['exp'], turn['expires_at']):
            return terminal('The verified edit expired before execution. No edit was submitted.')
        names = {t.get('function', {}).get('name') for t in getattr(agent, 'tools', []) if isinstance(t, dict)}
        if not {'media_match_workflow', 'media_workflows', 'media_generate'} <= names:
            return terminal('The governed Media tools are unavailable; no image was submitted.')
        if os.getenv('HERMES_MEDIA_MATCH_WORKFLOW_AUTO_SUBMIT', '').strip().lower() in {'1', 'true', 'yes', 'on'}:
            return terminal('Media request execution is held because matcher auto-submit is enabled; no retry was issued.')
        # A durable hold precedes even matching, because plugin policy can change
        # across restarts. Storage failure must stop, not fall through to the model.
        try:
            acquired = hold()
        except (OSError, sqlite3.Error):
            return terminal('Media request ownership could not be retained; no automatic submission was attempted.')
        if not acquired:
            return terminal('This image request was already handled or interrupted. Its outcome must be reconciled before another submission.')
        match_request = {'prompt': prompt}
        if edit_source is not None:
            if (not default_edit(prompt) or hashlib.sha256(prompt.encode()).hexdigest() != edit['prompt_sha256']):
                return terminal('This action supports one edit with the registered img2img defaults. No edit was submitted.')
            match_request['has_image'] = True
        raw = yield ('', 'media_match_workflow', match_request)
        try:
            matched = json.loads(raw)
            match, life, args = matched['match'], matched['job_lifecycle'], matched['media_generate_args']
            modality = 'image-editing' if edit_source else 'image-generation'
            if (matched.get('success') is not True or match.get('requires_image') is not bool(edit_source)
                    or match.get('needs_input') is not False or match.get('modality') != modality
                    or match.get('approval_gate') or life.get('approval_gate')
                    or life.get('resource_class') != 'gpu0-media-image'
                    or life.get('artifact_finalization') != 'async_status_then_artifact_poll'
                    or args.get('wait_for_completion') is not False):
                return terminal('The selected workflow does not match the requested image action. No image was submitted.')
            # Ordinary-image bound; do not accept model-selected graph overrides.
            inputs = args.get('inputs') or {}
            if any(k in inputs and (type(inputs[k]) is not int or not 64 <= inputs[k] <= 1024) for k in ('width', 'height')):
                return terminal('The requested image dimensions require separate approval; no image was submitted.')
            allowed = {'workflow_id', 'prompt', 'negative_prompt', 'wait_for_completion', 'poll_interval_seconds', 'timeout_seconds'}
            args = {k: v for k, v in args.items() if k in allowed}
            if edit_source:
                if args.get('workflow_id') != 'comfyui-img2img-default' or match.get('workflow_id') != args['workflow_id']:
                    return terminal('This edit requires the admitted standard img2img workflow. No edit was submitted.')
                args = {'workflow_id': args['workflow_id'], 'prompt': prompt, 'source_artifact_id': edit_source,
                        'wait_for_completion': False}
            else:
                args['governed_defaults'] = True
        except (ValueError, TypeError, KeyError, AttributeError):
            return terminal('Media workflow selection did not return an actionable result; no further submission was attempted.')
        raw = yield ('', 'media_workflows', {'include_unavailable': False})
        try:
            inventory = json.loads(raw)
            selected = next((row for row in inventory['workflows'] if row.get('id') == args['workflow_id']), None)
            if inventory.get('success') is not True or not selected or selected.get('submit_enabled') is not True:
                return terminal('This workflow is unavailable; automatic submission is held.')
            metadata = selected.get('metadata') or {}
            if edit_source:
                if (selected.get('modality') != 'image-editing' or selected.get('inventory_match') is not True
                        or metadata.get('image_class') != 'image-edit' or (metadata.get('job_lifecycle') or {}).get('approval_gate')):
                    return terminal('The admitted edit workflow could not be verified. No edit was submitted.')
            elif metadata.get('bounded_standard_image') is not True:
                return terminal('This workflow is not an admitted bounded standard image; automatic submission is held.')
        except (ValueError, TypeError, KeyError, AttributeError):
            return terminal('The admitted image boundary could not be established; no image was submitted.')
        if edit and time.time() >= min(edit['exp'], turn['expires_at']):
            return terminal('The verified edit expired before submission. No edit was submitted.')
        raw = yield ('', 'media_generate', args)
        try:
            generated = json.loads(raw)
            receipt = generated.get('submission', {})
            if (generated.get('success') is True and isinstance(receipt, dict)
                    and isinstance(receipt.get('prompt_id'), str) and receipt['prompt_id']
                    and isinstance(receipt.get('status_url'), str) and receipt['status_url']):
                return terminal('Image generation submitted; the governed result will attach when ready.')
        except (ValueError, TypeError, AttributeError):
            pass
        return terminal('No successful generation receipt was returned. No automatic retry was issued; reconcile the request before submitting again.')
    return steps()

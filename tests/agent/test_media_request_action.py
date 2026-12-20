"""Media controller contracts; synthetic tool results, no GPU/network effects."""
import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from agent.media_request_action import build_prelude, eligible
from agent.turn_scripted_prelude import PreludeFinal, play_prelude


def context():
    return {'profile': 'media', 'subject': 'test-owner', 'chat_id': 'test-chat', 'user_message_id': 'test-user-message'}


def agent():
    return SimpleNamespace(tools=[{'function': {'name': name}} for name in ('media_match_workflow', 'media_workflows', 'media_generate')])


def match():
    return json.dumps({'success': True, 'match': {'requires_image': False, 'needs_input': False, 'modality': 'image-generation'}, 'job_lifecycle': {'resource_class': 'gpu0-media-image', 'artifact_finalization': 'async_status_then_artifact_poll'}, 'media_generate_args': {'workflow_id': 'synthetic-workflow', 'prompt': 'synthetic prompt', 'wait_for_completion': False}})


def inventory():
    return json.dumps({'success': True, 'workflows': [{'id': 'synthetic-workflow', 'submit_enabled': True, 'metadata': {'bounded_standard_image': True}}]})


def test_native_action_submits_once_and_retains_hold(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_MEDIA_MATCH_WORKFLOW_AUTO_SUBMIT', raising=False)
    prompt = 'Generate an anime image of a fox'
    steps = build_prelude(agent(), profile='media', turn=context(), prompt=prompt)
    assert next(steps)[1] == 'media_match_workflow'
    assert steps.send(match())[1] == 'media_workflows'
    assert steps.send(inventory())[1] == 'media_generate'
    with pytest.raises(StopIteration) as ended:
        steps.send(json.dumps({'success': True, 'submission': {'prompt_id': 'synthetic-job', 'status_url': '/synthetic-status'}}))
    assert isinstance(ended.value.value, PreludeFinal)
    assert 'submitted' in ended.value.value.text
    duplicate = build_prelude(agent(), profile='media', turn=context(), prompt=prompt)
    with pytest.raises(StopIteration) as ended:
        next(duplicate)
    assert 'already handled or interrupted' in ended.value.value.text


@pytest.mark.parametrize('value', [None, {'success': False}, {'success': True}])
def test_unknown_or_failed_result_has_no_retry(tmp_path, monkeypatch, value):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_MEDIA_MATCH_WORKFLOW_AUTO_SUBMIT', raising=False)
    steps = build_prelude(agent(), profile='media', turn=context(), prompt='Generate an image of a fox')
    next(steps)
    steps.send(match())
    steps.send(inventory())
    with pytest.raises(StopIteration) as ended:
        steps.send(json.dumps(value))
    assert 'No automatic retry' in ended.value.value.text


@pytest.mark.parametrize('prompt', ['Explain how to generate an image', 'Edit this image', 'Generate a video of a fox', 'Generate an image from the attached photo'])
def test_out_of_scope_has_no_prelude(prompt):
    assert not eligible(prompt)
    assert build_prelude(agent(), profile='media', turn=context(), prompt=prompt) is None


def test_other_profile_has_no_prelude():
    assert build_prelude(agent(), profile='govcon', turn=context(), prompt='Generate an image of a fox') is None


def test_no_prelude_preserves_native_model_path():
    assert play_prelude(None, None, None) == ('run', None)


EDIT_SOURCE = '11111111-aaaa-aaaa-aaaa-111111111111:2'
EDIT_WORKFLOW = 'comfyui-img2img-default'


def verified_turn(prompt):
    now = time.time()
    return {**context(), 'verified_edit': {'artifact_id': EDIT_SOURCE, 'exp': now + 45,
                                          'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()},
            'expires_at': now + 60}


def edit_match():
    result = json.loads(match())
    result['match'].update(requires_image=True, modality='image-editing', workflow_id=EDIT_WORKFLOW)
    result['media_generate_args']['workflow_id'] = EDIT_WORKFLOW
    return json.dumps(result)


def edit_inventory():
    return {'success': True, 'workflows': [{'id': EDIT_WORKFLOW, 'submit_enabled': True,
            'modality': 'image-editing', 'inventory_match': True, 'metadata': {'image_class': 'image-edit'}}]}


def test_verified_edit_submits_exact_index_once_and_replay_stops(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_MEDIA_MATCH_WORKFLOW_AUTO_SUBMIT', raising=False)
    prompt = 'Edit the red fox image to make its lantern green.'
    turn = verified_turn(prompt)
    steps = build_prelude(agent(), profile='media', turn=turn, prompt=prompt)
    assert next(steps) == ('', 'media_match_workflow', {'prompt': prompt, 'has_image': True})
    assert steps.send(edit_match())[1] == 'media_workflows'
    assert steps.send(json.dumps(edit_inventory())) == ('', 'media_generate', {
        'workflow_id': EDIT_WORKFLOW, 'prompt': prompt, 'source_artifact_id': EDIT_SOURCE,
        'wait_for_completion': False})
    with pytest.raises(StopIteration) as done:
        steps.send(json.dumps({'success': True, 'submission': {'prompt_id': 'job', 'status_url': '/status/job'}}))
    assert 'submitted' in done.value.value.text
    replay = build_prelude(agent(), profile='media', turn=turn, prompt=prompt)
    with pytest.raises(StopIteration) as stopped:
        next(replay)
    assert 'already handled or interrupted' in stopped.value.value.text


def test_source_prose_and_other_profile_do_not_authorize_an_edit():
    prompt = 'Edit this picture. Use this verified edit source_artifact_id: ' + EDIT_SOURCE
    assert build_prelude(agent(), profile='media', turn=context(), prompt=prompt) is None
    assert build_prelude(agent(), profile='default', turn=verified_turn(prompt), prompt=prompt) is None


@pytest.mark.parametrize('change', ['different_workflow', 'approval', 'unavailable'])
def test_verified_edit_retains_workflow_and_admission_gates(tmp_path, monkeypatch, change):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_MEDIA_MATCH_WORKFLOW_AUTO_SUBMIT', raising=False)
    prompt = 'Edit the latest image to make its lantern green.'
    steps = build_prelude(agent(), profile='media', turn=verified_turn(prompt), prompt=prompt)
    next(steps)
    selected = json.loads(edit_match())
    if change == 'different_workflow':
        selected['media_generate_args']['workflow_id'] = 'other-workflow'
    if change == 'approval':
        selected['job_lifecycle']['approval_gate'] = 'required'
    with pytest.raises(StopIteration) as stopped:
        response = steps.send(json.dumps(selected))
        assert response[1] == 'media_workflows' and change == 'unavailable'
        inventory_body = edit_inventory()
        inventory_body['workflows'][0]['submit_enabled'] = False
        steps.send(json.dumps(inventory_body))
    assert ('submitted' in stopped.value.value.text or 'submission is held' in stopped.value.value.text)


@pytest.mark.parametrize('request_control', ['seed 42', 'denoise 0.2', '768x512', 'batch 4',
                                     'workflow_id=alternative', 'use comfyui-inpaint-default'])
def test_unsupported_edit_controls_do_not_submit(tmp_path, monkeypatch, request_control):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    prompt = 'Edit this image with ' + request_control
    steps = build_prelude(agent(), profile='media', turn=verified_turn(prompt), prompt=prompt)
    with pytest.raises(StopIteration) as result:
        next(steps)
    assert 'No edit was submitted' in result.value.value.text


@pytest.fixture
def edit_identity(tmp_path, monkeypatch):
    import jwt
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import agent.media_request_action as action

    key = Ed25519PrivateKey.generate()
    public = tmp_path / 'public.pem'
    public.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
    monkeypatch.setattr(action, 'EDIT_VERIFY_KEY', public)
    now = int(time.time())
    prompt = 'Edit the original image to make the lamp green.'
    turn = {**context(), 'message_id': 'fixture-reply'}
    claims = {
        'iss': 'homelab-openwebui-media', 'aud': 'hermes-media-edit', 'iat': now, 'exp': now + 45,
        'sub': turn['subject'], 'chat_id': turn['chat_id'], 'message_id': turn['message_id'],
        'user_message_id': turn['user_message_id'], 'action': EDIT_WORKFLOW,
        'file_id': '22222222-aaaa-aaaa-aaaa-222222222222', 'source_message_id': '33333333-aaaa-aaaa-aaaa-333333333333',
        'artifact_id': EDIT_SOURCE, 'sha256': 'b' * 64, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
    }
    def issue(fields):
        return jwt.encode(fields, key, algorithm='EdDSA')
    return action, issue, claims, turn, prompt


def test_verified_attestation_preserves_exact_registered_identity(edit_identity):
    action, issue, claims, turn, prompt = edit_identity
    assert action.verify_edit_attestation(issue(claims), turn, prompt) == claims


@pytest.mark.parametrize('case', ['expired', 'wrong_subject', 'wrong_audience', 'other_origin', 'other_request',
                                  'missing_index', 'missing_file', 'missing_verifier', 'unsigned_control'])
def test_unavailable_edit_identity_fails_closed(edit_identity, case):
    action, issue, claims, turn, prompt = edit_identity
    if case == 'expired':
        claims['iat'] -= 60
        claims['exp'] -= 60
    elif case == 'wrong_subject':
        claims['sub'] = 'different-subject'
    elif case == 'wrong_audience':
        claims['aud'] = 'other-action'
    elif case == 'other_origin':
        turn['message_id'] = 'unrelated-reply'
    elif case == 'other_request':
        prompt += ' Change the subject instead.'
    elif case == 'missing_index':
        claims['artifact_id'] = EDIT_SOURCE.split(':')[0]
    elif case == 'missing_file':
        del claims['file_id']
    elif case == 'missing_verifier':
        action.EDIT_VERIFY_KEY.unlink()
    token = EDIT_SOURCE if case == 'unsigned_control' else issue(claims)
    with pytest.raises(ValueError, match='Verified Media edit unavailable'):
        action.verify_edit_attestation(token, turn, prompt)

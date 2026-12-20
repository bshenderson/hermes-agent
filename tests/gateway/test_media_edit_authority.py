"""A trusted Media edit follows the canonical API authority into the selected TurnRunner."""
import asyncio
import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from persistence.core.errors import AuthorityRefusal
from gateway import session_api_turn
from gateway.platforms.api_server import _api_request_profile
from gateway.run_turn_runner import TurnRunner
from gateway.session_ingress import execute_admission
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from tests.agent.test_media_request_action import (
    EDIT_SOURCE, EDIT_WORKFLOW, agent as media_agent, edit_inventory, edit_match, verified_turn,
)
from tests.gateway.session_claims import claim


@pytest.mark.parametrize('mode', ['verified', 'ordinary', 'expired'])
def test_media_edit_on_canonical_authority(mode, api, owner, tmp_path, monkeypatch):
    prompt = 'Edit the registered red fox image and make its lantern green.'
    # _run_agent receives verified_edit only after the HTTP verifier has checked
    # the issuer. A familiar source in the text of an ordinary turn has no grant.
    turn = verified_turn(prompt)
    turn.update(subject='fixture-owner', chat_id='11111111-1111-4111-8111-111111111111',
                message_id='22222222-2222-4222-8222-222222222222',
                user_message_id='33333333-3333-4333-8333-333333333333')
    if mode == 'ordinary':
        turn.pop('verified_edit')
    scope = hashlib.sha256(json.dumps([turn['subject'], turn['chat_id']]).encode()).hexdigest()[:32]
    owner.profile_id = str(tmp_path / 'profiles' / 'media')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.delenv('HERMES_MEDIA_MATCH_WORKFLOW_AUTO_SUBMIT', raising=False)
    monkeypatch.setattr(owner, '_schedule', lambda ref: None)
    monkeypatch.setattr('gateway.session_authorities.require_active_authority', lambda *args: owner)
    calls = []
    outcomes = []

    def conversation(message, **kwargs):
        assert prompt in message
        steps = kwargs.get('prelude')
        if mode == 'ordinary':
            assert steps is None
            return {'final_response': 'Ordinary conversation'}
        assert steps is not None
        results = {'media_match_workflow': edit_match(), 'media_workflows': json.dumps(edit_inventory()),
                   'media_generate': json.dumps({'success': True, 'submission': {
                       'prompt_id': 'fixture-job', 'status_url': '/fixture/job'}})}
        reply = None
        while True:
            try:
                _, tool, arguments = steps.send(reply)
            except StopIteration as done:
                return {'final_response': done.value.text}
            calls.append((tool, arguments))
            reply = results[tool]

    async def observe(admitted, **kwargs):
        authority, ref, row = admitted
        if mode == 'expired':
            # Expiry after durable admission but before execution needs no real sleep.
            monkeypatch.setattr('gateway.session_api_media_edit.time',
                                SimpleNamespace(time=lambda: turn['expires_at'] + 1))
        async def dispatch(event):
            context = session_api_turn.api_execution.get()
            source = SimpleNamespace(user_id=turn['subject'], user_name='Owner', is_bot=False)
            runner = TurnRunner(SimpleNamespace(session_authority=None,
                                _consume_pending_native_image_paths=lambda key: []),
                                TurnContext(message=context['content'], session_id=ref.session_id,
                                            session_key='api', source=source))
            agent = media_agent()
            agent.run_conversation = conversation
            result = runner._run_conversation_with_approval(agent, [], None, None, None)
            execution_result.get()['result'] = result
            outcomes.append(result['final_response'])
            return result['final_response']
        owner.runner._handle_message = dispatch
        await execute_admission(authority, ref, claim(authority, ref, row))
        return {'final_response': outcomes[0]}, {}

    monkeypatch.setattr(session_api_turn, 'observe_api_turn', observe)
    token = _api_request_profile.set('media')
    try:
        expected = (pytest.raises(AuthorityRefusal, match='permission_denied')
                    if mode == 'expired' else nullcontext())
        with expected:
            asyncio.run(api._run_agent(
                user_message=prompt + '\nNative appended context', conversation_history=[],
                session_id='owui-media-' + scope, gateway_session_key='owui-media:' + scope,
                media_request_prompt=prompt, media_file_turn=turn))
    finally:
        _api_request_profile.reset(token)
    if mode == 'verified':
        assert [tool for tool, args in calls] == ['media_match_workflow', 'media_workflows', 'media_generate']
        assert calls[-1][1] == {'workflow_id': EDIT_WORKFLOW, 'prompt': prompt,
                                'source_artifact_id': EDIT_SOURCE, 'wait_for_completion': False}
        assert 'submitted' in outcomes[0]
    elif mode == 'expired':
        assert not calls
        assert not outcomes
    else:
        assert not calls
        assert outcomes == ['Ordinary conversation']

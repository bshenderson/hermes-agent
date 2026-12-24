"""LC-9: a settled turn result stores the reply once, and every reader still gets it exactly."""
import json
from types import SimpleNamespace

import pytest

from agent.conversation_loop import _preflight_timeout_result
from agent.turn_context import export_current_turn_boundary
from gateway.platforms.api_server import APIServerAdapter
from gateway.session_api_turn import _settled_api_result
from gateway.session_authority import admission_row
from gateway.session_bot import _admission_outcome
from gateway.session_ingress_media import native_inputs_root
from gateway.session_persistence import authority_persistence
from gateway.session_results import _redacted, admission_result, finish_result, retain_result
from persistence.authority.runtime import parse_mutation
from persistence.core.canonical import canonical_json
from session_rules.results import compact_result
from tests.fixtures.storage_holder import (
    admission_result_key, encode_result, load_result, raw_holder, result_decoder, retired_result_fields)
from tests.fixtures.storage_seed import seed_session

REPLY = 'x' * 2000


def _turn(owner, sid, n, history, reply=REPLY):
    text = f'question {n}'
    owner.persistence.admissions.admit(epoch=owner.epoch, principal_id='api', session_id=sid, request_id=f'r{n}',
                                       payload={'text': text})
    row = admission_row(owner.persistence.admissions.claim(epoch=owner.epoch, session_id=sid))
    history += [{'role': 'user', 'content': text},
                {'role': 'assistant', 'content': 'checking', 'tool_calls': [{'id': f'c{n}'}]},
                {'role': 'tool', 'tool_call_id': f'c{n}', 'content': 'tool output'},
                {'role': 'assistant', 'content': reply, 'reasoning': 'why'}]
    result = {'result': {'final_response': reply, 'messages': list(history), 'completed': True,
                         'current_turn_user_idx': len(history) - 4}, 'usage': {'input_tokens': 3}}
    # What the pre-LC-9 format stored for this turn: what every reader must still get back.
    expected = json.loads(canonical_json(_redacted(compact_result(result, user_message=text))))
    retain_result(authority_persistence(owner), epoch=owner.epoch, row=row, result=result)
    return row, expected


def _stored_bytes(owner, admission_id):
    with raw_holder(owner.persistence)._read_ctx() as conn:
        return conn.execute('SELECT length(value) FROM state_meta WHERE key=?',
                            (admission_result_key(admission_id),)).fetchone()[0]


def test_per_turn_result_bytes_are_about_one_reply_not_two(owner):
    seed_session(owner.persistence, 'live', 'api_server')
    history, sizes = [], []
    for n in range(1, 11):
        row, expected = _turn(owner, 'live', n, history)
        assert admission_result(authority_persistence(owner), row['admission_id']) == expected
        sizes.append(_stored_bytes(owner, row['admission_id']))
    # Flat per turn (never cumulative), and the reply is stored once: ~1x its size, not ~2x.
    assert max(sizes) - min(sizes) <= 8, sizes  # turn 10's ids are one character longer
    assert sizes[0] < len(REPLY) * 1.5, f'result row {sizes[0]} bytes for a {len(REPLY)}-char reply'


def test_every_reader_gets_the_exact_reply(owner):
    seed_session(owner.persistence, 'live', 'api_server')
    row, expected = _turn(owner, 'live', 1, [])
    admission_id = row['admission_id']
    assert expected['result']['messages'][-1] == {'role': 'assistant', 'content': REPLY, 'reasoning': 'why'}
    assert admission_result(authority_persistence(owner), admission_id) == expected
    # Delivery after settlement (gateway finish), Bot receipt, Responses/chat replay.
    assert finish_result(authority_persistence(owner), epoch=owner.epoch, row=row, response='other', outcome='completed')[1] == REPLY
    assert _admission_outcome(owner, admission_id) == ('settled', REPLY)
    assert _settled_api_result(owner, admission_id) == (expected['result'], expected['usage'])
    # An exact retry replays the same admission and the same result.
    replay, _created = owner.persistence.admissions.admit(epoch=owner.epoch, principal_id='api', session_id='live',
                                                          request_id='r1', payload={'text': 'question 1'})
    assert replay.admission_id == admission_id and replay.status == 'terminal'
    assert admission_result(authority_persistence(owner), admission_id) == expected


def test_a_reply_that_differs_from_the_last_message_is_kept_verbatim(owner):
    """Media tags / sanitizing can make final_response differ from the message: nothing is dropped."""
    seed_session(owner.persistence, 'live', 'api_server')
    owner.persistence.admissions.admit(epoch=owner.epoch, principal_id='api', session_id='live', request_id='r',
                                       payload={'text': 'q'})
    row = admission_row(owner.persistence.admissions.claim(epoch=owner.epoch, session_id='live'))
    result = {'result': {'final_response': 'answer\nMEDIA:/tmp/a.png', 'current_turn_user_idx': 0,
                         'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'answer'}]},
              'usage': {}}
    expected = json.loads(canonical_json(_redacted(compact_result(result, user_message='q'))))
    retain_result(authority_persistence(owner), epoch=owner.epoch, row=row, result=result)
    assert admission_result(authority_persistence(owner), row['admission_id']) == expected


def test_an_old_shape_result_committed_before_the_upgrade_replays_exactly(owner):
    seed_session(owner.persistence, 'live', 'api_server')
    row, expected = _turn(owner, 'live', 1, [])
    admission_id = row['admission_id']
    # The row as the previous release wrote it: the reply both in final_response and the message.
    old = json.dumps(expected)
    raw_holder(owner.persistence)._execute_write(lambda conn: conn.execute('UPDATE state_meta SET value=? WHERE key=?',
                                                                           (old, admission_result_key(admission_id))))
    replay, _created = owner.persistence.admissions.admit(epoch=owner.epoch, principal_id='api', session_id='live',
                                                          request_id='r1', payload={'text': 'question 1'})
    assert replay.admission_id == admission_id and replay.status == 'terminal'
    assert replay.payload == {'text': 'question 1'}
    assert admission_result(authority_persistence(owner), admission_id) == expected
    assert _admission_outcome(owner, admission_id) == ('settled', REPLY)
    assert _settled_api_result(owner, admission_id) == (expected['result'], expected['usage'])
    assert finish_result(authority_persistence(owner), epoch=owner.epoch, row=row, response='other', outcome='completed')[1] == REPLY
    with raw_holder(owner.persistence)._read_ctx() as conn:  # reading never rewrites the stored row
        assert conn.execute('SELECT value FROM state_meta WHERE key=?', (admission_result_key(admission_id),)).fetchone()[0] == old


def test_a_deleted_session_keeps_the_exact_retry_reply(owner):
    """Retirement drops the transcript copies; the reply itself must survive the new format."""
    seed_session(owner.persistence, 'gone', 'api_server')
    row, expected = _turn(owner, 'gone', 1, [])
    snap = owner.persistence.sessions.get('gone')
    owner.persistence.runtime.mutate(owner.epoch, principal_id='human', session_id='gone', request_id='del',
                                     command=parse_mutation('delete', {}), expected_revision=snap.runtime_revision,
                                     expected_generation=snap.runtime_generation, media_root=str(native_inputs_root()), owner=None)
    retired = admission_result(authority_persistence(owner), row['admission_id'])
    assert retired['result']['final_response'] == REPLY and retired['result']['messages'] == []
    assert retired['usage'] == expected['usage']
    # Retirement decodes before compacting: its row is what it kept from a pre-LC-9 row, byte for byte.
    transcript_fields = retired_result_fields()
    kept = {**expected, 'result': {**{k: v for k, v in expected['result'].items() if k not in transcript_fields},
                                   'messages': []}}
    with raw_holder(owner.persistence)._read_ctx() as conn:
        raw = conn.execute('SELECT value FROM state_meta WHERE key=?', (admission_result_key(row['admission_id']),)).fetchone()[0]
    assert raw == canonical_json(kept)


def test_every_raw_result_row_read_goes_through_the_decoder(owner, monkeypatch):
    """Delivery after settlement (finish_result) and retirement read stored rows too."""
    decode = result_decoder()
    seen = []

    def spy(text):
        seen.append(text)
        return decode(text)
    monkeypatch.setattr('persistence.sqlite.conversation._store.terminal.load_result', spy)
    monkeypatch.setattr('persistence.sqlite.authority._admission_owner.load_result', spy)
    seed_session(owner.persistence, 'gone', 'api_server')
    row, _expected = _turn(owner, 'gone', 1, [])
    assert finish_result(authority_persistence(owner), epoch=owner.epoch, row=row, response='other', outcome='completed')[1] == REPLY
    assert len(seen) == 1, 'finish_result read the stored row without load_result'
    snap = owner.persistence.sessions.get('gone')
    owner.persistence.runtime.mutate(owner.epoch, principal_id='human', session_id='gone', request_id='del',
                                     command=parse_mutation('delete', {}), expected_revision=snap.runtime_revision,
                                     expected_generation=snap.runtime_generation, media_root=str(native_inputs_root()), owner=None)
    assert len(seen) == 2, 'retirement read the stored row without load_result'


def _stored_round_trip(owner, result, request_id='r'):
    seed_session(owner.persistence, request_id, 'api_server')
    owner.persistence.admissions.admit(epoch=owner.epoch, principal_id='api', session_id=request_id,
                                       request_id=request_id, payload={'text': 'q'})
    row = admission_row(owner.persistence.admissions.claim(epoch=owner.epoch, session_id=request_id))
    expected = json.loads(canonical_json(_redacted(compact_result(result, user_message='q'))))
    retain_result(authority_persistence(owner), epoch=owner.epoch, row=row, result=result)
    return row['admission_id'], expected


def _result(*messages, **top):
    return {'result': {'final_response': REPLY, 'current_turn_user_idx': 0,
                       'messages': [{'role': 'user', 'content': 'q'}, *messages]}, 'usage': {}, **top}


_LEGACY = {'result': {'final_response': REPLY, '_messages_are_turn_suffix': True, 'messages': [
    {'role': 'tool', 'tool_call_id': 'c1', 'content': 'tool evidence', '_content_is_final_response': True},
    {'role': 'assistant', 'content': None, '_content_is_final_response': True},
    {'role': 'assistant', 'content': REPLY}]}, 'usage': {}}


@pytest.mark.parametrize('result, copies', [
    pytest.param(_result({'role': 'assistant', 'content': 'checking', 'tool_calls': [{'id': 'c'}]},
                         {'role': 'tool', 'tool_call_id': 'c', 'content': 'out'},
                         {'role': 'assistant', 'content': REPLY, 'reasoning': 'why'}), 1, id='reply-stored-once'),
    pytest.param(_result({'role': 'assistant', 'content': 'distinct', '_content_is_final_response': True}), 1,
                 id='distinct-reply-beside-an-old-marker-field'),
    pytest.param(_result({'role': 'assistant', 'content': REPLY, '_content_is_final_response': True}), 1,
                 id='old-marker-field-on-the-reply'),
    *(pytest.param(_result({'role': 'assistant', 'content': None}, _stored=theirs), 1, id=f'own-_stored-{n}')
      for n, theirs in enumerate(['not ours', {'v': 1, 'reply_ref': 0}, {'v': 1, 'raw': 'x'}])),
    pytest.param(_LEGACY, None, id='legacy-row-with-any-message-fields'),
])
def test_any_stored_row_reads_back_as_the_pre_change_shape(owner, result, copies):
    """Every row, new or written by an earlier release, decodes to the identical dict, key order
    included, before and after its session is deleted. Message fields are not format metadata,
    and a producer-built ``_stored`` is never taken for the envelope."""
    admission_id, expected = _stored_round_trip(owner, result)
    if copies is None:  # the row as an earlier release wrote it
        expected = result
        raw_holder(owner.persistence)._execute_write(lambda conn: conn.execute(
            'UPDATE state_meta SET value=? WHERE key=?', (json.dumps(result), admission_result_key(admission_id))))
    with raw_holder(owner.persistence)._read_ctx() as conn:
        raw = conn.execute('SELECT value FROM state_meta WHERE key=?', (admission_result_key(admission_id),)).fetchone()[0]
    assert copies is None or raw.count(REPLY) == copies
    assert json.dumps(admission_result(authority_persistence(owner), admission_id)) == json.dumps(expected)
    assert json.dumps(load_result(json.dumps(encode_result(expected)))) == json.dumps(expected)
    # Retirement rewrites the row (keys sorted) without its transcript copies; nothing else changes.
    snap = owner.persistence.sessions.get('r')
    owner.persistence.runtime.mutate(owner.epoch, principal_id='human', session_id='r', request_id='del',
                                     command=parse_mutation('delete', {}), expected_revision=snap.runtime_revision,
                                     expected_generation=snap.runtime_generation, media_root=str(native_inputs_root()), owner=None)
    transcript_fields = retired_result_fields()
    kept = json.loads(canonical_json({**expected, 'result': {
        **{k: v for k, v in expected['result'].items() if k not in transcript_fields}, 'messages': []}}))
    assert json.dumps(admission_result(authority_persistence(owner), admission_id)) == json.dumps(kept)

@pytest.mark.parametrize("compressed", [False, True], ids=["ordinary", "compressed"])
def test_repeated_prompt_preflight_timeout_excludes_prior_output(owner, monkeypatch, compressed):
    prompt = "repeat this request"
    prior_reply = {"role": "assistant", "content": "old answer", "message_uid": "old-reply"}
    history = [
        {"role": "user", "content": prompt, "message_uid": "old-user"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "old-call"}]},
        {"role": "tool", "tool_call_id": "old-call", "content": "old tool output"},
        prior_reply,
    ]
    guidance = "Preflight compression timed out"
    agent = SimpleNamespace(_current_turn_id="new", _current_turn_message_uid="new-user",
                            _current_turn_uids={"new-user"})
    monkeypatch.setattr("agent.agent_runtime_helpers.note_turn_persisted", lambda _agent: None)
    failed = export_current_turn_boundary(
        agent, _preflight_timeout_result(agent, RuntimeError(guidance), history), prompt,
    )
    if compressed:
        failed["_compressed"] = True

    seed_session(owner.persistence, "preflight", "api_server")
    store = authority_persistence(owner)
    store.admissions.admit(epoch=owner.epoch, principal_id="api", session_id="preflight",
                           request_id="timeout", payload={"text": prompt})
    row = admission_row(store.admissions.claim(epoch=owner.epoch, session_id="preflight"))
    settled, _ = finish_result(store, epoch=owner.epoch, row=row, response=guidance,
                               outcome="failed", result={"result": failed, "usage": {}})
    stored, _ = _settled_api_result(owner, row["admission_id"])

    assert settled["outcome"] == "failed"
    assert stored["failed"] is True and stored["final_response"] == guidance
    assert stored["messages"] == []
    assert failed["messages"] == history
    # Previously stored receipts may already have been compacted around the historical prompt.
    older_receipt = {
        **{k: v for k, v in stored.items() if k != "preflight_timeout"},
        "final_response": "Context compression timed out before it could commit while the request was still oversized.",
        "_messages_are_turn_suffix": True,
        "messages": [prior_reply],
    }
    for envelope in (failed, stored, older_receipt):
        assert APIServerAdapter._turn_transcript_messages(history, prompt, envelope) == []
        assert APIServerAdapter._build_response_conversation_history(history, prompt, envelope, guidance) == history
        start = APIServerAdapter._response_messages_turn_start_index(history, prompt, envelope)
        output = APIServerAdapter._extract_output_items(envelope, start_index=start)
        assert [item["type"] for item in output] == ["message"]
        assert output[0]["content"][0]["text"] == envelope["final_response"]


def test_overflow_recovery_timeout_preserves_current_turn_output():
    prompt = "repeat this request"
    history = [{"role": "user", "content": prompt, "message_uid": "old-user"},
               {"role": "assistant", "content": "old reply"}]
    current = [{"role": "user", "content": prompt, "message_uid": "new-user"},
               {"role": "assistant", "content": "current partial output", "message_uid": "new-reply"}]
    guidance = "Context compression timed out without reducing this conversation."
    agent = SimpleNamespace(_current_turn_id="new", _current_turn_message_uid="new-user",
                            _current_turn_uids={"new-user", "new-reply"})
    result = export_current_turn_boundary(agent, {
        "messages": history + current,
        "final_response": guidance,
        "failed": True,
        "partial": True,
        "api_calls": 2,
        "turn_exit_reason": "context_compression_timeout",
    }, prompt)
    stored = compact_result({"result": result}, user_message=prompt)["result"]

    assert result["current_turn_message_uid"] == "new-user"
    assert stored["messages"] == current[1:]
    wire = APIServerAdapter._turn_transcript_messages(history, prompt, stored)
    assert [item["content"] for item in wire] == ["current partial output"]
    assert APIServerAdapter._build_response_conversation_history(history, prompt, stored, guidance) == (
        history + [{"role": "user", "content": prompt}] + current[1:]
    )

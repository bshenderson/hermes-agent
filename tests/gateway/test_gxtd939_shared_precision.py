import pytest
from types import SimpleNamespace

from gateway.session_api_turn import api_execution, api_precision_dispatch, prepare_api_runtime

GEMMA = 'gemma4-31b-nvfp4-64k'


@pytest.mark.parametrize('busy, expected', [(False, GEMMA), (True, 'precision-default')])
def test_shared_worker_selects_before_dispatch(monkeypatch, busy, expected):
    from gateway.platforms import api_server_precision_availability as availability
    from gateway.platforms import api_server_precision_context as context
    probes = []

    def probe(url, model):
        probes.append(model)
        return {'available': model != GEMMA or not busy, 'context_length': 262144}

    monkeypatch.setattr(availability, 'probe_local', probe)
    monkeypatch.setattr(context, 'prepare_requirement', lambda *_: 1200)
    adapter = SimpleNamespace(_model_routes={},
                              _select_agent_runtime=lambda _, model, **kw: (model, None, None, None))
    token = api_execution.set({'adapter': adapter, 'settings': {}, 'profile': 'homelab-coordinator'})
    try:
        config = {'api_server': {'precision_elastic_first': True, 'precision_intent': 'responsive'}}
        model, _ = prepare_api_runtime('precision-responsive', {'base_url': 'http://127.0.0.1:8090/v1'}, config)
        assert model == expected
        assert probes == ([GEMMA, 'precision-default'] if busy else [GEMMA])
        agent = SimpleNamespace(model=model, request_overrides={'extra_body': {'existing': True}})
        config['model'] = {'max_tokens': 8192}
        with api_precision_dispatch(agent, 'case', [], config):
            assert agent.max_tokens == 8192
            body = agent.request_overrides['extra_body']
            assert body['homelab_queue_timeout_seconds'] == 0
            assert body['homelab_required_context'] == 1200
            assert body.get('homelab_precision_warm_only', False) is not busy
            assert agent._hermes_precision_no_replay is True
        assert agent.request_overrides == {'extra_body': {'existing': True}}
        assert not hasattr(agent, '_hermes_precision_no_replay')
    finally:
        api_execution.reset(token)


@pytest.mark.parametrize('settings', [{'session_model': GEMMA}, {'confirmed_runtime_lock': True},
                                     {'room_execution_policy': {'owner': 'room'}}])
def test_locked_shared_worker_never_probes(monkeypatch, settings):
    monkeypatch.setattr('gateway.platforms.api_server_precision_availability.probe_local',
                        lambda *a: pytest.fail('locked turn probed precision availability'))
    adapter = SimpleNamespace(_model_routes={},
                              _select_agent_runtime=lambda _, model, **kw: (model, None, None, None))
    token = api_execution.set({'adapter': adapter, 'settings': settings, 'profile': 'homelab-coordinator'})
    try:
        model, _ = prepare_api_runtime('precision-responsive', {'base_url': 'http://127.0.0.1:8090/v1'},
            {'api_server': {'precision_elastic_first': True, 'precision_intent': 'responsive'}})
        assert model == 'precision-responsive'
    finally:
        api_execution.reset(token)

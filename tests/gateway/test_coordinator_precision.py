from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway.platforms import coordinator_precision as routes
from gateway.platforms.api_server_precision_availability import AvailabilityRefused
from gateway.session_api_turn import api_execution, api_precision_dispatch, prepare_api_runtime

CONFIG = {'api_server': {'precision_elastic_first': True, 'precision_intent': 'responsive'}}
URL = 'http://127.0.0.1:8090/v1'


def prepare(monkeypatch, ready, *, settings=None, history=None, fresh=True, resume=False,
            content='local text', profile='homelab-coordinator', session_pin=None):
    adapter = SimpleNamespace(_model_routes={}, _select_agent_runtime=lambda _, model, **kw: (
        model, session_pin, kw['requested_model'], kw['requested_provider']))
    context = {'adapter': adapter, 'settings': settings or {}, 'profile': profile, 'content': content,
               'history': history, 'resume_unanswered': resume}
    token = api_execution.set(context)
    calls = []
    def probe(model):
        calls.append(model)
        return dict(available=model in ready, context_length=65536,
                    elastic_pin={'route_epoch': 'test'} if model == routes.ELASTIC else None)
    monkeypatch.setattr(routes, 'observe', probe)
    try:
        result, _ = prepare_api_runtime(routes.ELASTIC, {'base_url': URL}, CONFIG, fresh=fresh)
        return result, context, calls
    finally:
        api_execution.reset(token)


@pytest.mark.parametrize('selected,expected', [(routes.ELASTIC,[routes.ELASTIC]),
    (routes.H48,[routes.ELASTIC,routes.H48]), (routes.BOLT,list(routes.ROUTES))])
def test_shared_caller_selects_and_binds(monkeypatch, selected, expected):
    model, context, calls = prepare(monkeypatch, {selected})
    assert model == selected and calls == expected
    token = api_execution.set(context)
    agent = SimpleNamespace(model=model, max_tokens=8192, request_overrides={})
    monkeypatch.setattr('gateway.platforms.api_server_precision_context.prepare_requirement', lambda *_: 65536)
    try:
        with api_precision_dispatch(agent, 'case', [], CONFIG):
            body = agent.request_overrides['extra_body']
            assert agent._hermes_precision_no_replay and agent._hermes_precision_context_window == 65536
            assert body['homelab_queue_timeout_seconds'] == 0 and body['homelab_required_context'] == 65536
            assert ('homelab_elastic_worker' in body) == (model == routes.ELASTIC)
        assert agent.request_overrides == {}
    finally:
        api_execution.reset(token)


@pytest.mark.parametrize('options',[{'fresh':False},{'history':[{'role':'assistant','content':'done'}]},
    {'resume':True},{'session_pin':{'model':routes.ELASTIC}},{'settings':{'requested_model':routes.ELASTIC}},
    {'settings':{'confirmed_runtime_lock':True}},{'settings':{'session_model':routes.ELASTIC}},
    {'settings':{'requested_provider':'custom:test'}},{'profile':'homelab-coding'},
    {'content':[{'type':'image_url'}]}])
def test_only_fresh_unpinned_text(monkeypatch, options):
    assert prepare(monkeypatch, {routes.H48}, **options)[2] == []


def test_all_busy_defers(monkeypatch):
    with pytest.raises(AvailabilityRefused, match='No model or tools dispatched'):
        prepare(monkeypatch, set())


def test_displaced_spark_and_wrong_lease(monkeypatch):
    snapshot = {'ok':True, 'model_status':'served', 'public_model':routes.H48,
                'backend':'sparky-node1','model':'other','context_length':262144}
    get = Mock(return_value={'runtime':snapshot})
    monkeypatch.setattr(routes, '_local_json', get)
    assert not routes.observe(routes.H48)['available']
    assert get.call_count == 1
    snapshot['model'] = routes.ROUTES[routes.H48][1]
    decision = {'decision':'admitted', 'backend':'sparky-node1','public_model':routes.H48,
                'backend_model':snapshot['model'], 'serialize_group':'other'}
    get.side_effect = [{'runtime':snapshot},{'admission':decision,'scheduler':{'admitted':True}}]
    assert not routes.observe(routes.H48)['available']


def test_direct_constructor_keeps_first_observation(monkeypatch):
    import gateway.run as gateway
    from gateway.platforms import api_server_precision_availability as availability
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.config import PlatformConfig
    from hermes_cli import tools_config
    import run_agent

    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(gateway, '_resolve_runtime_agent_kwargs', lambda: {'provider':'custom','base_url':URL})
    monkeypatch.setattr(gateway, '_resolve_gateway_model', lambda: routes.ELASTIC)
    monkeypatch.setattr(gateway, '_load_gateway_config', lambda: CONFIG)
    monkeypatch.setattr(gateway.GatewayRunner, '_load_reasoning_config', lambda _: None)
    monkeypatch.setattr(gateway, '_checkpoint_agent_kwargs', lambda _: {})
    monkeypatch.setattr(tools_config, '_get_platform_tools', lambda *_: [])
    monkeypatch.setattr(adapter, '_ensure_store', lambda: None)
    monkeypatch.setattr(run_agent, 'AIAgent', lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr('gateway.platforms.api_server_precision_context.prepare_requirement', lambda *_: 1234)
    observed = Mock(side_effect=[{'available':False},{'available':True,'context_length':65536}])
    monkeypatch.setattr(availability, 'probe_local', observed)
    agent = adapter._create_agent(precision_elastic_eligible=True, precision_availability_eligible=True,
                                  precision_availability_profile='homelab-coordinator', precision_context=('text',[]))
    assert agent.max_tokens == routes.OUTPUT_RESERVE
    assert agent.model == routes.H48 and observed.call_count == 2
    assert agent.request_overrides['extra_body'] == {'homelab_required_context':1234,'homelab_queue_timeout_seconds':0}
    assert agent._hermes_precision_no_replay and agent.fallback_model is None

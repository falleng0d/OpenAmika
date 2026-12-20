import copy
import json
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'payload'))
from f_openrouter import (OpenRouterClient, OpenRouterError, embedding_config, load_catalog,
                          role_config, make_chat_body, estimate_reservation, normalize_usage)

CATALOG = load_catalog(ROOT / 'config' / 'openrouter_models.json')
MESSAGES = [{'role': 'system', 'content': 'Native persona'}, {'role': 'user', 'content': 'Hello'}]


class Response:
    def __init__(self, data=None, events=None, fail=None, close_fail=False):
        self.data, self.events, self.fail = data, events, fail
        self.closed, self.close_fail = False, close_fail

    def raise_for_status(self):
        if self.fail:
            raise self.fail

    def json(self):
        return self.data

    def iter_lines(self, decode_unicode=True):
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield 'data: ' + (event if isinstance(event, str) else json.dumps(event))
            yield ''

    def close(self):
        self.closed = True
        if self.close_fail:
            raise OSError('fake close failure')


class HTTP:
    def __init__(self, response):
        self.response, self.posts = response, []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self.response


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.cfg = role_config(CATALOG, 'deepseek/deepseek-v4-flash-0731', 'surface')
        self.usage = {'prompt_tokens': 100, 'completion_tokens': 10, 'cost': 0.00001,
                      'prompt_tokens_details': {'cached_tokens': 25, 'cache_write_tokens': 5},
                      'completion_tokens_details': {'reasoning_tokens': 6},
                      'cost_details': {'upstream_inference_cost': .004}}

    def client(self, response, before=None, sink=None):
        self.receipts, self.requests = [], []
        def reserve(request):
            self.requests.append(request)
            return 'reserved'
        http = HTTP(response)
        client = OpenRouterClient(http, 'fake-not-a-key', before or reserve,
                                  lambda handle, receipt: self.receipts.append((handle, receipt)), event_sink=sink)
        return client, http

    def response(self, usage=None, provider='DeepInfra'):
        return {'id': 'gen-test', 'model': self.cfg['model_id'], 'provider': provider,
                'usage': self.usage if usage is None else usage,
                'choices': [{'message': {'content': 'Actual speech', 'reasoning': 'Private analysis'}, 'finish_reason': 'stop'}]}

    def stream_events(self):
        return [{'id': 'gen-test', 'model': self.cfg['model_id'], 'provider': 'DeepInfra',
                 'choices': [{'delta': {'reasoning': 'Never speak this', 'reasoning_details': [{'text': 'Private'}]}}]},
                {'choices': [{'delta': {'content': 'reply: hello'}}]},
                {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
                {'choices': [], 'usage': self.usage}, '[DONE]']

    def test_provider_pinned_no_fallback_bounded_price(self):
        body = make_chat_body(self.cfg, MESSAGES)
        self.assertEqual(body['provider']['only'], ['deepinfra/fp8'])
        self.assertFalse(body['provider']['allow_fallbacks'])
        self.assertTrue(body['provider']['require_parameters'])
        self.assertEqual(body['provider']['quantizations'], ['fp8'])
        self.assertEqual(body['provider']['max_price']['prompt'], .06)
        self.assertEqual(body['reasoning'], {'enabled': False, 'exclude': True})
        self.assertEqual(body['max_tokens'], 1024)

    def test_always_thinking_gets_low_and_larger_total_cap(self):
        config = role_config(CATALOG, 'z-ai/glm-5.3-flash', 'deep')
        self.assertEqual(config['reasoning'], {'effort': 'low', 'exclude': True})
        self.assertEqual(config['max_tokens'], 8192)
        with self.assertRaises(ValueError):
            role_config(CATALOG, 'z-ai/glm-5.3-flash', 'surface', reasoning_enabled=False)

    def test_unknown_unpriced_and_unsupported_schema_rejected(self):
        with self.assertRaises(ValueError):
            role_config(CATALOG, 'unreviewed/model', 'deep')
        bad = copy.deepcopy(CATALOG)
        del bad[self.cfg['model_id']]['usd_per_million_tokens']['prompt']
        with self.assertRaises(ValueError):
            role_config(bad, self.cfg['model_id'], 'surface')
        with self.assertRaises(ValueError):
            role_config(CATALOG, 'qwen/qwen3.7-flash', 'memory_write')

    def test_schema_auto_for_memory_and_quote_fields_required(self):
        config = role_config(CATALOG, self.cfg['model_id'], 'memory_extraction')
        body = make_chat_body(config, MESSAGES, stream=False)
        schema = body['response_format']['json_schema']
        self.assertTrue(schema['strict'])
        self.assertIn('quotes', schema['schema']['properties']['facts']['items']['required'])

    def test_non_reasoning_models_receive_no_thinking_parameter(self):
        config = role_config(CATALOG, 'qwen/qwen3-235b-a22b-2507', 'surface')
        self.assertNotIn('reasoning', make_chat_body(config, MESSAGES))

    def test_reservation_includes_largest_clock_or_context_tier(self):
        # Catalog-driven (the snapshot's absolute prices move between research passes):
        # a single-tier row reserves at exactly its listed price; a tiered row (clock /
        # context discounts) reserves at the LARGEST tier, at or above the listed price.
        config = role_config(CATALOG, 'deepseek/deepseek-v4.1-flash', 'surface')
        listed = CATALOG['deepseek/deepseek-v4.1-flash']['usd_per_million_tokens']
        self.assertAlmostEqual(config['max_price']['prompt'], listed['prompt'])
        self.assertAlmostEqual(config['max_price']['completion'], listed['completion'])
        qwen = role_config(CATALOG, 'qwen/qwen3.7-flash', 'surface')
        qlisted = CATALOG['qwen/qwen3.7-flash']['usd_per_million_tokens']
        self.assertGreaterEqual(qwen['max_price']['prompt'], qlisted['prompt'])
        self.assertGreaterEqual(qwen['reservation_input_rate'], qwen['max_price']['prompt'])
        self.assertGreater(estimate_reservation(config, make_chat_body(config, MESSAGES)), 0)

    def test_size_and_output_caps_reject_before_any_network(self):
        with self.assertRaises(ValueError):
            role_config(CATALOG, self.cfg['model_id'], 'surface', max_tokens=9000)
        with self.assertRaises(ValueError):
            make_chat_body(self.cfg, [{'role': 'user', 'content': 'x'*120001}])

    def test_cost_not_upstream_or_reasoning_doublecount(self):
        result = normalize_usage(self.usage)
        self.assertTrue(result['complete'])
        self.assertEqual(result['cost_usd'], .00001)
        self.assertEqual(result['tokens']['total_tokens'], 110)
        self.assertEqual(result['tokens']['input_uncached_tokens'], 70)

    def test_missing_nan_negative_and_boolean_cost_are_unknown(self):
        for bad in (None, float('nan'), -1, True, '0.01'):
            with self.subTest(bad=bad):
                result = normalize_usage(dict(self.usage, cost=bad))
                self.assertFalse(result['complete'])
                self.assertIsNone(result['cost_usd'])
        self.assertEqual(normalize_usage(dict(self.usage, cost=0))['cost_usd'], 0)

    def test_observed_reasoning_count_conventions_are_warnings_not_false_failures(self):
        for reasoning,completion in ((485,299),(307,219),(173,149)):
            with self.subTest(reasoning=reasoning,completion=completion):
                usage={'prompt_tokens':8000,'completion_tokens':completion,'total_tokens':8000+completion,
                       'completion_tokens_details':{'reasoning_tokens':reasoning},'cost':.00001}
                normalized=normalize_usage(usage)
                self.assertTrue(normalized['complete'])
                self.assertEqual(normalized['cost_usd'],.00001)
                self.assertEqual(normalized['tokens']['total_tokens'],8000+completion)
                self.assertEqual(normalized['tokens']['output_tokens'],completion)
                self.assertEqual(normalized['tokens']['reasoning_tokens'],reasoning)
                self.assertIn('reasoning_count_exceeds_completion_provider_convention',normalized['warnings'])
                client,_=self.client(Response(data=self.response(usage=usage)))
                answer=client.complete(self.cfg,MESSAGES)
                self.assertEqual(answer['receipt']['status'],'complete')
                self.assertEqual(answer['receipt']['raw_usage'],usage)
                self.assertEqual(answer['text'],'Actual speech')

    def test_stream_drains_usage_after_finish_and_hides_reasoning(self):
        archive = []
        response = Response(events=self.stream_events())
        client, http = self.client(response, sink=archive.append)
        result = ''.join(client.stream(self.cfg, MESSAGES, speech_probe=lambda text: 'hello' in text))
        self.assertEqual(result, 'reply: hello')
        self.assertEqual(len(http.posts), 1)
        self.assertEqual(len(self.receipts), 1)
        receipt = self.receipts[0][1]
        self.assertEqual(receipt['status'], 'complete')
        self.assertEqual(receipt['raw_usage'], self.usage)
        self.assertEqual(receipt['request_id'], 'gen-test')
        self.assertIsNotNone(receipt['timing']['first_speech_s'])
        self.assertGreaterEqual(receipt['timing']['first_content_s'], receipt['timing']['first_event_s'])
        self.assertIn('Never speak this', json.dumps(archive))
        self.assertNotIn('Never speak this', receipt['content'])
        self.assertTrue(response.closed)

    def test_before_hook_budget_failure_prevents_network(self):
        def denied(request):
            raise ValueError('budget denied')
        client, http = self.client(Response(data=self.response()), before=denied)
        with self.assertRaises(ValueError):
            client.complete(self.cfg, MESSAGES)
        self.assertEqual(http.posts, [])
        self.assertEqual(self.receipts, [])

    def test_generator_close_marks_cancelled_and_holds_unknown_cost(self):
        client, http = self.client(Response(events=self.stream_events()))
        stream = client.stream(self.cfg, MESSAGES)
        self.assertEqual(next(stream), 'reply: hello')
        stream.close()
        self.assertEqual(self.receipts[0][1]['status'], 'cancelled')
        self.assertIsNone(self.receipts[0][1]['cost_usd'])
        self.assertEqual(len(http.posts), 1)

    def test_stream_error_no_retry_and_records_partial(self):
        events = self.stream_events()[:2]+[TimeoutError('timed out')]
        client, http = self.client(Response(events=events))
        with self.assertRaises(TimeoutError):
            list(client.stream(self.cfg, MESSAGES))
        self.assertEqual(len(http.posts), 1)
        self.assertEqual(self.receipts[0][1]['status'], 'unknown')
        self.assertEqual(self.receipts[0][1]['content'], 'reply: hello')

    def test_missing_tail_does_not_claim_complete(self):
        client, _ = self.client(Response(events=self.stream_events()[:-2]+['[DONE]']))
        with self.assertRaises(OpenRouterError):
            list(client.stream(self.cfg, MESSAGES))
        self.assertEqual(self.receipts[0][1]['status'], 'unknown')

    def test_provider_mismatch_accounts_charge_but_fails_closed(self):
        client, _ = self.client(Response(data=self.response(provider='Unapproved Provider')))
        with self.assertRaises(OpenRouterError):
            client.complete(self.cfg, MESSAGES)
        self.assertEqual(self.receipts[0][1]['cost_usd'], .00001)
        self.assertIn('provider_mismatch', self.receipts[0][1]['issues'])

    def test_close_failure_cannot_erase_accounting(self):
        client, _ = self.client(Response(data=self.response(), close_fail=True))
        result = client.complete(self.cfg, MESSAGES)
        self.assertEqual(result['text'], 'Actual speech')
        self.assertEqual(len(self.receipts), 1)

    def test_token_truncation_is_billable_and_flagged(self):
        data = self.response()
        data['choices'][0]['finish_reason'] = 'length'
        client, _ = self.client(Response(data=data))
        result = client.complete(self.cfg, MESSAGES)
        self.assertEqual(result['receipt']['status'], 'complete')
        self.assertTrue(result['receipt']['truncated'])

    def test_embedding_reorders_and_normalizes_exact_dimensions(self):
        config = embedding_config({'model_id':'google/gemini-embedding-2', 'provider_tag':'google-ai-studio',
                                  'provider_name':'Google AI Studio', 'usd_per_million_tokens':{'prompt':.2,'completion':0}})
        data = {'model': config['model_id'], 'data': [{'index':1,'embedding':[0.,2.]+[0.]*766},
                                                     {'index':0,'embedding':[3.]+[0.]*767}],
                'usage':{'prompt_tokens':12,'total_tokens':12,'cost':.0000024}}
        client, http = self.client(Response(data=data))
        result = client.embed(config, ['task: query | hello','title: historical | past'])
        self.assertEqual(result['vectors'][0][0], 1)
        self.assertEqual(result['vectors'][1][1], 1)
        self.assertTrue(http.posts[0][0].endswith('/embeddings'))
        self.assertEqual(result['receipt']['usage']['tokens']['output_tokens'], 0)

    def test_embedding_missing_cost_is_unknown_not_zero(self):
        config = embedding_config({'model_id':'google/gemini-embedding-2', 'provider_tag':'google',
                                  'usd_per_million_tokens':{'prompt':.2}})
        client, _ = self.client(Response(data={'model': config['model_id'],
            'data':[{'index':0,'embedding':[1.]+[0.]*767}], 'usage':{'prompt_tokens':5,'total_tokens':5}}))
        with self.assertRaises(OpenRouterError):
            client.embed(config, ['hello'])
        self.assertIsNone(self.receipts[0][1]['cost_usd'])

    def test_embedding_context_is_per_item_not_whole_batch(self):
        config = embedding_config({'model_id':'google/gemini-embedding-2', 'provider_tag':'google-vertex/us',
            'provider_name':'Google','quantization':'unknown','endpoint_context_tokens':8192,
            'usd_per_million_tokens':{'prompt':.2,'completion':0}})
        data={'model':config['model_id'], 'data':[{'index':i,'embedding':[1.]+[0.]*767} for i in range(8)],
              'usage':{'prompt_tokens':30000,'cost':.006}}
        client,http=self.client(Response(data=data))
        result=client.embed(config,['x'*6000]*8)
        self.assertEqual(len(result['vectors']),8)
        route=http.posts[0][1]['json']['provider']
        self.assertNotIn('require_parameters',route)
        self.assertNotIn('quantizations',route)
        self.assertEqual(route['only'],['google-vertex/us'])
        self.assertFalse(route['allow_fallbacks'])

    def test_embedding_body_limit_refused_before_reservation(self):
        config=embedding_config({'model_id':'google/gemini-embedding-2','provider_tag':'google',
            'endpoint_context_tokens':8192,'usd_per_million_tokens':{'prompt':.2}})
        client,http=self.client(Response())
        with self.assertRaises(ValueError):
            client.embed(config,['x'*120001])
        self.assertEqual(self.requests,[])
        self.assertEqual(http.posts,[])

    def test_utf8_budget_upper_bound_does_not_claim_actual_context_tokens(self):
        config=role_config(CATALOG,'minimax/minimax-m2-her','surface')
        config['endpoint_context_tokens']=32768
        messages=[{'role':'user','content':'你'*15000}]
        body=make_chat_body(config,messages)
        self.assertGreater(len(json.dumps(body,ensure_ascii=False).encode('utf-8')),32768)
        self.assertGreater(estimate_reservation(config,body),0)
        config['endpoint_context_tokens']=config['max_tokens']
        with self.assertRaises(ValueError):
            make_chat_body(config,messages)


def endpoint(tag, name, quantization='fp8', prompt=.3, completion=.9, **more):
    """A reviewed fallback endpoint as the catalog writes one."""
    row = {'provider_tag': tag, 'provider_name': name, 'quantization': quantization,
           'endpoint_context_tokens': 200000, 'endpoint_max_completion_tokens': 65536,
           'usd_per_million_tokens': {'prompt': prompt, 'completion': completion},
           'supported_parameters': ['reasoning', 'max_tokens', 'response_format', 'structured_outputs'],
           'structured_outputs_advertised': True}
    row.update(more)
    return row


class FallbackRouteTests(unittest.TestCase):
    """A catalog row may name more reviewed endpoints of its model (fallback_endpoints): they stand behind the pinned
    one, in their order, and nothing outside the list is ever asked."""
    MODEL = 'deepseek/deepseek-v4-flash-0731'

    def catalog(self, *fallbacks):
        catalog = copy.deepcopy(CATALOG)
        catalog[self.MODEL]['fallback_endpoints'] = list(fallbacks)
        return catalog

    def complete(self, config, provider):
        receipts = []
        data = {'id': 'gen-test', 'model': config['model_id'], 'provider': provider,
                'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'cost': .00001},
                'choices': [{'message': {'content': 'Actual speech'}, 'finish_reason': 'stop'}]}
        client = OpenRouterClient(HTTP(Response(data=data)), 'fake-not-a-key', lambda request: 'reserved',
                                  lambda handle, receipt: receipts.append(receipt))
        try:
            client.complete(config, MESSAGES)
        except OpenRouterError:
            pass
        return receipts[0]

    def test_the_memory_writer_is_not_left_to_one_provider(self):
        row = CATALOG['z-ai/glm-5.3']
        rows = [row] + row['fallback_endpoints']
        config = role_config(CATALOG, 'z-ai/glm-5.3', 'memory_write')
        route = make_chat_body(config, MESSAGES, stream=False)['provider']
        self.assertEqual(route['only'], [r['provider_tag'] for r in rows])
        self.assertEqual(route['order'], route['only'])
        self.assertFalse(route['allow_fallbacks'])            # OpenRouter may not leave the reviewed list
        self.assertTrue(route['require_parameters'])
        providers = [tag.split('/')[0] for tag in route['only']]
        self.assertEqual(len(set(providers)), len(providers), 'each endpoint at another provider')
        self.assertGreaterEqual(len(providers), 3)
        self.assertNotIn('baidu/fp8', route['only'])         # it left OpenRouter in November 2026
        self.assertTrue(all(r['structured_outputs_advertised'] for r in rows))
        for part in ('prompt', 'completion'):
            self.assertEqual(route['max_price'][part], max(r['usd_per_million_tokens'][part] for r in rows))
        self.assertEqual(route['quantizations'], list(dict.fromkeys(r['quantization'] for r in rows)))

    def test_a_row_without_fallbacks_is_pinned_to_its_one_endpoint(self):
        config = role_config(CATALOG, self.MODEL, 'surface')
        self.assertEqual(config['fallbacks'], [])
        route = make_chat_body(config, MESSAGES)['provider']
        self.assertEqual((route['only'], route['order'], route['quantizations']), (['deepinfra/fp8'], ['deepinfra/fp8'], ['fp8']))

    def test_fallbacks_stand_behind_the_pinned_endpoint_in_their_order(self):
        catalog = self.catalog(endpoint('second/fp4', 'Second', 'fp4', prompt=.5, completion=2.5, endpoint_context_tokens=64000),
                               endpoint('third/fp8', 'Third', prompt=.02, completion=.05,
                                        usd_per_million_tokens={'prompt': .02, 'completion': .05, 'input_cache_write': .9}))
        alone = role_config(CATALOG, self.MODEL, 'surface')
        config = role_config(catalog, self.MODEL, 'surface')
        route = make_chat_body(config, MESSAGES)['provider']
        self.assertEqual(route['only'], ['deepinfra/fp8', 'second/fp4', 'third/fp8'])
        self.assertEqual(route['order'], route['only'])
        self.assertEqual(route['quantizations'], ['fp8', 'fp4'])
        self.assertFalse(route['allow_fallbacks'])
        # one request may be answered by any of them: the ceiling and the reservation are the dearest's
        self.assertEqual((route['max_price']['prompt'], route['max_price']['completion']), (.5, 2.5))
        self.assertEqual(config['reservation_input_rate'], .9)                    # the third's cache-write price
        self.assertEqual(config['endpoint_context_tokens'], 64000)                # the smallest context of the three
        self.assertEqual(config['provider_tag'], 'deepinfra/fp8')                 # receipts still name the pinned one
        body = make_chat_body(config, MESSAGES)
        self.assertGreater(estimate_reservation(config, body), estimate_reservation(alone, make_chat_body(alone, MESSAGES)))
        self.assertEqual(alone['max_price']['prompt'], CATALOG[self.MODEL]['usd_per_million_tokens']['prompt'])

    def test_an_endpoint_of_unknown_quantization_leaves_the_filter_to_the_tags(self):
        config = role_config(self.catalog(endpoint('second', 'Second', 'unknown')), self.MODEL, 'surface')
        route = make_chat_body(config, MESSAGES)['provider']
        self.assertEqual(route['only'], ['deepinfra/fp8', 'second'])
        self.assertNotIn('quantizations', route)              # the filter would leave the second endpoint out

    def test_a_fallback_that_cannot_serve_the_role_is_left_out_of_its_route(self):
        catalog = self.catalog(
            endpoint('noschema/fp8', 'No Schema', structured_outputs_advertised=False),
            endpoint('nothinking/fp8', 'No Thinking', supported_parameters=['max_tokens', 'response_format', 'structured_outputs']),
            endpoint('short/fp8', 'Short', endpoint_max_completion_tokens=512),
            endpoint('fine/fp8', 'Fine'))
        tags = lambda role, **kw: [f['provider_tag'] for f in role_config(catalog, self.MODEL, role, **kw)['fallbacks']]
        # the row sends a thinking control (off for these roles): an endpoint without it cannot take the request
        self.assertEqual(tags('surface'), ['noschema/fp8', 'fine/fp8'])           # 1024 tokens are too many for "short"
        self.assertEqual(tags('surface', max_tokens=256), ['noschema/fp8', 'short/fp8', 'fine/fp8'])
        self.assertEqual(tags('memory_write', max_tokens=256), ['short/fp8', 'fine/fp8'])     # the strict schema is needed
        plain = copy.deepcopy(CATALOG)                        # a model that is sent no thinking control at all
        plain['qwen/qwen3-235b-a22b-2507']['fallback_endpoints'] = [
            endpoint('nothinking/fp8', 'No Thinking', supported_parameters=['max_tokens'])]
        config = role_config(plain, 'qwen/qwen3-235b-a22b-2507', 'surface')
        self.assertEqual([f['provider_tag'] for f in config['fallbacks']], ['nothinking/fp8'])
        # an endpoint left out does not lift the ceiling either
        dear = self.catalog(endpoint('noschema/fp8', 'No Schema', prompt=9., completion=9., structured_outputs_advertised=False))
        self.assertEqual(role_config(dear, self.MODEL, 'memory_write')['max_price']['prompt'],
                         CATALOG[self.MODEL]['usd_per_million_tokens']['prompt'])
        self.assertEqual(role_config(dear, self.MODEL, 'surface')['max_price']['prompt'], 9.)

    def test_an_answer_from_a_fallback_is_accepted_and_one_from_elsewhere_still_fails_closed(self):
        config = role_config(self.catalog(endpoint('second/fp4', 'Second Cloud', 'fp4')), self.MODEL, 'surface')
        for provider in ('DeepInfra', 'Second Cloud', 'second'):
            receipt = self.complete(config, provider)
            self.assertEqual((receipt['status'], receipt['issues'], receipt['actual_provider']), ('complete', [], provider))
            self.assertEqual(receipt['requested_provider_tag'], 'deepinfra/fp8')
        receipt = self.complete(config, 'Unapproved Provider')
        self.assertEqual(receipt['status'], 'unknown')
        self.assertIn('provider_mismatch', receipt['issues'])
        self.assertEqual(receipt['cost_usd'], .00001)         # its charge is still accounted
        # without the fallback in the catalog, the same provider is a stranger
        self.assertIn('provider_mismatch', self.complete(role_config(CATALOG, self.MODEL, 'surface'), 'Second Cloud')['issues'])

    def test_a_charge_at_the_dearest_endpoints_price_is_within_the_reservation(self):
        config = role_config(self.catalog(endpoint('second/fp4', 'Second', 'fp4', prompt=6., completion=30.)), self.MODEL, 'surface')
        body = make_chat_body(config, MESSAGES)
        charge = (2000 * 6. + body['max_tokens'] * 30.) / 1e6       # a long prompt and a full answer at the second's price
        self.assertGreater(estimate_reservation(config, body), charge)
        alone = role_config(CATALOG, self.MODEL, 'surface')
        self.assertLess(estimate_reservation(alone, make_chat_body(alone, MESSAGES)), charge)

    def test_a_broken_fallback_list_is_refused_when_the_route_is_built(self):
        good = endpoint('second/fp4', 'Second')
        for broken in ('second/fp4', {'second/fp4': good}, [good, 'third'], [good, dict(good)],
                       [endpoint('deepinfra/fp8', 'The pinned one again')], [endpoint('', 'No tag')],
                       [endpoint('free/fp8', 'Free', completion=0)],
                       [{k: v for k, v in good.items() if k != 'usd_per_million_tokens'}]):
            catalog = copy.deepcopy(CATALOG)
            catalog[self.MODEL]['fallback_endpoints'] = broken
            with self.assertRaises(ValueError, msg=repr(broken)[:80]):
                role_config(catalog, self.MODEL, 'surface')


if __name__ == '__main__':
    unittest.main()

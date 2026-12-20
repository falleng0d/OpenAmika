import contextlib
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'payload'))
from f_memory import MemoryRuntime
from f_openrouter import load_catalog
from f_roles import install_roles, ROLES, NATIVE_KEYS
from f_usage import UsageMeter
from test_f_openrouter import Response


class HTTP:
    def __init__(self):
        self.responses, self.calls = [], []
    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'config').mkdir()
        shutil.copyfile(ROOT/'config/openrouter_models.json', self.root/'config/openrouter_models.json')
        self.document = {'version':1, 'options':{}, 'selections':{}}
        for role in ROLES:
            self.document['options'][role] = [
                {'key':'native:'+NATIVE_KEYS[role], 'native_key':NATIVE_KEYS[role], 'name':'Native'},
                {'key':'or:'+role, 'model_id':'deepseek/deepseek-v4-flash-0731', 'name':'Reviewed '+role}]
            self.document['selections'][role] = 'or:'+role
        self.save()
        self.memory = MemoryRuntime(self.root/'memory_f/live', lambda events, chunk: {'native':True},
                                    lambda texts, task: [[1.]+[0.]*767 for t in texts])
        self.meter = UsageMeter(self.root/'memory_f/usage.sqlite', {'models':{}}, budget_usd=1)
        self.http = HTTP()
        self.local = threading.local()
        self.g = {'AVAILABLE_MODELS':{key:{'name':key,'provider':'native','model':key} for key in NATIVE_KEYS.values()},
                  '_ws_active_lock':threading.RLock(), '_ws_active':{}, '_thinking_inflight':0,
                  'http_requests':self.http, 'OPENROUTER_KEY':'fake-key',
                  '_pick_stream':lambda p,c,**kw:iter(['native']),
                  '_openai_messages':lambda p,**kw:[{'role':'system','content':p.get('system','')},
                                                   {'role':'user','content':p['user_content']}],
                  '_extract_surface_fields':lambda raw:{'mode':'think' if 'mode: think' in raw else 'say','status':'ok'},
                  'parse_surface_response':lambda raw:[{'speech':raw.split('reply: ')[-1]}],
                  'parse_response':lambda raw:[{'speech':'hello' if 'hello' in raw else ''}]}
        @contextlib.contextmanager
        def scope(phase, turn_id='', **kwargs):
            yield
        self.scope = scope
        self.manager = None

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def save(self):
        (self.root/'config/llm_roles.json').write_text(json.dumps(self.document),encoding='utf-8')

    def install(self):
        self.manager = install_roles(self.g,self.root,self.memory,self.meter,self.scope,self.local,{})
        return self.manager

    def data(self, content, *, stream=False):
        usage={'prompt_tokens':100,'completion_tokens':20,'cost':.00001}
        if stream:
            return Response(events=[{'id':'gen-1','model':'deepseek/deepseek-v4-flash-0731','provider':'DeepInfra',
                                     'choices':[{'delta':{'content':content}}]},
                                    {'choices':[{'finish_reason':'stop','delta':{}}]},
                                    {'usage':usage,'choices':[]}, '[DONE]'])
        return Response(data={'id':'gen-1','model':'deepseek/deepseek-v4-flash-0731','provider':'DeepInfra',
                              'choices':[{'message':{'content':content},'finish_reason':'stop'}],'usage':usage})

    def test_install_has_no_calls_and_populates_defaults(self):
        manager=self.install()
        self.assertEqual(self.http.calls,[])
        self.assertEqual(self.g['DEFAULT_SURFACE_MODEL'],'or:surface')
        self.assertEqual(self.g['DEFAULT_DEEP_MODEL'],'or:deep')
        self.assertEqual(self.g['DEFAULT_THINKING_MODEL'],'or:reflection')
        self.assertEqual(set(manager.get()['options']),set(ROLES))

    def test_the_model_list_names_the_endpoints_behind_the_pinned_one(self):
        self.document['options']['memory_write'].append({'key': 'or:writer', 'model_id': 'z-ai/glm-5.3', 'name': 'Writer'})
        self.save()
        listed = {item['key']: item for item in self.install().get()['options']['memory_write']}
        row = load_catalog(ROOT/'config/openrouter_models.json')['z-ai/glm-5.3']
        self.assertEqual(listed['or:writer']['provider'], row['provider_tag'])
        self.assertEqual(listed['or:writer']['fallback_providers'], [r['provider_tag'] for r in row['fallback_endpoints']])
        self.assertEqual(listed['or:memory_write']['fallback_providers'], [])

    def test_selection_is_whitelisted_atomic_and_persistent(self):
        manager=self.install()
        choices={role:'native:'+NATIVE_KEYS[role] for role in ROLES}
        manager.set(choices)
        self.assertEqual(self.g['DEFAULT_SURFACE_MODEL'],'grok-4.3-fast')
        self.assertEqual(json.loads((self.root/'config/llm_roles.json').read_text())['selections'],choices)
        with self.assertRaises(ValueError):
            manager.set(dict(choices, surface='arbitrary:model'))
        self.assertEqual(manager.get()['selections'],choices)

    def test_busy_conversation_and_memory_queue_reject_switch(self):
        manager=self.install()
        self.g['_ws_active']['turn']={}
        with self.assertRaises(RuntimeError):
            manager.set(manager.selections)
        self.g['_ws_active'].clear()
        self.memory.archive({'id':'x','time':'2026-09-26T10:00:00','user':'Remember Nessa','assistant':'Okay'})
        with self.assertRaises(RuntimeError):
            manager.set(manager.selections)

    def test_surface_uses_content_only_and_actual_meter_cost(self):
        self.install()
        self.http.responses.append(self.data('status: ok\nmode: say\nreply: hello',stream=True))
        text=''.join(self.g['_pick_stream']({'user_content':'Hi','_f_phase':'surface','_f_turn_id':'turn-a'},
                                           self.g['AVAILABLE_MODELS']['or:surface']))
        self.assertIn('reply: hello',text)
        summary=self.meter.summary()
        self.assertAlmostEqual(summary['priced_known_usd'],.00001)
        receipt=summary['recent_requests'][0]
        self.assertEqual(receipt['phase'],'surface')
        self.assertEqual(receipt['turn_id'],'turn-a')
        self.assertEqual(receipt['provider'],'openrouter')
        archived=json.loads(next((self.root/'memory_f/openrouter_receipts').glob('*.json')).read_text())
        self.assertIsNotNone(archived['timing']['first_speech_s'])

    def test_think_mode_filler_counts_as_surface_speech(self):
        # CONTRACT C14 (PromptOptimized): a think-mode filler is spoken, so it is first audible speech.
        self.install()
        self.http.responses.append(self.data('status: ok\nmode: think\nreply: private handoff',stream=True))
        list(self.g['_pick_stream']({'user_content':'Hi','_f_phase':'surface'},self.g['AVAILABLE_MODELS']['or:surface']))
        archived=json.loads(next((self.root/'memory_f/openrouter_receipts').glob('*.json')).read_text())
        self.assertIsNotNone(archived['timing']['first_speech_s'])

    def test_memory_writer_preserves_quote_validation_and_source_time(self):
        self.install()
        fact={'id':'one','text':'The user knows Nessa.','source_ids':['source1'],
              'quotes':[{'source_id':'source1','speaker':'user','quote':'I know Nessa'}],
              'date':'2026-09-26','source_kind':'user','entities':['Nessa'],'subject':'user',
              'predicate':'knows','value':'Nessa','status':'active','valid_from':None,'valid_to':None,
              'supersedes':[],'replaces_prior':False,'fact_type':'user_fact'}
        invalid=copy.deepcopy(fact)
        invalid['id']='two'
        invalid['quotes'][0]['quote']='Fabricated quote'
        self.http.responses.append(self.data(json.dumps({'facts':[fact,invalid]})))
        result=self.memory.extract_fn([{'id':'source1','time':'2026-09-26T10:00:00','user':'I know Nessa','assistant':'Fine.'}],'chunk01')
        self.assertEqual(len(result['facts']),1)
        self.assertEqual(result['facts'][0]['date'],'2026-09-26T10:00:00')
        self.assertEqual(result['facts'][0]['conversation_date'],'2026-09-26')
        self.assertEqual(len(result['rejected']),1)
        self.assertEqual(len(list((self.memory.folder/'quarantine').glob('*.json'))),1)
        self.assertTrue(self.http.calls[0][1]['json']['response_format']['json_schema']['strict'])

    def test_native_writer_kept_when_selected(self):
        manager=self.install()
        manager.set(dict(manager.selections,memory_write='native:claude-sonnet-5'))
        self.assertEqual(self.memory.extract_fn([], 'x'),{'native':True})
        self.assertEqual(self.http.calls,[])

    def test_embedding_openrouter_keeps_prefix_dimension_and_normalization(self):
        self.document['embedding_openrouter']=True
        self.document['embedding_endpoint']={'model_id':'google/gemini-embedding-2','provider_tag':'google-ai-studio',
            'provider_name':'Google AI Studio','usd_per_million_tokens':{'prompt':.2,'completion':0}}
        self.save()
        self.install()
        self.http.responses.append(Response(data={'model':'google/gemini-embedding-2',
            'data':[{'index':0,'embedding':[2.]+[0.]*767}],
            'usage':{'prompt_tokens':5,'completion_tokens':0,'cost':.000001}}))
        vectors=self.memory.embed_fn(['Who is Nessa?'],'query')
        self.assertEqual(vectors[0][0],1)
        body=self.http.calls[0][1]['json']
        self.assertEqual(body['dimensions'],768)
        self.assertEqual(body['input'],['task: search result | query: Who is Nessa?'])


if __name__=='__main__':
    unittest.main()

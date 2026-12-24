from copy import deepcopy
from pathlib import Path
import json,subprocess,sys,tempfile,threading,time,unittest
from urllib.error import HTTPError
from urllib.request import Request,urlopen
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from winrate_eval.contracts import Snapshot,strict_json
from winrate_eval.dimensions import DimensionRegistry,DimensionResult
from winrate_eval.models import ModelOutput
from winrate_eval.engine import EvaluationEngine,StreamConflict
from winrate_eval.storage import HistoryStore
from winrate_eval.api import make_server
from winrate_eval.client import EvaluationClient
from winrate_eval.adapters import native_snapshot
from winrate_eval.evaluation import probability_metrics,match_splits

def config():return strict_json((ROOT/'config/demo.json').read_text(encoding='utf-8'))
def snapshot(sequence=1,match='test-match',now=100000):
    return dict(schema='winrate.snapshot.v1',match_id=match,source_id='test-source',sequence=sequence,game_time_ms=sequence*1000,
        observed_at_ms=now,phase='playing',patch_version='test',origin='synthetic_test',signals={
            'demo_alpha':dict(value=.4,observed_at_ms=now,confidence=.8,evidence=['synthetic']),
            'demo_beta':dict(value=-.2,observed_at_ms=now)})

class FrameworkTests(unittest.TestCase):
    def test_empty_dimensions_never_invent_fifty_percent(self):
        cfg=strict_json((ROOT/'config/base.json').read_text());report=EvaluationEngine(cfg).process(snapshot(),now_ms=100000)
        self.assertEqual(report['status'],'awaiting_dimensions');self.assertIsNone(report['win_probability_a']);self.assertIsNone(report['experimental_probability_a'])
    def test_experimental_output_is_separate_from_win_probability(self):
        report=EvaluationEngine(config()).process(snapshot(),now_ms=100000)
        self.assertEqual(report['status'],'uncalibrated');self.assertGreater(report['experimental_probability_a'],.5)
        self.assertIsNone(report['win_probability_a']);self.assertFalse(report['calibrated']);self.assertIsNone(report['uncertainty_interval'])
    def test_missing_unknown_and_out_of_range_are_not_zero(self):
        for missing in ('missing','unknown','range'):
            value=snapshot()
            if missing=='missing':value['signals'].pop('demo_beta')
            else:value['signals']['demo_beta']['value']=None if missing=='unknown' else 2
            report=EvaluationEngine(config()).process(value,now_ms=100000)
            self.assertEqual(report['status'],'insufficient_data');self.assertIsNone(report['dimensions']['demo_beta']['value']);self.assertIsNone(report['experimental_probability_a'])
    def test_stale_signal_and_whole_snapshot_suppress_outputs(self):
        value=snapshot();value['signals']['demo_beta']['observed_at_ms']-=2000
        report=EvaluationEngine(config()).process(value,now_ms=100000);self.assertEqual(report['dimensions']['demo_beta']['status'],'stale')
        for now in (99000,102000):
            report=EvaluationEngine(config()).process(snapshot(),now_ms=now);self.assertEqual(report['status'],'stale');self.assertIsNone(report['experimental_probability_a'])
    def test_latest_and_duplicate_expire_without_new_ingress(self):
        engine=EvaluationEngine(config());engine.process(snapshot(),now_ms=100000)
        self.assertEqual(engine.latest('test-match',102000)['status'],'stale')
        self.assertEqual(engine.process(snapshot(),now_ms=102000)['status'],'stale');self.assertEqual(engine.count,1)
    def test_pause_lobby_quality_and_ended_unknown_do_not_evaluate(self):
        for phase in ('paused','waiting','drafting','unknown','ended'):
            value=snapshot();value['phase']=phase;report=EvaluationEngine(config()).process(value,now_ms=100000)
            self.assertIsNone(report['experimental_probability_a']);self.assertIsNone(report['win_probability_a'])
        value=snapshot();value['quality_issues']=['coordinates_unverified']
        self.assertEqual(EvaluationEngine(config()).process(value,now_ms=100000)['status'],'quality_blocked')
    def test_verified_terminal_result_requires_evidence_and_no_draw_guess(self):
        for winner in ('a','b','draw','unknown'):
            value=snapshot();value.update(phase='ended',outcome=dict(winner=winner,verified=True,evidence='synthetic result'))
            report=EvaluationEngine(config()).process(value,now_ms=100000)
            self.assertEqual(report['win_probability_a'],float(winner=='a') if winner in ('a','b') else None)
        value['outcome'].pop('evidence')
        with self.assertRaises(ValueError):Snapshot.parse(value)
    def test_sequence_scope_and_clock_checks_keep_other_matches_separate(self):
        engine=EvaluationEngine(config());first=engine.process(snapshot(2),now_ms=100000)
        self.assertEqual(first,engine.process(snapshot(2),now_ms=100000));self.assertEqual(engine.count,1)
        for field,value in [('sequence',1),('source_id','other'),('game_time_ms',1),('patch_version','other')]:
            changed=snapshot(3);changed[field]=value
            with self.assertRaises(StreamConflict):engine.process(changed,now_ms=100000)
        changed=snapshot(2);changed['signals']['demo_alpha']['value']=.1
        with self.assertRaises(StreamConflict):engine.process(changed,now_ms=100000)
        self.assertEqual(engine.process(snapshot(1,'second-match'),now_ms=100000)['sequence'],1)
    def test_ended_match_cannot_resume(self):
        engine=EvaluationEngine(config());value=snapshot();value['phase']='ended';engine.process(value,now_ms=100000)
        with self.assertRaises(StreamConflict):engine.process(snapshot(2),now_ms=100000)
    def test_lru_is_bounded_and_outputs_cannot_mutate_cached_state(self):
        cfg=config();cfg['maximum_active_matches']=2;engine=EvaluationEngine(cfg)
        for i in range(5):report=engine.process(snapshot(1,str(i)),now_ms=100000)
        self.assertEqual(len(engine.states),2);report['dimensions'].clear();self.assertEqual(len(engine.latest('4',100000)['dimensions']),2)
    def test_provider_error_and_missing_provider_fail_closed(self):
        cfg=config();cfg['dimensions'][0]['provider']='custom'
        self.assertEqual(EvaluationEngine(cfg).process(snapshot(),now_ms=100000)['dimensions']['demo_alpha']['status'],'unavailable')
        class Provider:
            def compute(self,*args):return DimensionResult(float('nan'),'valid')
        registry=DimensionRegistry();registry.register('custom',Provider())
        report=EvaluationEngine(cfg,registry=registry).process(snapshot(),now_ms=100000)
        self.assertEqual(report['dimensions']['demo_alpha']['status'],'error')
    def test_raw_observation_provider_and_unknowns_are_independent_of_signal_format(self):
        cfg=config();cfg['dimensions'][0]['provider']='raw_context'
        class Provider:
            def compute(self,snapshot,spec,now_ms):
                value=snapshot.observations.get('custom_state')
                return DimensionResult(value,'valid' if value is not None else 'unknown')
        registry=DimensionRegistry();registry.register('raw_context',Provider());value=snapshot();value['observations']={'custom_state':.25,'unknown':None}
        report=EvaluationEngine(cfg,registry=registry).process(value,now_ms=100000)
        self.assertEqual(report['dimensions']['demo_alpha']['value'],.25)
        value['observations']['custom_state']=None
        self.assertEqual(EvaluationEngine(cfg,registry=registry).process(value,now_ms=100000)['status'],'insufficient_data')
        value['observations']={'bad':[float('nan')]}
        with self.assertRaises(ValueError):Snapshot.parse(value)
    def test_calibrated_backend_contract_requires_version_and_reference(self):
        class Backend:
            version_id='test-backend'
            def predict(self,*args):return ModelOutput(.7,self.version_id,True,'synthetic-calibration-reference')
        report=EvaluationEngine(config(),backend=Backend()).process(snapshot(),now_ms=100000)
        self.assertEqual(report['win_probability_a'],.7);self.assertAlmostEqual(report['win_probability_b'],.3)
        self.assertEqual(report['status'],'evaluated')
        class Broken(Backend):
            def predict(self,*args):return ModelOutput(float('nan'),self.version_id,True,None)
        self.assertEqual(EvaluationEngine(config(),backend=Broken()).process(snapshot(),now_ms=100000)['status'],'model_error')
    def test_restart_retains_stream_guards_and_model_version_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'history.sqlite3';store=HistoryStore(path)
            engine=EvaluationEngine(config(),store=store);engine.process(snapshot(2),now_ms=100000);store.close()
            store=HistoryStore(path)
            try:
                engine=EvaluationEngine(config(),store=store)
                with self.assertRaises(StreamConflict):engine.process(snapshot(1),now_ms=100000)
                changed=config();changed['fusion']['bias']=.1
                with self.assertRaises(StreamConflict):EvaluationEngine(changed,store=store).process(snapshot(3),now_ms=100000)
            finally:store.close()
    def test_store_failure_does_not_advance_in_memory_state(self):
        class BrokenStore:
            def latest(self,match):return None
            def append(self,report,**kwargs):raise OSError('synthetic disk failure')
        engine=EvaluationEngine(config(),store=BrokenStore())
        with self.assertRaises(OSError):engine.process(snapshot(),now_ms=100000)
        self.assertEqual(engine.count,0);self.assertFalse(engine.states)
    def test_sql_failure_rolls_back_history_and_counter_before_retry(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as temp:
            store=HistoryStore(Path(temp)/'history.sqlite3');engine=EvaluationEngine(config(),store=store)
            try:
                store.connection.execute("CREATE TRIGGER injected_failure BEFORE INSERT ON latest BEGIN SELECT RAISE(ABORT,'synthetic failure'); END")
                with self.assertRaises(sqlite3.IntegrityError):engine.process(snapshot(),now_ms=100000)
                self.assertEqual(store.history_count,0);self.assertEqual(store.history('test-match'),[]);self.assertEqual(engine.count,0)
                store.connection.execute('DROP TRIGGER injected_failure')
                engine.process(snapshot(),now_ms=100000);self.assertEqual(store.history_count,1)
            finally:store.close()
    def test_history_retention_and_no_cross_match_results(self):
        with tempfile.TemporaryDirectory() as temp:
            store=HistoryStore(Path(temp)/'history.sqlite3',maximum_rows=100,history_interval_ms=0,maximum_matches=2)
            try:
                engine=EvaluationEngine(config(),store=store)
                for i in range(1,115):engine.process(snapshot(i,'a',100000+i),now_ms=100000+i)
                engine.process(snapshot(1,'b'),now_ms=100000);engine.process(snapshot(1,'c'),now_ms=100000)
                count=store.connection.execute('SELECT COUNT(*) FROM history').fetchone()[0]
                self.assertEqual(count,100);self.assertLessEqual(len(store.matches()),2)
                self.assertTrue(all(r['match_id']=='a' for r in store.history('a',1000)))
            finally:store.close()
    def test_paired_replay_preserves_original_delay_and_unknowns(self):
        with tempfile.TemporaryDirectory() as temp:
            store=HistoryStore(Path(temp)/'history.sqlite3',history_interval_ms=0)
            try:
                engine=EvaluationEngine(config(),store=store);value=snapshot();value['observations']={'unknown':None}
                live=engine.process(value,now_ms=102000);entry=store.replay_entries('test-match')[0]
                replay=EvaluationEngine(config()).process(entry['snapshot'],now_ms=entry['evaluated_at_ms'],replay=True)
                self.assertEqual(live['status'],replay['status']);self.assertEqual(replay['status'],'stale')
                self.assertEqual(entry['snapshot']['observations'],{'unknown':None})
                self.assertEqual(live['snapshot_fingerprint'],replay['snapshot_fingerprint'])
            finally:store.close()
    def test_native_adapter_requires_real_scope_and_explicit_match_identity(self):
        frame=dict(session_id=1,sequence=2,match_clock=dict(source_identity=3,logic_tick_ms=100,paused=True))
        value=native_snapshot(frame,match_id='recording:match-1',source_id='collector',patch_version='test',observed_at_ms=1000)
        self.assertEqual(Snapshot.parse(value).phase,'paused');self.assertFalse(value['signals'])
        frame.pop('match_clock')
        with self.assertRaises(ValueError):native_snapshot(frame,match_id='m',source_id='s',patch_version='test',observed_at_ms=1000)
    def test_strict_numbers_duplicate_keys_and_masks(self):
        for raw in ('{"x":NaN}','{"x":1,"x":2}'):
            with self.assertRaises(ValueError):strict_json(raw)
        for invalid in (float('inf'),True):
            value=snapshot();value['signals']['demo_alpha']['value']=invalid
            with self.assertRaises(ValueError):Snapshot.parse(value)
        for url in ('http://127.0.0.1:80@remote.invalid','http://remote.invalid:80','https://127.0.0.1:80'):
            with self.assertRaises(ValueError):EvaluationClient(url)
    def test_metrics_and_match_splits_never_count_duplicate_frames_as_matches(self):
        records=[dict(match_id='a',probability_a=.8,winner='a',outcome_verified=True),dict(match_id='b',probability_a=.2,winner='b',outcome_verified=True)]
        result=probability_metrics(records);self.assertAlmostEqual(result['brier'],.04);self.assertAlmostEqual(result['ece'],.2)
        with self.assertRaises(ValueError):probability_metrics(records+records[:1])
        groups=match_splits([str(i) for i in range(10)])
        self.assertEqual(sum(map(len,groups.values())),10);self.assertFalse(set(groups['train'])&set(groups['test']))

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.store=HistoryStore(Path(self.temp.name)/'history.sqlite3')
        self.engine=EvaluationEngine(config(),store=self.store);self.server=make_server(self.engine,0)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.base=f'http://127.0.0.1:{self.server.server_port}';self.client=EvaluationClient(self.base)
    def tearDown(self):self.server.shutdown();self.thread.join(3);self.server.server_close();self.store.close();self.temp.cleanup()
    def test_sdk_roundtrip_health_history_and_retry(self):
        value=snapshot(now=int(time.time()*1000));report=self.client.submit(value)
        self.assertEqual(report['status'],'uncalibrated');self.assertEqual(self.client.latest(value['match_id'])['sequence'],1)
        self.client.submit(value);self.assertEqual(self.engine.count,1)
        for route in ('/health','/v1/config','/v1/matches','/v1/history?match_id=test-match'):
            with urlopen(self.base+route) as response:self.assertEqual(response.status,200)
    def test_conflicting_frames_and_bad_origin_return_explicit_http_errors(self):
        value=snapshot(now=int(time.time()*1000));self.client.submit(value);value['signals']['demo_alpha']['value']=.8
        with self.assertRaises(HTTPError) as caught:self.client.submit(value)
        self.assertEqual(caught.exception.code,409)
        request=Request(self.base+'/health',headers={'Origin':'https://example.invalid'})
        with self.assertRaises(HTTPError) as caught:urlopen(request)
        self.assertEqual(caught.exception.code,403)

    def test_malformed_json_and_request_bound(self):
        request=Request(self.base+'/v1/snapshots',data=b'{"x":NaN}',headers={'Content-Type':'application/json'})
        with self.assertRaises(HTTPError) as caught:urlopen(request)
        self.assertEqual(caught.exception.code,400)
        request=Request(self.base+'/v1/snapshots',data=b'{}',headers={'Content-Type':'application/json','Content-Length':str(300000)})
        with self.assertRaises(HTTPError) as caught:urlopen(request)
        self.assertEqual(caught.exception.code,413)
    def test_shutdown_requires_separate_owner_token(self):
        request=Request(self.base+'/v1/shutdown',data=b'{}',method='POST')
        with self.assertRaises(HTTPError) as caught:urlopen(request)
        self.assertEqual(caught.exception.code,403)

class LifecycleTests(unittest.TestCase):
    def test_isolated_python_can_start_and_stop_only_its_owned_service(self):
        with tempfile.TemporaryDirectory() as temp:
            data=Path(temp)/'state';flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
            command=[sys.executable,'-I','-S',str(ROOT/'run.py'),'serve','--config',str(ROOT/'config/base.json'),'--data',str(data),'--port','0']
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,creationflags=flags)
            try:
                health=json.loads(process.stdout.readline());self.assertEqual(health['business_state'],'awaiting_dimensions')
                stop=subprocess.run([sys.executable,'-I','-S',str(ROOT/'run.py'),'stop','--data',str(data)],capture_output=True,text=True,timeout=5,creationflags=flags)
                self.assertEqual(stop.returncode,0,stop.stderr);self.assertEqual(json.loads(stop.stdout)['status'],'stopping')
                self.assertEqual(process.wait(timeout=5),0)
                owner=json.loads((data/'owner.json').read_text());self.assertEqual(owner['status'],'stopped');self.assertNotIn('shutdown_token',owner)
            finally:
                if process.poll() is None:process.terminate();process.wait(timeout=5)
                process.stdout.close();process.stderr.close()

if __name__=='__main__':unittest.main()

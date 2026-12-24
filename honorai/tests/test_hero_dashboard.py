import json,tempfile,threading,unittest,urllib.request,urllib.error
from pathlib import Path
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from hok_ai.hero_dashboard import add_counts,continuation_groups,build,operation_metrics
from hok_ai.bot_storage import open_binary
from hok_ai.dashboard_server import handler
from hok_ai.learning_metrics import MatchMetrics
from test_bot_match import frame


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value),encoding='utf-8')


class HeroDashboardTests(unittest.TestCase):
    def test_per_hero_input_stability_uses_own_identity_and_measured_ack_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp);directory=source/'observer';match=directory/'matches/000001';match.mkdir(parents=True)
            indices=[]
            with open_binary(directory/'operations.jsonl.zst','xb') as stream:
                for i,delay in enumerate((10,20,30)):
                    actor=[1,1,175,1] if i<2 else [2,1,166,1]
                    operation={'source_sequence':i,'label':{'action':'MOVE','operation':'DRAG','actor_identity':actor},'executed':True,
                        'continuous_hold':i!=0,'host_start_ns':0,'host_end_ns':delay*1000000,'pointer_events':[{'event':'DOWN' if i==0 else 'NONE'}]}
                    operation['pipeline_latency']={'request_to_input_start_upper_bound_ms':(60,160,None)[i],
                        'request_to_ack_ms':400+delay}
                    start=stream.tell();stream.write((json.dumps(operation)+'\n').encode())
                    indices.append({'source_sequence':i,'offsets':{'operations':[start,stream.tell()]}})
            (match/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in indices),encoding='utf-8')
            write(match/'manifest.json',{'records':3})
            result=operation_metrics([{'source':str(source),'manifest':str(match/'manifest.json')}])
            self.assertEqual(result[(1,1,175,1)]['continuous_hold_fraction'],.5)
            self.assertEqual(result[(1,1,175,1)]['ack_latency_p95_ms'],20)
            self.assertEqual(result[(2,1,166,1)]['ack_latency_p95_ms'],30)
            self.assertFalse(result[(1,1,175,1)]['actual_game_input_accepted_verified'])
            self.assertEqual(result[(1,1,175,1)]['request_to_input_start_p95_ms'],160)
            self.assertEqual(result[(1,1,175,1)]['input_start_over_150ms'],1)
            self.assertEqual(result[(1,1,175,1)]['request_to_ack_p95_ms'],420)
            self.assertEqual(result[(2,1,166,1)]['input_start_latency_samples'],0)

    def test_closed_snapshot_per_actor_unknown_values_and_no_midmatch_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'capture';training=root/'train';metrics=root/'metrics';output=root/'out';runtime=root/'runtime.json'
            write(source/'config.json',{})
            write(training/'latest-training.json',{'batch':1,'device':'cuda'})
            capture=MatchMetrics();capture.observe(frame(100));capture.observe(frame(200));stats=capture.report()
            # Two opposing actors with the same hero remain distinct.
            manifest=source/'observer/matches/000001/manifest.json'
            write(manifest,{'scope':[1,2],'first_tick_ms':100,'last_tick_ms':200,'opened_utc':'2026-10-20T16:00:00+00:00',
                'closed_utc':'2026-10-20T16:00:01+00:00','winner_verified':False,'episode':None})
            segment={**stats,'match_id':'m','manifest':str(manifest),'manifest_fingerprint':'one','source':str(source),
                'status':'closed','capture_gaps':[],'coverage_complete':False,'winner_verified':False}
            pending={**segment,'match_id':'next','status':'open'}
            write(metrics/'match-metrics.json',{'checked_unix_s':100,'matches':[segment,pending]})
            write(runtime,{'control':{'source':str(source)},'training':{'output':str(training)},'learning_metrics':{'output':str(metrics)}})
            with patch('hok_ai.hero_dashboard.roster_metadata',return_value={(1,1,166,1):'亚瑟',(2,1,166,2):'亚瑟'}):
                result=build(runtime,output,False)
                self.assertEqual(len(result['games']),1);game=result['games'][0]
                self.assertEqual(len(game['players']),2);self.assertEqual({p['camp'] for p in game['players']},{1,2})
                self.assertTrue(all(p['hero_name']=='亚瑟' and p['replay'] is None for p in game['players']))
                self.assertEqual(result['pending_match_ids'],['next']);first=(output/'dashboard.json').read_bytes()
                write(training/'latest-training.json',{'batch':2,'device':'cuda'});build(runtime,output,False)
                self.assertEqual((output/'dashboard.json').read_bytes(),first)

    def test_weighted_denominators_not_mean_of_percentages(self):
        a={'identity':[1,1,175,1],'self':True,'incoming_gold_delta':20,'gold_observed_ms':1000,
            'tower_exclusion_ms':100,'tower_geometry_observed_ms':1000,'near_ally_ms':500,'ally_geometry_observed_ms':1000,
            'gold_per_observed_minute':1200,'tower_exclusion_fraction':.1,'near_ally_fraction':.5}
        b={**a,'incoming_gold_delta':60,'gold_observed_ms':3000,'tower_exclusion_ms':3000,'tower_geometry_observed_ms':3000,
            'near_ally_ms':0,'ally_geometry_observed_ms':3000}
        result=add_counts([a,b]);self.assertEqual(result['tower_exclusion_fraction'],.775)
        self.assertEqual(result['near_ally_fraction'],.125);self.assertEqual(result['gold_per_observed_minute'],1200)

    def test_explicit_handoff_merged_but_same_scope_next_game_not_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'old';b=root/'new'
            write(a/'config.json',{});write(b/'config.json',{'resume_observed_match':{'match_id':'old:1','scope':[1,2]}})
            write(a/'m.json',{'scope':[1,2],'first_tick_ms':0,'last_tick_ms':10000,'closed_utc':'2026-10-20T16:00:00+00:00'})
            write(b/'m.json',{'scope':[1,2],'first_tick_ms':11000,'last_tick_ms':20000,'opened_utc':'2026-10-20T16:00:01+00:00'})
            write(b/'next.json',{'scope':[1,2],'first_tick_ms':0,'last_tick_ms':10000,'opened_utc':'2026-10-20T16:10:00+00:00'})
            segments=[{'source':str(a),'match_id':'old:1','manifest':str(a/'m.json')},
                {'source':str(b),'match_id':'new:1','manifest':str(b/'m.json')},
                {'source':str(b),'match_id':'new:2','manifest':str(b/'next.json')}]
            canonical=continuation_groups(segments);self.assertEqual(canonical('new:1'),'old:1');self.assertEqual(canonical('new:2'),'new:2')
            value=json.loads((b/'m.json').read_text());value['scope']=[99,2];write(b/'m.json',value)
            self.assertEqual(continuation_groups(segments)('new:1'),'new:1')

    def test_loopback_routes_etag_and_no_arbitrary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);web=root/'web';data=root/'data';web.mkdir();data.mkdir()
            (web/'index.html').write_text('<h1>Local hero metrics</h1>',encoding='utf-8');write(data/'dashboard.json',{'games':[]})
            server=ThreadingHTTPServer(('127.0.0.1',0),handler(web,data,root/'runtime.json'))
            worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start();base=f'http://127.0.0.1:{server.server_port}'
            try:
                with urllib.request.urlopen(base+'/api/dashboard') as response:
                    etag=response.headers['ETag'];self.assertEqual(json.loads(response.read()),{'games':[]})
                request=urllib.request.Request(base+'/api/dashboard',headers={'If-None-Match':etag})
                with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
                self.assertEqual(error.exception.code,304)
                for path in ('/../runtime.json','/api/control/unknown','/api/dashboard/../../runtime.json'):
                    with self.assertRaises(urllib.error.HTTPError) as error:urllib.request.urlopen(base+path)
                    self.assertEqual(error.exception.code,404)
            finally:server.shutdown();server.server_close();worker.join()


if __name__=='__main__':unittest.main()

import json
import math
import os
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from hok_ai.research_dashboard import training_live

from hok_ai.research_dashboard import ResearchOverview, finite, inventory, normalize_report
from hok_ai.dashboard_server import handler


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ResearchDashboardTests(unittest.TestCase):
    def test_live_training_uses_owned_current_progress_and_ignores_old_runtime_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'runs/new'
            write(output/'training-progress-live.json',dict(stage='training',epoch=2,epochs=6,train_windows=825504,preparation={'rows':1561629},checked_unix_s=100))
            write(output/'replay-training-mixture.json',dict(effective_mass_after_role_balance={'professional':.8,'historical':.2}))
            with patch('hok_ai.research_dashboard.psutil.Process') as proc:
                proc.return_value.cmdline.return_value=['python','-m','hok_ai.bot_observer_training','--output',str(output)]
                live=training_live(root,dict(output=str(output),pid=123,samples=1514889),now=105)
            self.assertTrue(live['owner_running']);self.assertFalse(live['stale']);self.assertEqual(live['age_s'],5)
            self.assertEqual(live['progress']['preparation']['rows'],1561629);self.assertFalse(live['completion_verified'])

    def test_live_training_rejects_external_paths_and_reused_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(training_live(root,dict(output=str(root/'secret'))),{})
            output=root/'runs/job';write(output/'training-progress-live.json',dict(stage='training',checked_unix_s=1))
            with patch('hok_ai.research_dashboard.psutil.Process') as proc:
                proc.return_value.cmdline.return_value=['python','unrelated.py']
                self.assertFalse(training_live(root,dict(output=str(output),pid=123),now=100)['owner_running'])

    def test_stale_training_never_becomes_completed_without_matching_report_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'runs/job'
            write(output/'training-progress-live.json',dict(stage='training',checked_unix_s=1))
            write(output/'latest-training.json',dict(status='trained_shadow_only',checkpoint_sha256='verified',epochs=[{'epoch':1}],selected_epoch=1))
            cfg=dict(output=str(output),pid=123,status='completed_scaled_observer_shadow_only',checkpoint_sha256='other')
            with patch('hok_ai.research_dashboard.psutil.Process') as proc:
                proc.return_value.cmdline.return_value=['python','-m','hok_ai.bot_observer_training','--output',str(output)]
                live=training_live(root,cfg,now=100);self.assertTrue(live['stale']);self.assertFalse(live['completion_verified'])
            cfg.update(pid=None,checkpoint_sha256='verified');live=training_live(root,cfg,now=100)
            self.assertTrue(live['completion_verified']);self.assertEqual(live['selected_epoch'],1)
    def test_fresh_evaluation_is_read_only_and_checkpoint_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'runs/fresh/evaluation.json'
            write(path,{'models':{'frozen':{'checkpoint_sha256':'candidate'}},'optimizer_updates':0})
            write(root/'.runtime/policy-diagnostics.json',{'fresh_evaluation':str(path)})
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'candidate'}})
            overview=ResearchOverview(root,root/'runtime.json',root);overview.last_attempt=time.time()
            fresh=overview.get()['diagnostics']['fresh_evaluation']
            self.assertTrue(fresh['matches_current_checkpoint']);self.assertEqual(fresh['optimizer_updates'],0)
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'next'}})
            self.assertFalse(overview.get()['diagnostics']['fresh_evaluation']['matches_current_checkpoint'])

    def test_residual_sidecar_is_bound_to_its_frozen_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'runs/residual/report.json'
            write(path,{'base_checkpoint_sha256':'teacher','controls_device':False})
            write(root/'.runtime/policy-diagnostics.json',{'corrector_report':str(path)})
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'teacher'}})
            overview=ResearchOverview(root,root/'runtime.json',root);overview.last_attempt=time.time()
            self.assertTrue(overview.get()['diagnostics']['corrector']['matches_current_checkpoint'])
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'next'}})
            self.assertFalse(overview.get()['diagnostics']['corrector']['matches_current_checkpoint'])

    def test_motion_objective_scenes_are_bound_to_the_frozen_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'runs/objectives/dashboard.json'
            write(path,{'base_checkpoint_sha256':'teacher','controls_device':False,'frozen_metrics_exactly_reproduced':True})
            write(root/'.runtime/policy-diagnostics.json',{'motion_objectives':str(path)})
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'teacher'}})
            overview=ResearchOverview(root,root/'runtime.json',root);overview.last_attempt=time.time()
            self.assertTrue(overview.get()['diagnostics']['motion_objectives']['matches_current_checkpoint'])
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'other'}})
            self.assertFalse(overview.get()['diagnostics']['motion_objectives']['matches_current_checkpoint'])

    def test_diagnostics_stay_owned_and_mark_an_old_checkpoint_as_historical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);motion=root/'runs/diagnostic/dashboard-summary.json';requests=root/'outside.json'
            write(motion,{'checkpoint_sha256':'old','validation':{'all':{'samples':20}}})
            write(requests,{'private':'must not expose'})
            write(root/'.runtime/policy-diagnostics.json',dict(motion_dashboard=str(motion),request_summary=str(requests)))
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'new'}})
            overview=ResearchOverview(root,root/'runtime.json',root);overview.last_attempt=time.time()
            result=overview.get()['diagnostics']
            self.assertFalse(result['motion']['matches_current_checkpoint']);self.assertEqual(result['requests'],{})
            write(root/'runtime.json',{'training':{'checkpoint_sha256':'old'}})
            self.assertTrue(overview.get()['diagnostics']['motion']['matches_current_checkpoint'])

    def test_no_holdout_is_unknown_not_zero_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'latest-training.json'
            write(p, {'schema':'native-observer-temporal-policy-v3','samples':23370,
                      'windows':{'train':6890,'validation':0,'test':0},
                      'validation':{'status':'no_independent_match_samples'},
                      'test':{'status':'no_independent_match_samples'},
                      'epochs':[{'epoch':1,'training_loss':4.3},{'epoch':2,'training_loss':3.9}],
                      'controls_device':False, 'warm_started':False})
            result=normalize_report(p,str(p.parent))
            self.assertTrue(result['current'])
            self.assertNotIn('direction_accuracy',result['test'])
            self.assertEqual(result['windows']['train'],6890)
            self.assertEqual(result['samples'],23370)
            self.assertFalse(result['controls_device'])
            self.assertFalse(result['warm_started'])

    def test_copied_weights_merge_aliases_and_keep_current_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);current=root/'runs/current'
            for name,completed in [('current',1),('copy',2),('different-data',3)]:
                write(root/'runs'/name/'latest-training.json',{
                    'schema':'native-observer-temporal-policy-v3','samples':100,
                    'checkpoint_sha256':'same' if name!='different-data' else 'other',
                    'completed_unix_s':completed})
            result=inventory(root,{'training':{'output':str(current)}})
            self.assertEqual(result['report_count'],3)
            self.assertEqual(len(result['models']),2)
            self.assertTrue(result['models'][0]['current'])
            self.assertEqual(result['models'][0]['aliases'],['copy'])
            # No total combining reused training rows across reports.
            self.assertNotIn('total_training_samples',result)

    def test_hardlinked_archive_bytes_are_counted_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'runs/a/observations.zst';a.parent.mkdir(parents=True)
            a.write_bytes(b'x'*100);b=root/'runs/curated/observations.zst';b.parent.mkdir()
            os.link(a,b)
            result=inventory(root,{})['disk']
            self.assertEqual(result['unique_file_bytes'],100)
            self.assertEqual(result['duplicate_hardlinks'],1)

    def test_raw_and_analysis_counts_remain_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write(root/'runs/raw/live-status.json',{'actual_capture_hz':40,'frames':200,'capture_gaps':0})
            write(root/'runs/decoded/observer/live-status.json',{'frames':150,'capture_gaps':0})
            result=inventory(root,{})
            self.assertEqual({r['kind']:r['frames'] for r in result['volume_runs']},
                             {'原始采集':200,'分析观测':150})
            self.assertNotIn('total_frames',result)

    def test_legacy_rows_are_not_called_independent_temporal_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'latest-training.json'
            write(p,{'samples':{'train':5,'validation':2,'test':2},
                     'expanded_feature_comparison':{'preferred_features_by_validation':'rich',
                         'summary':{'rich':{'test':{'action_accuracy':.8}}}}})
            result=normalize_report(p,None)
            self.assertEqual(result['count_unit'],'记录行')
            self.assertIsNone(result['samples'])
            self.assertNotIn('direction_accuracy',result['test'])
            self.assertEqual(result['test']['action_accuracy'],.8)
            self.assertEqual(result['feature_comparison']['rich']['test']['action_accuracy'],.8)

    def test_inventory_scans_in_background_and_is_single_flight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pointer=root/'runtime.json';write(pointer,{})
            entered=threading.Event();release=threading.Event()
            def slow(*args):
                entered.set();release.wait(3);return {'models':[]}
            with patch('hok_ai.research_dashboard.inventory',side_effect=slow) as scan:
                overview=ResearchOverview(root,pointer,root)
                start=time.monotonic();first=overview.get();overview.get()
                self.assertLess(time.monotonic()-start,.5)
                self.assertIsNone(first['inventory'])
                self.assertTrue(entered.wait(1));self.assertEqual(scan.call_count,1)
                release.set()
                deadline=time.monotonic()+2
                while overview.scanning and time.monotonic()<deadline:time.sleep(.01)
                self.assertEqual(overview.get()['inventory'],{'models':[]})

    def test_stale_live_status_exposes_age_and_separates_audit_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'analysis'
            write(source/'observer/live-status.json',{'checked_unix_s':100,'frames':9,'analysis_queue_delay_ms':120000})
            write(source/'observer/consistency-audit-status.json',{'alerts':3,'latest':{'status':'passed'}})
            write(root/'runtime.json',{'control':{'source':str(source),'execute':False}})
            overview=ResearchOverview(root,root/'runtime.json',root);overview.last_attempt=time.time()
            result=overview.get()
            self.assertGreater(result['live']['analysis_age_s'],10)
            self.assertEqual(result['audit']['latest']['status'],'passed')
            self.assertEqual(result['audit']['alerts'],3)
            self.assertFalse(result['game_inputs_enabled'])

    def test_nonfinite_numbers_become_null(self):
        self.assertEqual(finite({'x':[math.nan,math.inf,2.0]}),{'x':[None,None,2.0]})

    def test_research_api_and_asset_are_read_only_and_csp_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'research.js').write_text('"use strict";',encoding='utf-8')
            with patch('hok_ai.research_dashboard.ResearchOverview') as cls:
                cls.return_value.get.return_value={'schema':'honor-research-dashboard-v1'}
                server=ThreadingHTTPServer(('127.0.0.1',0),handler(root,root,root/'runtime.json'))
                thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                try:
                    base=f'http://127.0.0.1:{server.server_port}'
                    with urllib.request.urlopen(base+'/api/research') as response:
                        self.assertEqual(json.load(response)['schema'],'honor-research-dashboard-v1')
                        self.assertIn("script-src 'self'",response.headers['Content-Security-Policy'])
                    with urllib.request.urlopen(base+'/research.js') as response:
                        self.assertIn('javascript',response.headers['Content-Type'])
                    with self.assertRaises(urllib.error.HTTPError) as raised:
                        urllib.request.urlopen(urllib.request.Request(base+'/api/research',data=b'{}',method='POST'))
                    self.assertEqual(raised.exception.code,404)
                finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()

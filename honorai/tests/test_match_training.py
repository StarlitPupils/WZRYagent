from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock,patch

from hok_ai.bot_match import ROOT,run_agent
from hok_ai.bot_match_training import process_batch,pending_matches,worker_done
from hok_ai.bot_reward_training import cached_streams
from test_bot_match import frame


class MatchTrainingTests(unittest.TestCase):
    def test_record_export_seed_exact_replay_training_and_no_duplicate_batch(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000)
        config['team_training']={'enabled':True,'every_batches':100}
        config['agents']=[{'slot_id':'clash','role_id':0,'hero_id':166,'serial':'127.0.0.1:19999',
                          'port':20000,'touch_profile':'standard1600','enabled':True}]
        stop=threading.Event();ticks=[100+i*500 for i in range(50)]+[100+i*500 for i in range(80)];index=0
        def pull(*args,**kwargs):
            nonlocal index
            f=frame(ticks[index]);f['sequence']=index+1;index+=1
            f['entities'][0]['position_raw'][0]=index*1000
            f['entities'][1]['position_raw'][0]=index*1000+15000
            if index==len(ticks):stop.set()
            return f,[b'raw']*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as factory, \
                patch('hok_ai.bot_match.AdbTouch') as touch:
            source=Path(temporary)/'source';source.mkdir()
            (source/'config.json').write_text(json.dumps(config),encoding='utf-8')
            config['stop_file']=str(Path(temporary)/'STOP_TEST')
            factory.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.return_value={'status':'test_dispatched','executed':True}
            touch.return_value.close.return_value=[]
            result=run_agent(config,config['agents'][0],source/'clash',10,True,stop)
            self.assertEqual(result['status'],'completed');self.assertEqual(result['frames'],130)
            self.assertEqual(len(pending_matches(source,{})),2)
            manifests=list(source.glob('clash/matches/*/manifest.json'))
            for path in manifests:
                value=json.loads(path.read_text(encoding='utf-8'));value['status']='open'
                path.write_text(json.dumps(value),encoding='utf-8')
            output=Path(temporary)/'worker';state={'processed':{},'caches':[]}
            self.assertTrue(process_batch(source,output,state,[],device='cpu',epochs=1,checkpoint_frames=32))
            report=json.loads((output/'batch-000001/reward-replay.json').read_text(encoding='utf-8'))
            self.assertEqual(sum(r['live_reward_rows_exact_match'] for r in report['agents']),130)
            self.assertTrue(report['agents'][1]['boundary_predecessor_loaded'])
            self.assertFalse(report['agents'][0]['coverage_complete'])
            streams,provenance=cached_streams(state['caches'][0])
            self.assertGreater(sum(map(len,streams)),80)
            latest=json.loads((output/'latest-training.json').read_text(encoding='utf-8'))
            self.assertEqual(latest['status'],'trained');self.assertFalse(latest['controls_device'])
            self.assertIsNotNone(latest['expanded_feature_comparison'])
            self.assertTrue(latest['expanded_feature_comparison']['comparison_uses_only_rich_annotated_rows'])
            self.assertEqual(len(state['processed']),0)
            for path in manifests:
                value=json.loads(path.read_text(encoding='utf-8'));value['status']='closed'
                path.write_text(json.dumps(value),encoding='utf-8')
            (source/'summary.json').write_text('{}',encoding='utf-8')
            self.assertFalse(worker_done(source,state))
            count=sum(map(len,streams))
            self.assertTrue(process_batch(source,output,state,[],device='cpu',epochs=1))
            from hok_ai.bot_candidate_eval import combined_caches
            all_streams,_=combined_caches(state['caches'])
            self.assertEqual(sum(map(len,all_streams)),count)
            from hok_ai.bot_team_data import TeamDataset
            datasets=[]
            for cache in state['caches']:
                datasets.extend(r['path'] for r in json.loads((Path(cache)/'manifest.json').read_text(encoding='utf-8'))['cooperative_datasets'])
            team=TeamDataset(datasets)
            self.assertGreater(len(team.metadata),60)
            self.assertLessEqual(len(team.cache),2)
            self.assertFalse(process_batch(source,output,state,[],device='cpu',epochs=1))
            self.assertEqual(len(state['processed']),2)
            self.assertTrue(worker_done(source,state))


if __name__=='__main__':unittest.main()

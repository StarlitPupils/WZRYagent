import json,os,tempfile,time,unittest
from pathlib import Path
from hok_ai.training_resources import live_control_priority
from hok_ai.pipeline_session import five_training_ready

class InferencePriorityTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'capture';slot=source/'jungle';slot.mkdir(parents=True);output=root/'inference';output.mkdir()
        runtime={'control':{'execute':True,'source':str(source)},'neural_motion_trial':{'enabled':True,'output':str(output)}}
        now=time.time();(output/'status.json').write_text(json.dumps({'status':'ready','checked_unix_s':now}),encoding='utf-8')
        live={'status':'running','game_time_s':60,'game_paused':False,'hero_binding':{'status':'matched'}}
        path=slot/'live-status.json';path.write_text(json.dumps(live),encoding='utf-8')
        os.utime(path,(now,now))
        return source,runtime,path,live,now
    def test_valid_control_defers_training_and_closed_data_remains_pending(self):
        with tempfile.TemporaryDirectory() as d:
            source,runtime,path,live,now=self.fixture(Path(d));manifest=source/'jungle/matches/000001/manifest.json';manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({'status':'closed'}),encoding='utf-8')
            self.assertTrue(live_control_priority(runtime,now)['active']);self.assertFalse(five_training_ready(source,runtime))
            live.update(status='waiting_for_manual_restart',game_time_s=None);path.write_text(json.dumps(live),encoding='utf-8')
            self.assertFalse(live_control_priority(runtime,now)['active']);self.assertTrue(five_training_ready(source,runtime));self.assertTrue(manifest.exists())
    def test_no_closed_match_does_not_load_heavy_training_process(self):
        with tempfile.TemporaryDirectory() as d:
            source,runtime,path,live,now=self.fixture(Path(d));runtime['neural_motion_trial']['enabled']=False
            self.assertFalse(five_training_ready(source,runtime))
    def test_paused_unreadable_stale_or_disabled_control_does_not_starve_training(self):
        for case in ('paused','unknown','stale','disabled','service_stale'):
            with tempfile.TemporaryDirectory() as d:
                source,runtime,path,live,now=self.fixture(Path(d))
                if case=='paused':live['game_paused']=True
                if case=='unknown':live['hero_binding']['status']='unknown'
                if case=='disabled':runtime['control']['execute']=False
                if case=='service_stale':now+=6
                path.write_text(json.dumps(live),encoding='utf-8')
                if case=='stale':os.utime(path,(now-9,now-9))
                self.assertFalse(live_control_priority(runtime,now)['active'],case)

if __name__=='__main__':unittest.main()

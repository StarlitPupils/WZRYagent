import json,tempfile,threading,time,unittest,urllib.request,urllib.error
from pathlib import Path
from unittest.mock import patch,MagicMock
from http.server import ThreadingHTTPServer
from hok_ai.pipeline_control import PipelineControl,owned
from hok_ai.pipeline_session import preflight,session_message
from hok_ai.dashboard_server import handler

class PipelineControlTests(unittest.TestCase):
 def test_position_block_is_visible_without_gpu_trial_and_not_when_stale(self):
  import os
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary);(root/'.runtime').mkdir();source=root/'capture';slot=source/'mid';slot.mkdir(parents=True)
   runtime=root/'runtime.json';runtime.write_text(json.dumps({'control':{'source':str(source)}}),encoding='utf-8')
   path=slot/'live-status.json';path.write_text(json.dumps({'position_health':{'status':'blocked_incomplete_positions','blocked':True}}),encoding='utf-8')
   c=PipelineControl(root,runtime);c.path.write_text(json.dumps({'state':'running','mode':'five_bot'}),encoding='utf-8')
   with patch('hok_ai.pipeline_control.owned',return_value=[]):
    value=c.status();self.assertIn('mid',value['position_blocked_slots']);self.assertIn('在线学习',value['message'])
    os.utime(path,(time.time()-30,time.time()-30));self.assertNotIn('position_blocked_slots',c.status())
    runtime.write_text(json.dumps({'position_guard_readiness':{'last_live_backend_supported':False,'live_recheck_pending':True}}),encoding='utf-8')
    c.path.write_text(json.dumps({'state':'stopped'}),encoding='utf-8')
    stopped=c.status();self.assertTrue(stopped['coordinate_backend']['live_recheck_pending']);self.assertIn('不能视为已恢复',stopped['message'])
 def test_role_duty_status_is_exposed_without_a_neural_trial(self):
  with tempfile.TemporaryDirectory() as temporary:
   root=Path(temporary);(root/'.runtime').mkdir();source=root/'capture';slot=source/'mid';slot.mkdir(parents=True)
   (root/'.runtime/web-pipeline-control.json').write_text(json.dumps({'state':'running','mode':'five_bot'}),encoding='utf-8')
   runtime=root/'.runtime/current-bot-training.json';runtime.write_text(json.dumps({'control':{'source':str(source)},'neural_motion_trial':{'enabled':False}}),encoding='utf-8')
   (slot/'live-status.json').write_text(json.dumps({'status':'running','game_time_s':20,'last_action_reason':'follow_observed_role_waypoint',
    'role_duty':{'task':'follow_assigned_wave','assigned':{'task':'follow_assigned_wave','basis':'observed_friendly_wave_on_assigned_lane'},'task_counts':{'follow_assigned_wave':3}}}),encoding='utf-8')
   with patch('hok_ai.pipeline_control.owned',return_value=[]):result=PipelineControl(root,runtime).status()
   self.assertEqual(result['role_duties']['mid']['task'],'follow_assigned_wave');self.assertTrue(result['role_duties']['mid']['fresh'])
 def test_offline_residual_scripts_are_owned_and_stop_with_training_marker(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t).resolve();items=[]
   for name in ['train-motion-corrector.py','train-motion-corrector-cache.py']:
    p=MagicMock();p.info={'cmdline':['python',str(root/'scripts'/name),'--output',str(root/'runs/pilot')]};p.cwd.return_value=str(root);items.append(p)
   with patch('hok_ai.pipeline_control.psutil.process_iter',return_value=items):found=owned(root)
   self.assertEqual(len(found),2);self.assertEqual([marker for _,_,marker in found],['STOP_TRAINING']*2)

 def test_reserved_evaluation_message_never_claims_gpu_training(self):
  for partition in ('validation','test'):
   cfg={'spectator_training_group':'fresh','spectator_partition_reservation':{'group':'fresh','partition':partition}}
   self.assertIn('不更新模型权重',session_message('spectator',cfg))
   self.assertNotIn('进入 GPU 训练',session_message('spectator',cfg))
  cfg={'spectator_training_group':'fresh','spectator_partition_reservation':{'group':'fresh','partition':'train'}}
  self.assertIn('进入 GPU 训练',session_message('spectator',cfg))
  cfg['spectator_partition_reservation']['group']='other'
  with self.assertRaises(ValueError):session_message('spectator',cfg)

 def test_invalid_commands_and_busy_are_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);(root/'.runtime').mkdir();c=PipelineControl(root,root/'runtime.json')
   for action in ['shell','restart',None,[],{}]:
    with self.assertRaises(ValueError):c.request(action)
   c.busy=True
   with self.assertRaises(RuntimeError):c.request('stop')

 def test_failed_preflight_does_not_stop_existing_workers(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);(root/'.runtime').mkdir();c=PipelineControl(root,root/'runtime.json')
   with patch('hok_ai.pipeline_session.preflight',side_effect=RuntimeError('实例未就绪')),patch('hok_ai.pipeline_control.stop_workers') as stop:
    c.execute('five_bot');stop.assert_not_called()
   value=json.loads(c.path.read_text('utf-8'));self.assertEqual(value['state'],'error');self.assertIn('未就绪',value['message']);self.assertFalse(c.busy)

 def test_stop_saves_release_result_without_launching_any_pipeline(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);(root/'.runtime').mkdir();c=PipelineControl(root,root/'runtime.json')
   with patch('hok_ai.pipeline_control.stop_workers',return_value={'surviving_workers':[],'stopped_workers':3}),patch('hok_ai.pipeline_control.launch') as start:
    c.execute('stop');start.assert_not_called()
   self.assertEqual(json.loads(c.path.read_text('utf-8'))['state'],'stopped')

 def test_process_discovery_does_not_include_web_or_other_project(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t).resolve();items=[]
   for cmd,cwd in [(['python','-m','hok_ai.bot_observer'],str(root)),(['python','-m','hok_ai.dashboard_server'],str(root)),(['python','-m','hok_ai.bot_match'],str(root.parent)),(['python','unrelated.py'],str(root))]:
    p=MagicMock();p.info={'cmdline':cmd};p.cwd.return_value=cwd;items.append(p)
   with patch('hok_ai.pipeline_control.psutil.process_iter',return_value=items):result=owned(root)
   self.assertEqual(len(result),1);self.assertEqual(result[0][2],'STOP_OBSERVER')

 def test_five_observer_sidecar_is_owned_and_stops_with_the_pipeline(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t).resolve();p=MagicMock();p.info={'cmdline':['python','-m','hok_ai.five_observer_shadow','--output',str(root/'runs/test/large-observer-shadow')]};p.cwd.return_value=str(root)
   with patch('hok_ai.pipeline_control.psutil.process_iter',return_value=[p]):rows=owned(root)
   self.assertEqual(len(rows),1);self.assertEqual(rows[0][2],'STOP_SHADOW')

 def test_live_gpu_trial_is_owned_and_stops_with_the_pipeline(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t).resolve();p=MagicMock();p.info={'cmdline':['python','-m','hok_ai.live_motion_server','--output',str(root/'runs/test/live-motion-inference')]};p.cwd.return_value=str(root)
   with patch('hok_ai.pipeline_control.psutil.process_iter',return_value=[p]):rows=owned(root)
   self.assertEqual(len(rows),1);self.assertEqual(rows[0][2],'STOP_NEURAL_INFERENCE')

 def test_running_network_service_does_not_hide_blocked_actor_state(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);(root/'.runtime').mkdir();source=root/'capture';(source/'jungle').mkdir(parents=True);output=root/'inference';output.mkdir()
   runtime=root/'runtime.json';runtime.write_text(json.dumps({'control':{'source':str(source)},'neural_motion_trial':{'enabled':True,'checkpoint_sha256':'a'*64,'output':str(output)}}),encoding='utf-8')
   (output/'status.json').write_text(json.dumps({'status':'ready','requests':8}),encoding='utf-8')
   (source/'jungle/live-status.json').write_text(json.dumps({'game_time_s':200,'hero_binding':{'status':'unknown'},'last_action_reason':'self_identity_missing_or_ambiguous',
     'neural_motion_trial':{'enabled':True,'checkpoint_sha256':'a'*64,'corrected_movement_dispatches':0}}),encoding='utf-8')
   c=PipelineControl(root,runtime);c.path.write_text(json.dumps({'state':'running','mode':'five_bot'}),encoding='utf-8')
   with patch('hok_ai.pipeline_control.owned',return_value=[]):value=c.status()
   self.assertIn('输入已拦截',value['message']);self.assertEqual(value['neural_motion_trial']['corrected_movement_dispatches'],0)
   self.assertIn('jungle',value['neural_motion_trial']['state_blocked_slots'])

 def test_five_mode_requires_all_instances_and_checks_versions(self):
  cfg={'adb':'D:/MuMuPlayer/nx_main/adb.exe','agents':[{'enabled':True,'role_id':i,'vm_index':i,'serial':f'127.0.0.1:{16000+i}'} for i in range(5)]}
  with patch('hok_ai.pipeline_session.templates',return_value=cfg),patch('hok_ai.mumu.MuMuClient') as manager,patch('hok_ai.pipeline_session.command',side_effect=lambda cfg,b,*args:'123' if 'pidof' in args else 'versionName=12.1.1.1'):
   manager.return_value.instance.side_effect=lambda i:MagicMock(serial=f'127.0.0.1:{16000+i}')
   self.assertEqual(preflight(Path('.'),{},'five_bot'),cfg)
   self.assertEqual(manager.return_value.instance.call_count,5)
  with patch('hok_ai.pipeline_session.templates',return_value={**cfg,'agents':cfg['agents'][:4]}):
   with self.assertRaisesRegex(RuntimeError,'不完整'):preflight(Path('.'),{},'five_bot')

 def test_http_control_requires_local_host_same_origin_token_and_json(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t)
   with patch('hok_ai.pipeline_control.PipelineControl') as cls:
    c=cls.return_value;c.token='test-token';c.status.return_value={'state':'stopped','token':c.token,'workers':[]};c.request.return_value={'state':'starting'}
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(root,root,root/'runtime.json'));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();url=f'http://127.0.0.1:{server.server_port}/api/control'
    def post(headers,body=b'{"action":"spectator"}'):
     return urllib.request.urlopen(urllib.request.Request(url,data=body,headers=headers,method='POST'))
    headers={'Content-Type':'application/json','X-Honor-Control-Token':'test-token'}
    try:
     for bad in [{**headers,'X-Honor-Control-Token':'wrong'},{**headers,'Origin':'http://attacker.invalid'},{**headers,'Host':'attacker.invalid'},{'Content-Type':'application/json'}]:
      with self.assertRaises(urllib.error.HTTPError) as exc:post(bad)
      self.assertEqual(exc.exception.code,403)
     with self.assertRaises(urllib.error.HTTPError) as exc:post({**headers,'Content-Type':'text/plain'})
     self.assertEqual(exc.exception.code,415)
     c.request.assert_not_called()
     with post(headers) as response:self.assertEqual(response.status,202)
     c.request.assert_called_once_with('spectator')
     with self.assertRaises(urllib.error.HTTPError) as exc:post(headers,b'{"action":"stop","shell":"anything"}')
     self.assertEqual(exc.exception.code,400)
    finally:server.shutdown();server.server_close();thread.join()

if __name__=='__main__':unittest.main()

import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from hok_ai.spectator_capture_gate import CaptureGate
from hok_ai.wire_capture import ArchiveSocket,ArchiveIdle,run

def signal(tick=None,ready=False,ended=False,session=1):
 return {'tick':tick,'ready':ready,'ended':ended,'session':session}

class CaptureGateTests(unittest.TestCase):
 def test_idle_frames_do_not_commit_and_start_keeps_initial_confirmation_frames(self):
  g=CaptureGate()
  for i in range(1000):self.assertEqual(g.observe(signal(ended=True),i),[])
  self.assertEqual(g.observe(signal(100,True),1),[])
  self.assertEqual(g.observe(signal(232,True),2),[])
  self.assertEqual(g.observe(signal(364,True),3),[1,2,3])
  self.assertTrue(g.recording);self.assertEqual(g.epoch,1)
  self.assertEqual(g.observe(signal(496,True),4),[4])

 def test_end_requires_three_absent_observations_and_next_match_has_new_epoch(self):
  g=CaptureGate()
  for t in (100,232,364):g.observe(signal(t,True),t)
  self.assertEqual(g.observe(signal(ended=True),'end1'),['end1'])
  self.assertEqual(g.observe(signal(ended=True),'end2'),['end2'])
  self.assertEqual(g.observe(signal(ended=True),'end3'),[])
  for i in range(200):self.assertEqual(g.observe(signal(ended=True),i),[])
  for t in (100,232,364):result=g.observe(signal(t,True),t)
  self.assertEqual(result,[100,232,364]);self.assertEqual(g.epoch,2)

 def test_live_unknown_or_partial_read_is_preserved_not_misclassified_as_end(self):
  g=CaptureGate()
  for t in (100,232,364):g.observe(signal(t,True),t)
  for i in range(100):self.assertEqual(g.observe(signal(),i),[i])
  self.assertTrue(g.recording)

 def test_stalled_or_rewound_start_clock_cannot_open_recording(self):
  g=CaptureGate()
  for i in range(40):self.assertEqual(g.observe(signal(100,True),i),[])
  self.assertEqual(g.observe(signal(50,True),42),[])
  self.assertFalse(g.recording);self.assertLessEqual(len(g.pending),32)

 def test_archive_idle_is_not_an_error_or_end_of_file(self):
  with tempfile.TemporaryDirectory() as t:
   root=Path(t);(root/'index.jsonl').write_text('')
   (root/'live-status.json').write_text(json.dumps({'status':'waiting_for_spectator_match'}))
   reader=ArchiveSocket(root,timeout=.01)
   try:
    with self.assertRaises(ArchiveIdle):reader.sendall(b'BND7')
    (root/'summary.json').write_text('{}')
    with self.assertRaises(EOFError):reader.sendall(b'BND7')
   finally:reader.close()

 def test_idle_probe_payloads_never_reach_any_wire_or_index_file(self):
  from test_wire_capture import channels
  with tempfile.TemporaryDirectory() as t:
   output=Path(t)/'wire';calls=[0]
   def bundle(sock):
    calls[0]+=1
    if calls[0]==5:(output/'STOP_CAPTURE').write_text('QA end')
    return tuple(channels()),{'session_id':1,'source_sequence':calls[0]*4,'request_start_perf_ns':calls[0]*1000000,'channel_receive_perf_ns':[1,2,3,4],'bundle_receive_perf_ns':4}
   cfg={'observation_mode':'spectator','capture_hz':40,'observer_binding':{'port':18768},'collector_recovery':{'enabled':False}}
   with patch('hok_ai.wire_capture.socket.create_connection'),patch('hok_ai.wire_capture.read_bundle',side_effect=bundle),patch('hok_ai.spectator_capture_gate.signals',return_value=signal(ended=True)),patch('hok_ai.wire_capture.time.sleep'):
    run(cfg,output,seconds=5)
   self.assertEqual((output/'index.jsonl').stat().st_size,0)
   from hok_ai.bot_storage import open_binary
   for c in ('hks','hke','hkv','hkm'):
    with open_binary(output/f'frames.{c}.zst') as reader:self.assertEqual(reader.read(),b'')
   self.assertEqual(json.loads((output/'summary.json').read_text())['frames'],0)

if __name__=='__main__':unittest.main()

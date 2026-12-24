from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from hok_ai.bot_recording import MatchRecorder, export_match
from test_bot_match import frame


class MatchRecordingTests(unittest.TestCase):
    def test_clock_reset_closes_previous_index_and_preserves_all_wire_channels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);recorder=MatchRecorder(root,'roam')
            offsets={ext:[0,10] for ext in ('hks','hke','hkv','hkm')}
            recorder.commit(frame(100),0,offsets)
            recorder.commit(frame(600),1,offsets)
            recorder.commit(frame(50),2,offsets)
            first=json.loads((root/'matches/000001/manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(first['status'],'closed');self.assertEqual(first['records'],2)
            self.assertFalse(first['complete_start_to_end']);self.assertEqual(first['last_run_row'],1)
            recorder.finish('stopped')
            second=json.loads((root/'matches/000002/manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(second['first_run_row'],2);self.assertEqual(second['wire_channels'],['hks','hke','hkv','hkm'])

    def test_unknown_clock_does_not_invent_a_winner(self):
        with tempfile.TemporaryDirectory() as temporary:
            recorder=MatchRecorder(Path(temporary),'roam');recorder.commit(frame(10000),0,{})
            f=frame();f['match_clock']=None;recorder.commit(f,1,{})
            value=recorder.finish('telemetry_unavailable')
            self.assertEqual(value['unknown_clock_frames'],1)
            self.assertTrue(value['started_mid_match']);self.assertFalse(value['winner_verified'])

    def test_gzip_unicode_offsets_export_exact_matching_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir();recorder=MatchRecorder(source,'roam')
            (source/'reward-config.json').write_text('{}',encoding='utf-8')
            f=frame(100);f['unmapped_extra']='完整原始信息'
            with gzip.open(source/'observations.jsonl.gz','xt',encoding='utf-8') as observations, \
                    (source/'operations.jsonl').open('x',encoding='utf-8') as operations, \
                    (source/'rewards.jsonl').open('x',encoding='utf-8') as rewards:
                streams={'observations':observations,'operations':operations,'rewards':rewards}
                for tick in (100,600):
                    f=deepcopy(f);f['sequence']=tick;f['match_clock']['logic_tick_ms']=tick
                    starts={name:stream.tell() for name,stream in streams.items()}
                    observations.write(json.dumps(f,ensure_ascii=False)+'\n')
                    operations.write(json.dumps({'source_sequence':tick})+'\n')
                    rewards.write(json.dumps({'source_sequence':tick})+'\n')
                    for stream in streams.values():stream.flush()
                    recorder.commit(f,tick,{name:[starts[name],stream.tell()] for name,stream in streams.items()})
                recorder.finish('test_end')
            config={'agents':[{'slot_id':'roam','enabled':True},{'slot_id':'jungle','enabled':True}]}
            destination=root/'export';export_match(source/'matches/000001/manifest.json',destination,config)
            with gzip.open(destination/'roam/observations.jsonl.gz','rt',encoding='utf-8') as stream:
                rows=[json.loads(s) for s in stream]
            self.assertEqual([r['sequence'] for r in rows],[100,600])
            self.assertTrue(all(r['unmapped_extra']=='完整原始信息' for r in rows))
            self.assertFalse(json.loads((destination/'config.json').read_text(encoding='utf-8'))['agents'][1]['enabled'])


if __name__=='__main__':unittest.main()

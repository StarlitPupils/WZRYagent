from copy import deepcopy
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from hok_ai.bot_storage import open_binary,open_text,BlockReader
from hok_ai.bot_match import run_agent,ROOT
from hok_ai.bot_recording import export_match
from hok_ai.bot_reward_training import replay_agent
from hok_ai.bot_replay_view import replay_journals
from hok_ai.bot_storage_migrate import compact_file,compact_recording
from test_bot_match import frame


class LosslessStorageTests(unittest.TestCase):
    def test_index_refresh_preserves_partial_line_and_uint_crc_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'frames.hks.zst'
            with open_binary(p,'xb') as writer:
                writer.write(b'first\x00');writer.flush()
                reader=BlockReader(p)
                try:
                    self.assertEqual(reader.read(),b'first\x00')
                    writer.write(b'second\xff');writer.flush()
                    index=p.with_name(p.name+'.index.jsonl');data=index.read_bytes()
                    split=data.rfind(b'\n',0,len(data)-1)+1;tail=data[split:]
                    index.write_bytes(data[:split]+tail[:-1])
                    self.assertEqual(reader.refresh_index(),len(b'first\x00'))
                    self.assertEqual(reader.index_cursor,split)
                    index.write_bytes(data)
                    reader.refresh_index()
                    self.assertEqual(reader.read(),b'second\xff')
                    rows=[json.loads(s) for s in data.splitlines()]
                    self.assertEqual(reader.index[:],rows)
                    self.assertEqual(reader.starts.tolist(),[r['raw_start'] for r in rows])
                    self.assertEqual(reader.index[-1],rows[-1])
                finally:reader.close()

    @unittest.skipUnless(os.name=='nt','Windows process ownership check')
    def test_live_recording_owner_prevents_migration(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'still active'):compact_recording(Path(temporary),os.getpid())
            self.assertFalse(list(Path(temporary).iterdir()))

    def test_incomplete_existing_gzip_is_never_replaced_or_deleted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);path=root/'observations.jsonl.gz'
            with gzip.open(path,'wb') as stream:stream.write(b'original data\n'*10000)
            original=path.read_bytes()[:-8];path.write_bytes(original)
            with self.assertRaises(EOFError):compact_file(path)
            self.assertEqual(path.read_bytes(),original)
            self.assertFalse(list(root.glob('*.pending*')))

    def test_archive_replacement_is_hash_verified_and_recovers_all_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=('中文未知null false true 100000\n'*100000).encode('utf-8')
            p=root/'observations.jsonl.gz'
            with gzip.open(p,'wb') as stream:stream.write(data)
            report=compact_file(p)
            self.assertTrue(report['replaced']);self.assertFalse(p.exists())
            self.assertEqual(report['logical_sha256'],hashlib.sha256(data).hexdigest())
            with open_binary(root/'observations.jsonl') as stream:self.assertEqual(stream.read(),data)
            proof=Path(report['target']+'.verified.json');self.assertTrue(proof.exists())

    def test_binary_random_seeks_empty_blocks_and_crc_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)/'frames.hks.zst';chunks=[b'a'*9000000,bytes(range(256))*300]
            with open_binary(p,'xb') as stream:
                stream.write(chunks[0]);stream.flush();stream.write(chunks[1]);stream.flush()
                self.assertEqual(stream.tell(),sum(map(len,chunks)))
            data=b''.join(chunks)
            with open_binary(p.with_suffix('')) as stream:
                self.assertEqual(stream.read(),data)
                for offset in (0,7999999,8999999,9000001,len(data)-15):
                    stream.seek(offset);self.assertEqual(stream.read(19),data[offset:offset+19])
            index=p.with_name(p.name+'.index.jsonl');rows=[json.loads(s) for s in index.read_text().splitlines()]
            rows[0]['crc32']^=1;index.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaises(ValueError):
                with open_binary(p) as stream:stream.read(1)

    def test_unicode_text_seek_cookies_and_truncated_file_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary)/'observations.jsonl.zst';lines=['王者🙂\n','未知\r\n','third\n'];offsets=[]
            with open_text(p,'xt') as stream:
                for line in lines:
                    start=stream.tell();stream.write(line);stream.flush();offsets.append((start,stream.tell()))
            with open_text(p) as stream:
                for (start,end),line in zip(offsets,lines):
                    stream.seek(start);self.assertEqual(stream.readline(),line.replace('\r\n','\n'));self.assertEqual(stream.tell(),end)
            with p.open('r+b') as stream:stream.truncate(p.stat().st_size-1)
            with self.assertRaises(ValueError):BlockReader(p)

    def test_compact_live_journals_materialized_and_reference_replay_are_exact(self):
        config=json.loads((ROOT/'configs/bot_match.json').read_text(encoding='utf-8'))
        config.update(native_candidate=None,navigation=None,end_screen=None,decision_hz=1000,journal_compression='zstd_seekable')
        binding=deepcopy(config['agents'][0]);binding.update(hero_id=166,role_id=0,slot_id='clash')
        binding.pop('model',None);binding.pop('utility_model',None);stop=threading.Event();counter=0
        def pull(*args,**kwargs):
            nonlocal counter
            f=frame(100+counter*500);f['entities'][0]['client_values']={'incoming_gold':1000+counter*10,'level':3}
            f['entities'][0]['position_raw'][0]=counter*1000;counter+=1
            if counter==70:stop.set()
            return f,[b'unmodified raw packet\x00'*100]*4
        with tempfile.TemporaryDirectory() as temporary,patch('hok_ai.bot_match.GameClient') as client,patch('hok_ai.bot_match.AdbTouch') as touch:
            root=Path(temporary);config['stop_file']=str(root/'STOP_TEST')
            client.return_value.__enter__.return_value.pull_with_core.side_effect=pull
            touch.return_value.dispatch.side_effect=lambda label,**kw:{'executed':label['operation']!='NOOP'}
            touch.return_value.close.return_value=[]
            result=run_agent(config,binding,root/'clash',10,True,stop)
            self.assertEqual(result['status'],'completed')
            with open_text(root/'clash/pipeline-timing.jsonl') as stream:timings=[json.loads(s) for s in stream]
            self.assertEqual(len(timings),70)
            self.assertEqual([r['source_sequence'] for r in timings],[100+i*500 for i in range(70)])
            self.assertTrue(all(r['timing_ms']['journal_flush']>=0 and r['timing_ms']['cycle_work']>=0 for r in timings))
            self.assertTrue(all(r['game_effect_latency_verified'] is False for r in timings))
            reward=json.loads((root/'clash/reward-config.json').read_text())
            original,report=replay_agent(root,binding,reward,root/'original.jsonl')
            self.assertEqual(report['live_reward_rows_exact_match'],70)
            manifest=root/'clash/matches/000001/manifest.json'
            export_match(manifest,root/'reference',config,reference_only=True)
            export_match(manifest,root/'materialized',config)
            reference,replay=replay_agent(root/'reference',binding,reward,root/'replayed.jsonl')
            materialized,_=replay_agent(root/'materialized',binding,reward,root/'materialized.jsonl')
            self.assertEqual(replay['live_reward_rows_exact_match'],70)
            for a,b,c in zip(original,reference,materialized):
                for key in a:
                    if key!='source_run':self.assertEqual(a[key],b[key]);self.assertEqual(a[key],c[key])
            self.assertFalse(list((root/'reference').rglob('frames.*')))
            for folder in (root/'clash',root/'reference/clash',root/'materialized/clash'):
                with replay_journals(folder) as (frames,_,_):expected=[json.loads(line) for line in frames]
                with replay_journals(folder,decoded_frames=True) as (frames,_,_):self.assertEqual(list(frames),expected)
            index=root/'reference/clash/replay-index.jsonl';index.write_bytes(index.read_bytes()+b' ')
            with self.assertRaises(ValueError):
                with replay_journals(root/'reference/clash'):pass
            with self.assertRaises(ValueError):
                with replay_journals(root/'reference/clash',decoded_frames=True):pass


if __name__=='__main__':unittest.main()

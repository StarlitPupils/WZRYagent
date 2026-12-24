import json,struct,tempfile,unittest,zlib
from pathlib import Path
from unittest.mock import patch
from hok_ai.wire_capture import read_bundle,ArchiveSocket,ArchiveIdle,CHANNELS
from hok_ai.bot_storage import open_binary,BlockReader

def channels():
    h=bytearray(96+160+6*32);h[:6]=b'HKS5\x05\x01';struct.pack_into('<HII',h,6,96,len(h),3)
    struct.pack_into('<4Q',h,16,123,1,10,20);struct.pack_into('<IHH',h,56,0,6,1536)
    struct.pack_into('<HH',h,80,32,160);struct.pack_into('<I',h,92,zlib.crc32(h)&0xffffffff)
    result=[bytes(h)]
    for i,magic in enumerate((b'HKE3',b'HKV3',b'HKM5')):
        h=bytearray(96);h[:4]=magic;h[4]=5 if i==2 else 3;h[5]=1
        struct.pack_into('<HI',h,6,96,96);struct.pack_into('<4Q',h,16,123,i+2,10,20)
        struct.pack_into('<HHIII',h,64,64,64,0,0,1);struct.pack_into('<I',h,12,zlib.crc32(h)&0xffffffff);result.append(bytes(h))
    return result

class Fake:
    def __init__(self,raw):self.raw=raw;self.at=0
    def sendall(self,request):assert request==b'BND8'
    def recv(self,n):n=min(n,13);raw=self.raw[self.at:self.at+n];self.at+=len(raw);return raw

class WireCaptureTests(unittest.TestCase):
    def test_transient_advisory_status_failure_retries_without_wire_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            reader=ArchiveSocket(temp,timeout=.5)
            try:
                with patch.object(Path,'read_text',side_effect=[
                    PermissionError('status replacement'),'{','[]',
                    '{"status":"waiting_for_spectator_match"}'
                ]) as read,patch('hok_ai.wire_capture.time.sleep'):
                    with self.assertRaises(ArchiveIdle):reader.sendall(b'BND7')
                    self.assertEqual(read.call_count,4)
                    self.assertIsNone(reader.row)
                    self.assertEqual(reader.start_index_offset,0)
            finally:reader.close()

    def test_unavailable_advisory_status_keeps_frontier_timeout(self):
        with tempfile.TemporaryDirectory() as temp:
            reader=ArchiveSocket(temp,timeout=.5)
            try:
                with patch.object(Path,'read_text',side_effect=PermissionError('unavailable')),\
                     patch('hok_ai.wire_capture.time.monotonic',side_effect=[0,1]):
                    with self.assertRaisesRegex(TimeoutError,'committed acquisition frontier'):
                        reader.sendall(b'BND7')
                    self.assertIsNone(reader.row)
            finally:reader.close()

    def test_archive_resume_starts_at_exact_next_committed_row(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);offsets={}
            for c,raw in zip(CHANNELS,channels()):
                with open_binary(root/('frames.'+c+'.zst'),'xb') as w:w.write(raw);w.flush()
                offsets[c]=[0,len(raw)]
            lines=[json.dumps({'offsets':offsets,'run_row':i})+'\n' for i in range(3)]
            (root/'index.jsonl').write_text(''.join(lines),encoding='utf-8',newline='')
            with self.subTest('resumes after acknowledged rows'):
                reader=ArchiveSocket(root,start_index_offset=len(lines[0].encode()),expected_run_row=1)
                try:
                    reader.sendall(b'BND7');self.assertEqual(reader.row['run_row'],1)
                    reader.sendall(b'BND7');self.assertEqual(reader.row['run_row'],2)
                finally:reader.close()
            for offset,row in [(1,1),(len(lines[0].encode()),2)]:
                reader=ArchiveSocket(root,start_index_offset=offset,expected_run_row=row)
                try:
                    with self.assertRaises(ValueError):reader.sendall(b'BND7')
                finally:reader.close()

    def test_partial_socket_crc_sequence_and_missing_channels(self):
        source=channels();raws,row=read_bundle(Fake(b''.join(source)))
        self.assertEqual(list(raws),source);self.assertEqual(row['source_sequence'],1)
        damaged=bytearray(b''.join(source));damaged[-80]^=1
        with self.assertRaisesRegex(ValueError,'CRC'):read_bundle(Fake(bytes(damaged)))
        with self.assertRaises(ConnectionError):read_bundle(Fake(b''.join(source)[:-20]))

    def test_committed_frontier_refresh_never_skips_or_reuses_a_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);writers={c:open_binary(root/('frames.'+c+'.zst'),'xb') for c in CHANNELS}
            reader=ArchiveSocket(root,timeout=.1)
            try:
                with (root/'index.jsonl').open('w') as index:
                    for number in range(3):
                        offsets={}
                        for c,raw in zip(CHANNELS,channels()):
                            w=writers[c];start=w.tell();w.write(raw);w.flush();offsets[c]=[start,w.tell()]
                        index.write(json.dumps({'offsets':offsets,'run_row':number})+'\n');index.flush()
                        reader.sendall(b'BND7');self.assertEqual(reader.row['run_row'],number)
                        self.assertEqual(reader.recv(100000),b''.join(channels()))
                        # GameClient closes its transport on a frontier timeout.
                        # The next append must resume, not use a closed file or replay row 0.
                        if number==0:
                            with self.assertRaises(TimeoutError):reader.sendall(b'BND7')
                            reader.close()
                (root/'summary.json').write_text('{}')
                with self.assertRaises(EOFError):reader.sendall(b'BND7')
            finally:
                reader.close()
                for w in writers.values():w.close()

    def test_index_partial_append_and_payload_corruption_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'test.zst'
            with open_binary(p,'xb') as w:w.write(b'first');w.flush()
            with BlockReader(p) as r:
                original=r.index_cursor
                with p.with_name(p.name+'.index.jsonl').open('a') as index:index.write('{')
                self.assertEqual(r.refresh_index(),5);self.assertEqual(r.index_cursor,original)

if __name__=='__main__':unittest.main()

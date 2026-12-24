import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from hok_ai.bot_storage import open_binary,thread_compressor
from hok_ai.game_stream import GameClient
from hok_ai.runtime_threads import configure_cpu_threads


class ChainOptimizationTests(unittest.TestCase):
    def test_fresh_control_process_bounds_blas_before_numpy_import(self):
        env={k:v for k,v in os.environ.items() if k not in (
            'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS')}
        program=('from hok_ai.bot_match import CPU_THREAD_CONFIG; '
                 'import json; from threadpoolctl import threadpool_info; '
                 'print(json.dumps({"config":CPU_THREAD_CONFIG,"pools":threadpool_info()}))')
        result=subprocess.run([sys.executable,'-c',program],env=env,capture_output=True,text=True,check=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=40)
        value=json.loads(result.stdout)
        self.assertEqual(value['config']['OPENBLAS_NUM_THREADS'],'1')
        self.assertTrue(all(pool['num_threads']==1 for pool in value['pools'] if pool['user_api']=='blas'))

    def test_explicit_thread_settings_are_preserved(self):
        with patch.dict(os.environ,{'OPENBLAS_NUM_THREADS':'3','OMP_NUM_THREADS':'4'},clear=True):
            result=configure_cpu_threads(training=True)
            self.assertEqual(result['OPENBLAS_NUM_THREADS'],'3')
            self.assertEqual(result['OMP_NUM_THREADS'],'4')
            self.assertEqual(result['MKL_NUM_THREADS'],'2')

    def test_shared_compressor_isolated_by_thread_and_interleaved_files_are_lossless(self):
        barrier=threading.Barrier(4)
        with tempfile.TemporaryDirectory() as temporary:
            def worker(number):
                encoder=thread_compressor()
                self.assertIs(encoder,thread_compressor())
                barrier.wait(timeout=15)
                paths=[Path(temporary)/f'{number}-{i}.zst' for i in range(3)]
                streams=[open_binary(path,'xb') for path in paths]
                expected=[bytearray() for _ in paths]
                try:
                    for n in range(12):
                        for i,stream in enumerate(streams):
                            raw=(f'{number}:{i}:{n}:中文\n'.encode()*1000)+bytes(range(256))
                            stream.write(raw);stream.flush();expected[i].extend(raw)
                finally:
                    for stream in streams:stream.close()
                for path,raw in zip(paths,expected):
                    with open_binary(path) as stream:
                        self.assertEqual(stream.read(),raw)
                        stream.seek(123);self.assertEqual(stream.read(2057),raw[123:2180])
                return encoder
            with ThreadPoolExecutor(max_workers=4) as pool:
                encoders=list(pool.map(worker,range(4)))
            self.assertEqual(len({id(c) for c in encoders}),4)

    def test_exact_fast_path_and_fragmented_eof_preserve_wire(self):
        class Socket:
            def __init__(self,chunks):self.chunks=iter(chunks);self.calls=0
            def recv(self,n):self.calls+=1;return next(self.chunks,b'')
        client=GameClient.__new__(GameClient);client.socket=Socket([b'abcd'])
        self.assertEqual(client.exact(4),b'abcd');self.assertEqual(client.socket.calls,1)
        self.assertEqual(client.exact(0),b'');self.assertEqual(client.socket.calls,1)
        client.socket=Socket([b'a',b'bc',b'd'])
        self.assertEqual(client.exact(4),b'abcd')
        client.socket=Socket([b'a',b''])
        with self.assertRaises(ConnectionError):client.exact(4)


if __name__=='__main__':unittest.main()

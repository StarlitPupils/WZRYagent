from concurrent.futures import Future,ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from hok_ai.bot_storage import BlockWriter,BlockReader,MAGIC


class AsyncCompressionTests(unittest.TestCase):
    def test_prepared_block_is_invisible_until_flush_and_append_preserves_order(self):
        with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(max_workers=1) as pool:
            path=Path(tmp)/'journal.zst'
            with BlockWriter(path) as writer:
                writer.flush()
                reader=BlockReader(path)
                self.addCleanup(reader.close)
                writer.write(b'first\0');self.assertTrue(writer.begin_compression(pool))
                pending=writer.pending_compression;pending.result(timeout=5)
                self.assertFalse(writer.begin_compression(pool))
                self.assertIs(writer.pending_compression,pending)
                self.assertEqual(writer.tell(),6)
                self.assertEqual(reader.refresh_index(),0)
                # Appending waits and commits the earlier block before mutating it.
                writer.write(b'second\xff');writer.flush()
                self.assertEqual(reader.refresh_index(),13)
                self.assertEqual(reader.read(),b'first\0second\xff')
                self.assertIsNone(writer.pending_compression)
                reader.close()

    def test_compressor_failure_never_publishes_an_index_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'journal.zst';writer=BlockWriter(path)
            writer.flush()
            future=Future();future.set_exception(RuntimeError('injected compressor failure'))
            executor=Mock();executor.submit.return_value=future
            writer.write(b'uncommitted');writer.begin_compression(executor)
            with self.assertRaisesRegex(RuntimeError,'injected'):writer.flush()
            self.assertEqual(path.read_bytes(),MAGIC)
            self.assertEqual(writer.index_path.read_bytes(),b'')
            with self.assertRaisesRegex(RuntimeError,'injected'):writer.close()


import os
from pathlib import Path
import tempfile
import time
import unittest

from hok_ai.bot_ntfs_archive import allocated_bytes,compact_legacy


@unittest.skipUnless(os.name=='nt','Windows transparent compression')
class LegacyCompressionTests(unittest.TestCase):
    def test_immutable_evidence_same_path_bytes_and_fewer_allocated_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);folder=root/'legacy';folder.mkdir();path=folder/'packet.hks'
            raw=b'native original bytes \x00'*100000;path.write_bytes(raw)
            moment=time.time()-7200;os.utime(path,(moment,moment));allocated_before=allocated_bytes(path)
            report=compact_legacy(root,['legacy'],root/'report.json')
            self.assertEqual(len(report['files']),1)
            self.assertEqual(report['files'][0]['returncode'],0)
            self.assertEqual(path.read_bytes(),raw);self.assertLess(allocated_bytes(path),allocated_before)
            self.assertEqual(report['files'][0]['sha256'],report['files'][0]['sha256_after'])
            self.assertEqual(len(compact_legacy(root,['legacy'],root/'report.json')['files']),1)

    def test_recent_writers_and_directories_outside_scope_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);folder=root/'legacy';folder.mkdir();path=folder/'packet.hks'
            raw=b'current recording'*100000;path.write_bytes(raw)
            report=compact_legacy(root,['legacy'],root/'report.json')
            self.assertEqual(report['files'],[]);self.assertEqual(path.read_bytes(),raw)
            with self.assertRaises(ValueError):compact_legacy(root,['..'],root/'report.json')


if __name__=='__main__':unittest.main()

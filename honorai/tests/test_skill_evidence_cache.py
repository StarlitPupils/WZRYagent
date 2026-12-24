import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hok_ai.bot_skill_effects import update_evidence
from hok_ai.bot_storage import open_binary
from hok_ai.skill_evidence_cache import seed_evidence
from test_skill_effect_learning import effects_frame


class SkillEvidenceCacheTests(unittest.TestCase):
    def fixture(self,root):
        source=root/'source';folder=source/'observer/matches/000001';folder.mkdir(parents=True)
        rows=[]
        with open_binary(source/'observer/observations.jsonl.zst','xb') as archive:
            for i in range(3):
                f=effects_frame(100+i*100,1+i);f['sequence']=i
                start=archive.tell();archive.write((json.dumps(f)+'\n').encode());archive.flush()
                rows.append(dict(run_row=i,source_sequence=i,offsets={'observations':[start,archive.tell()]}))
        (folder/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        manifest=folder/'manifest.json'
        manifest.write_text(json.dumps(dict(observer_match_id='m',records=2)),encoding='utf-8')
        prior=root/'prior';prior.mkdir();update_evidence(source,prior)
        return source,folder,manifest,prior,rows

    def test_warm_increment_equals_cold_events_tracker_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,folder,manifest,prior,_=self.fixture(root)
            original=(prior/'skill-effect-state.json').read_bytes()
            manifest.write_text(json.dumps(dict(observer_match_id='m',records=3)),encoding='utf-8')
            warm=root/'warm';cold=root/'cold';cold.mkdir()
            result=seed_evidence(prior,source,warm)
            self.assertTrue(result['reused']);self.assertEqual(result['reused_frames'],2)
            self.assertEqual(result['new_frames'],1)
            self.assertEqual(update_evidence(source,warm),update_evidence(source,cold))
            for name in ('observed-skill-effects.jsonl','skill-effect-state.json'):
                self.assertEqual((warm/name).read_bytes(),(cold/name).read_bytes())
            self.assertEqual((prior/'skill-effect-state.json').read_bytes(),original)
            self.assertEqual(json.loads((warm/'evidence-extraction-progress.json').read_text())['processed_frames'],1)

    def test_reject_changed_selection_archive_events_state_and_code(self):
        for change in ('selection','archive','events','state','implementation'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);source,folder,manifest,prior,rows=self.fixture(root)
                if change=='selection':
                    rows[0]['source_sequence']=999
                    (folder/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
                elif change=='archive':
                    with (source/'observer/observations.jsonl.zst').open('r+b') as stream:
                        stream.seek(40);stream.write(b'changed')
                elif change=='events':(prior/'observed-skill-effects.jsonl').write_text('{}\n',encoding='utf-8')
                elif change=='state':
                    p=prior/'skill-effect-state.json';data=json.loads(p.read_text());data['tracker']['tick']=9999
                    p.write_text(json.dumps(data),encoding='utf-8')
                if change=='implementation':
                    with patch('hok_ai.skill_evidence_cache.implementation_digest',return_value='different'):
                        result=seed_evidence(prior,source,root/'warm')
                else:result=seed_evidence(prior,source,root/'warm')
                self.assertFalse(result['reused']);self.assertFalse((root/'warm').exists())

    def test_earlier_inserted_match_rejects_prefix_and_existing_output_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source,folder,manifest,prior,rows=self.fixture(root)
            before=source/'observer/matches/000000';before.mkdir()
            (before/'manifest.json').write_text(json.dumps(dict(observer_match_id='earlier',records=1)),encoding='utf-8')
            first=copy.deepcopy(rows[0]);first['run_row']=-1
            (before/'index.jsonl').write_text(json.dumps(first)+'\n',encoding='utf-8')
            self.assertFalse(seed_evidence(prior,source,root/'warm')['reused'])
            data=(prior/'skill-effect-state.json').read_bytes()
            self.assertFalse(seed_evidence(prior,source,prior)['reused'])
            self.assertEqual((prior/'skill-effect-state.json').read_bytes(),data)

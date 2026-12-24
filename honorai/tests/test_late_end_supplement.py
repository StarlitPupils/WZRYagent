import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from hok_ai.bot_end_supplement import effective_manifest,write_supplement,supplement_version
from hok_ai.bot_episode import EpisodeTracker
from hok_ai.bot_match import ROOT
from hok_ai.bot_match_training import pending_matches
from test_bot_match import frame


class LateEndSupplementTests(unittest.TestCase):
    def prepare(self,root):
        agent=root/'roam';folder=agent/'matches/000001';folder.mkdir(parents=True)
        (agent/'reward-config.json').write_bytes((ROOT/'configs/native_role_reward.json').read_bytes())
        tracker=EpisodeTracker();tracker.observe(frame(100));tracker.observe(frame(600))
        manifest={'schema':'native-match-index-v1','slot':'roam','match_index':1,'status':'closed',
            'episode':tracker.finish('telemetry_unavailable'),'outcome':None,'winner_verified':False,
            'authoritative_agent_directory':str(agent),'records':40,'last_run_row':39,'first_run_row':0}
        path=folder/'manifest.json';path.write_text(json.dumps(manifest),encoding='utf-8')
        end=json.loads((ROOT/'configs/bot_role_end_evidence_training_20261020.json').read_text(encoding='utf-8'))['end_screen']
        evidence=[{'path':str(ROOT/v['path']),'sha256':v['sha256'],'captured_unix_s':10+i} for i,v in enumerate(end['victory_variants'])]
        return path,end,evidence

    def test_late_outcome_preserves_original_and_processed_match_is_requeued_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);path,end,evidence=self.prepare(root);before=path.read_bytes();key=str(path.resolve())
            self.assertEqual(pending_matches(root,{key:'old'}),[])
            projected=write_supplement(path,'victory',evidence,end)
            self.assertEqual(path.read_bytes(),before)
            self.assertTrue(projected['winner_verified']);self.assertEqual(projected['outcome']['reward'],5)
            self.assertFalse(projected['complete_start_to_end'])
            self.assertEqual(len(pending_matches(root,{key:'old'})),1)
            self.assertEqual(pending_matches(root,{key:'old'},outcome_versions={key:supplement_version(path)}),[])
            with self.assertRaises(FileExistsError):write_supplement(path,'victory',evidence,end)

    def test_wrong_manifest_digest_reward_or_evidence_is_rejected(self):
        for change in ('digest','reward','timestamp','picture_hash','winner'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as temporary:
                path,end,evidence=self.prepare(Path(temporary));write_supplement(path,'victory',evidence,end)
                target=path.parent/'end-outcome-supplement.json';data=json.loads(target.read_text(encoding='utf-8'))
                if change=='digest':data['manifest_sha256']='0'*64
                elif change=='reward':data['outcome']['reward']=999
                elif change=='timestamp':data['evidence'][1]['captured_unix_s']=10
                elif change=='picture_hash':data['evidence'][0]['sha256']='0'*64
                else:data['outcome']['episode']['winner']=2
                target.write_text(json.dumps(data),encoding='utf-8')
                with self.assertRaises(ValueError):effective_manifest(path)


if __name__=='__main__':unittest.main()

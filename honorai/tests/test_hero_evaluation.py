import json
from pathlib import Path
import tempfile
import unittest
import torch

from hok_ai.bot_observer_training import ObserverPolicy,SCHEMA
from hok_ai.bot_storage import open_text
from hok_ai.hero_evaluation import evaluate_source
from test_bot_observer import example_rows


class HeroReplayEvaluationTests(unittest.TestCase):
    def fixture(self,root,spectator):
        source=root/'capture';evidence=root/'evidence';output=root/'evaluation'
        (source/'observer').mkdir(parents=True);evidence.mkdir()
        (source/'config.json').write_text(json.dumps({'observation_mode':'spectator' if spectator else 'player_match'}),encoding='utf-8')
        rows=example_rows(22,match='actual-spectator-match')
        for row in rows:
            row.update(hero_id=536,observation_mode='spectator',relation_to_observer='spectated',training_split_group='session')
            row['actor_identity'][2]=536
        with open_text(source/'observer/demonstrations.jsonl.zst','xt') as stream:
            for row in rows:stream.write(json.dumps(row)+'\n')
        model=ObserverPolicy();checkpoint=root/'candidate.pt'
        torch.save({'schema':SCHEMA,'teacher_hero_ids':model.teacher_hero_ids.tolist(),'model':model.state_dict(),
            'trained_role_hero_pairs':[[0,536]]},checkpoint)
        report={'cooldown_heads_enabled':[False]*7,'match_splits':{'actual-spectator-match':'train'}}
        return source,evidence,checkpoint,output,report

    def test_spectator_replay_uses_actual_hero_and_preserves_diagnostic_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,evidence,checkpoint,output,report=self.fixture(Path(tmp),True)
            result=evaluate_source(source,evidence,checkpoint,output,['actual-spectator-match'],report)
            self.assertEqual(len(result['actors']),1)
            actor=result['actors'][0]
            self.assertEqual(actor['hero_id'],536);self.assertEqual(actor['role_id'],0)
            self.assertEqual(actor['partition'],'train');self.assertTrue(actor['is_replay_diagnostic'])
            self.assertFalse(actor['model_controls_actor']);self.assertGreater(actor['metrics']['samples'],0)
            self.assertTrue((output/'evaluation.json').is_file())

    def test_player_replay_still_rejects_unexpected_specialist_hero(self):
        with tempfile.TemporaryDirectory() as tmp:
            source,evidence,checkpoint,output,report=self.fixture(Path(tmp),False)
            with self.assertRaisesRegex(ValueError,'Role/hero mismatch'):
                evaluate_source(source,evidence,checkpoint,output,['actual-spectator-match'],report)


if __name__=='__main__':unittest.main()

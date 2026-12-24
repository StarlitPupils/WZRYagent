import unittest
from hok_ai.policy_promotion import evaluate_challenger


def games(n=20):
    result=[]
    for pair in range(n):
        for side in (1,2):
            result.append(dict(match_id=f'{pair}-{side}',evaluation_pair_id=str(pair),capture_group='holdout',
                candidate_sha256='new',champion_sha256='old',candidate_camp=side,winner_camp=side,
                full_match=True,identity_time_verified=True,coordinates_verified=True,
                five_role_policy_control_verified=True,no_safety_override=True,reward_outcome_verified=True,
                metrics=dict(input_start_latency_p95_ms=120.,tower_deaths=0,invalid_target_casts=0)))
    return result


class PromotionTests(unittest.TestCase):
    def evaluate(self,rows):
        return evaluate_challenger(rows,candidate_sha='new',champion_sha='old',training_groups=['train'],minimum_pairs=20)

    def test_complete_pairs_may_pass_review_but_never_claim_professional_strength(self):
        r=self.evaluate(games());self.assertTrue(r['eligible_for_review'])
        self.assertFalse(r['automatic_promotion']);self.assertFalse(r['professional_strength_verified'])

    def test_training_overlap_duplicate_unknown_outcome_and_incomplete_pair_fail(self):
        for field,value in [('capture_group','train'),('winner_camp',None),('coordinates_verified',False)]:
            rows=games();rows[0][field]=value
            self.assertFalse(self.evaluate(rows)['eligible_for_review'])
        rows=games();rows.append(rows[0]);self.assertFalse(self.evaluate(rows)['eligible_for_review'])
        self.assertFalse(self.evaluate(games()[:-1])['eligible_for_review'])

    def test_losses_and_latency_regression_block_review(self):
        rows=games()
        for r in rows:r['winner_camp']=3-r['candidate_camp']
        self.assertFalse(self.evaluate(rows)['eligible_for_review'])
        rows=games();rows[0]['metrics']['input_start_latency_p95_ms']=151
        self.assertFalse(self.evaluate(rows)['eligible_for_review'])

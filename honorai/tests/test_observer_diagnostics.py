import unittest
from hok_ai.observer_diagnostics import previous_direction,motion_scene,MotionMetrics,forecast_margin_grid,read_effect_events
import math
import json,tempfile
from pathlib import Path


def row(previous,truth,hero=166,role=0):
    motion=[0.]*8
    if previous is not None:
        motion=[math.cos((previous%16)*math.tau/16),math.sin((previous%16)*math.tau/16),float(previous==16),1.,0.,0.,0.,0.]
    return dict(hero_id=hero,role_id=role,direction_proxy=truth,motion_history=motion)


class MotionDiagnosticTests(unittest.TestCase):
    def test_saved_effect_order_matches_authoritative_training_reader_with_ties_and_duplicates(self):
        from hok_ai.bot_skill_effects import update_evidence
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();output=root/'output';output.mkdir()
            events=[dict(match_id='m',first_observed_tick_ms=100,event_id=x,core_slot=s) for x,s in [('z',1),('a',2),('z',3)]]
            path=output/'observed-skill-effects.jsonl';path.write_text(''.join(json.dumps(x)+'\n' for x in events),encoding='utf-8')
            self.assertEqual(read_effect_events(path),update_evidence(source,output))
            self.assertEqual([x['event_id'] for x in read_effect_events(path)],['a','z'])
            self.assertEqual(read_effect_events(path)[-1]['core_slot'],3)

    def test_disjoint_scenes_circular_angles_and_unknown_history(self):
        for a,b,scene in [(None,0,'history_unknown'),(0,None,'direction_unknown'),(16,16,'remain_stopped'),
                (3,3,'straight'),(16,3,'start_moving'),(3,16,'stop_moving'),
                (15,0,'turn_small_22_5_to_45_degrees'),(2,7,'turn_large_over_45_degrees')]:
            self.assertEqual(previous_direction(row(a,b)),a);self.assertEqual(motion_scene(row(a,b)),scene)

    def test_gap_decomposition_is_exact_and_hero_roles_do_not_merge(self):
        metrics=MotionMetrics()
        for a,b,p,hero,role in [(0,0,1,166,0),(0,1,1,166,0),(0,2,3,166,5),(None,2,2,107,1)]:
            probabilities=[0.]*17;probabilities[p]=1.;metrics.observe(row(a,b,hero,role),probabilities)
        report=metrics.report();all=report['all'];c=all['counts']
        self.assertEqual(c['paired'],3);self.assertEqual(c['unknown_previous_direction'],1)
        self.assertEqual(c['baseline_correct_model_wrong'],1);self.assertEqual(c['baseline_wrong_model_correct'],1)
        self.assertEqual(all['model_minus_baseline'],0.)
        self.assertEqual(report['hero_role:166:5']['counts']['observations'],1)
        self.assertAlmostEqual(all['moving_mean_angle_error_degrees'],11.25)

    def test_margin_grid_keeps_baseline_endpoint_and_reports_turn_tradeoff(self):
        metrics=MotionMetrics();records=[]
        for a,b,p in [(0,0,1),(0,1,1)]:
            probabilities=[0.]*17;probabilities[p]=.8;probabilities[a]=.2
            records.append(metrics.observe(row(a,b),probabilities))
        grid=forecast_margin_grid(records)
        self.assertEqual(grid['rows'][0]['direction_change_accuracy'],1.)
        self.assertEqual(grid['rows'][-1]['paired_accuracy'],.5)
        self.assertEqual(grid['rows'][-1]['direction_change_accuracy'],0.)
        self.assertFalse(grid['controls_device'])
        with self.assertRaises(ValueError):metrics.observe(row(0,0),[0.]*17)

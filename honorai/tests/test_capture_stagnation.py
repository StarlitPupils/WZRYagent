from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from test_bot_match import entity,frame
from hok_ai.capture_stagnation import EnemyStagnationGuard,current_alert_notice
from unittest.mock import patch
from hok_ai.bot_observer_training import integrity_filter,load_samples
from hok_ai.bot_storage import open_text
from test_bot_observer import example_rows


def observation(second,moving=False,cd=0):
    f=frame(int(second*1000)+100)
    f['entities']=[entity(1,1)]+[entity(i,2,10000*i+(second*100 if moving else 0),0,hero=166) for i in (2,3,4)]
    for a in f['entities'][1:]:
        a['client_skills']=[{'core_slot':2,'config_id':16620,'cooldown_ms':cd,'is_cd_ready':cd==0}]
    return f


class CaptureStagnationTests(unittest.TestCase):
    def test_archived_processing_delay_does_not_invent_20_seconds_of_capture(self):
        guard=EnemyStagnationGuard()
        for index in range(23):
            f=observation(index/2)
            f['source_capture']={'bundle_receive_perf_ns':int((100+index/2)*1e9)}
            with patch('hok_ai.capture_stagnation.time.monotonic',return_value=500+index):
                report=guard.check(f)
            self.assertFalse(report['new_alert'])
        self.assertEqual(report['timer_clock_domain'],'source_bundle_receive_monotonic')
        # Source elapsed time still enforces the original 20-second requirement.
        for index in range(23,41):
            f=observation(index/2);f['source_capture']={'bundle_receive_perf_ns':int((100+index/2)*1e9)}
            report=guard.check(f)
        self.assertTrue(report['new_alert'])

    def test_inactive_match_clears_an_alert_and_resets_before_next_match(self):
        guard=EnemyStagnationGuard()
        for second in range(21):guard.check(observation(second),second)
        result=guard.check(observation(21),21,active=False)
        self.assertTrue(result['alert_resolved']);self.assertFalse(result['learning_blocked'])
        self.assertEqual(result['status'],'unavailable')
        self.assertFalse(guard.check(observation(22),22)['new_alert'])

    def test_stale_history_keeps_fault_evidence_but_does_not_raise_live_popup(self):
        with patch('hok_ai.capture_stagnation.time.monotonic_ns',return_value=200_000_000_000):
            self.assertFalse(current_alert_notice({'source_capture':{'bundle_receive_perf_ns':100_000_000_000}}))
            self.assertTrue(current_alert_notice({'source_capture':{'bundle_receive_perf_ns':199_000_000_000}}))
            self.assertFalse(current_alert_notice({'source_capture':{'bundle_receive_perf_ns':199_000_000_000}},active=False))
            self.assertFalse(current_alert_notice({'analysis_queue_delay_ms':20000}))

    def test_three_positions_alert_at_20_seconds_not_earlier(self):
        guard=EnemyStagnationGuard()
        for second in range(20):self.assertFalse(guard.check(observation(second),second)['learning_blocked'])
        report=guard.check(observation(20),20)
        self.assertTrue(report['new_alert']);self.assertEqual(report['suspected_enemy_count'],3)
        self.assertFalse(report['source_fault_verified'])
        self.assertFalse(guard.check(observation(21),21)['new_alert'])

    def test_three_frozen_positive_cds_alert_despite_moving_and_quality_mask(self):
        guard=EnemyStagnationGuard()
        for second in range(21):
            f=observation(second,True,5000)
            for a in f['entities'][1:]:a['cooldown_source_quality']={'2':{'usable_for_decision_and_learning':False}}
            r=guard.check(f,second)
        self.assertTrue(r['learning_blocked']);self.assertEqual(r['position_stagnation'],[])
        self.assertEqual(len(r['positive_cooldown_stagnation']),3)

    def test_zero_cooldowns_and_normally_decreasing_cds_are_not_stale(self):
        for kind in ('ready','decreasing'):
            guard=EnemyStagnationGuard()
            for second in range(31):
                r=guard.check(observation(second,True,0 if kind=='ready' else 60000-second*1000),second)
                self.assertFalse(r['learning_blocked'])

    def test_dead_paused_and_duplicate_observations_do_not_count_as_three(self):
        for kind in ('dead','paused','duplicate'):
            guard=EnemyStagnationGuard()
            for second in range(21):
                f=observation(second)
                if kind=='dead':f['entities'][-1]['client_control']['is_dead']=True
                if kind=='paused':f['match_clock']['paused']=True
                if kind=='duplicate':f['entities']=[f['entities'][0],f['entities'][1],deepcopy(f['entities'][1]),deepcopy(f['entities'][1])]
                r=guard.check(f,second)
            self.assertFalse(r['learning_blocked'])

    def test_mixed_position_and_cooldown_counts_unique_enemies(self):
        guard=EnemyStagnationGuard()
        for second in range(21):
            f=observation(second,False,0);f['entities'][-1]['position_raw'][0]+=100*second
            f['entities'][-1]['client_skills'][0]['cooldown_ms']=5000
            r=guard.check(f,second)
        self.assertTrue(r['learning_blocked']);self.assertEqual(r['suspected_enemy_count'],3)

    def test_recovery_emits_once_and_does_not_suppress_historical_error(self):
        guard=EnemyStagnationGuard()
        for second in range(21):r=guard.check(observation(second),second)
        self.assertTrue(r['new_alert']);error=deepcopy(r)
        f=observation(21);f['entities'][-1]['position_raw'][0]+=1
        recovery=guard.check(f,21)
        self.assertTrue(recovery['alert_resolved']);self.assertFalse(recovery['learning_blocked'])
        self.assertEqual(error['status'],'error')
        self.assertFalse(guard.check(f,22)['alert_resolved'])

    def test_missing_intervals_and_match_reset_restart_the_timer(self):
        guard=EnemyStagnationGuard()
        for second in range(20):guard.check(observation(second),second)
        self.assertFalse(guard.check(observation(25),25)['learning_blocked'])
        reset=observation(0);self.assertFalse(guard.check(reset,26)['learning_blocked'])

    def test_quarantine_removes_overlap_and_an_active_alert_pauses_training(self):
        rows=example_rows(40,'match-1')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'observer').mkdir()
            event={'alert_id':'a','match_id':'match-1','from_tick_ms':1000,'to_tick_ms':2000,'active':True}
            path=root/'observer/capture-integrity-events.jsonl';path.write_text(json.dumps(event)+'\n')
            clean,report=integrity_filter(root,rows);self.assertTrue(report['active'])
            self.assertTrue(all(r['to_tick_ms']<1000 for r in clean))
            event['active']=False;path.write_text(json.dumps(event)+'\n')
            clean,report=integrity_filter(root,rows);self.assertFalse(report['active'])
            self.assertTrue(all(r['to_tick_ms']<1000 or r['from_tick_ms']>2000 for r in clean))
            self.assertGreater(report['excluded_samples'],0)

    def test_mozi_is_a_distinct_teacher_not_relabelled_zhongkui(self):
        row=example_rows(1)[0];row.update(role_id=4,hero_id=108,student_hero_id=175,cross_hero_teacher=True)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'demo.jsonl.zst'
            with open_text(path,'xt') as out:out.write(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Role/hero'):load_samples(path)
            result=load_samples(path,teacher_heroes=(166,107,106,133,108))
            self.assertEqual(result[0]['hero_id'],108);self.assertEqual(result[0]['student_hero_id'],175)


if __name__=='__main__':unittest.main()

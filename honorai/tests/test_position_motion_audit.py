import unittest
from test_capture_stagnation import observation
from hok_ai.position_motion_audit import PositionMotionAudit


def sample(second,jitter=False):
    f=observation(second);f['host_receive_perf_ns']=int((100+second)*1e9)
    if jitter:
        for a in f['entities'][1:]:a['position_raw'][0]+=second%2*10
    return f


class PositionMotionAuditTests(unittest.TestCase):
    def test_jitter_cannot_hide_twenty_second_small_area(self):
        audit=PositionMotionAudit()
        for s in range(21):audit.check(sample(s,True))
        r=audit.report();self.assertEqual(r['maximum_simultaneously_confined_by_camp'][2],3)
        self.assertEqual(r['three_same_camp_confined_windows'],1)
        self.assertFalse(r['source_fault_verified'])
        enemy=next(p for p in r['players'] if p['identity'][-1]==2)
        self.assertEqual(enemy['exact_still_max_game_s'],0)
        self.assertEqual(enemy['small_area_example']['bounding_box_diagonal_raw'],10)

    def test_progressing_clock_legitimate_travel_not_confined(self):
        audit=PositionMotionAudit()
        for s in range(30):
            f=sample(s)
            for a in f['entities']:a['position_raw'][0]+=1000*s
            audit.check(f)
        self.assertEqual(audit.report()['three_same_camp_confined_windows'],0)

    def test_pause_repeated_clock_and_missing_interval_do_not_qualify(self):
        for kind in ('paused','repeated','gap','dead','rewind'):
            audit=PositionMotionAudit()
            for s in range(21):
                f=sample(s)
                if kind=='paused':f['match_clock']['paused']=True
                if kind=='repeated':f['match_clock']['logic_tick_ms']=100
                if kind=='gap' and s>=10:f['host_receive_perf_ns']+=int(10e9)
                if kind=='dead':f['entities'][-1]['client_control']['is_dead']=True
                if kind=='rewind' and s>=10:f['match_clock']['logic_tick_ms']-=10000
                audit.check(f)
            self.assertEqual(audit.report()['three_same_camp_confined_windows'],0,kind)

    def test_window_forgets_old_travel_and_distinguishes_hp_changes(self):
        audit=PositionMotionAudit()
        for s in range(45):
            f=sample(s)
            for a in f['entities']:a['position_raw'][0]+=min(s,20)*1000;a['hp']+=s
            audit.check(f)
        p=next(p for p in audit.report()['players'] if p['identity'][-1]==2)
        self.assertTrue(p['small_area_example']['hp_changed'])
        self.assertGreaterEqual(p['exact_still_max_game_s'],20)

    def test_brief_identity_gaps_do_not_conceal_a_long_freeze(self):
        audit=PositionMotionAudit()
        for s in range(25):
            f=sample(s,True)
            if s%5==2:f['match_clock']=None
            audit.check(f)
        r=audit.report()
        self.assertGreater(r['three_same_camp_confined_windows'],0)
        self.assertGreater(next(p for p in r['players'] if p['identity'][-1]==2)['qualified_twenty_second_windows'],0)

if __name__=='__main__':unittest.main()

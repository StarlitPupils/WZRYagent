import unittest
from hok_ai.capture_cadence import CaptureCadence,capture_hz


class CaptureCadenceTests(unittest.TestCase):
    def test_twenty_hz_capture_is_separate_from_logic_tick_advances(self):
        cadence=CaptureCadence(20)
        for i in range(21):
            f={'session_id':1,'bundle_request_start_perf_ns':i*50_000_000,
                'match_clock':{'source_identity':2,'logic_tick_ms':int(i*50/66)*66}}
            cadence.observe(f,i*50_000_000,i*50_000_000+10_000_000)
        report=cadence.report()
        self.assertEqual(report['actual_capture_hz'],20)
        self.assertEqual(report['request_interval_p95_ms'],50)
        self.assertEqual(report['work_before_status_p95_ms'],10)
        self.assertEqual(report['observed_logic_advances_per_host_second'],15)
        self.assertEqual(report['repeated_logic_intervals'],5)

    def test_gaps_are_included_and_unknown_clock_not_fabricated(self):
        cadence=CaptureCadence(20)
        cadence.observe({},0,20_000_000);cadence.observe({},1_000_000_000,1_030_000_000)
        report=cadence.report()
        self.assertEqual(report['actual_capture_hz'],1)
        self.assertEqual(report['advancing_logic_intervals'],0)
        self.assertEqual(report['repeated_logic_intervals'],0)

    def test_history_is_bounded_and_never_retains_frames(self):
        cadence=CaptureCadence(20,maximum=3)
        for i in range(10):cadence.observe({'large_payload':object()},i*50_000_000,i*50_000_000+1)
        self.assertEqual(len(cadence.rows),3);self.assertEqual(cadence.report()['actual_capture_hz'],20)

    def test_spectator_rate_does_not_change_player_decision_rate(self):
        self.assertEqual(capture_hz({'observation_mode':'spectator','capture_hz':20,'decision_hz':8}),20)
        self.assertEqual(capture_hz({'capture_hz':20,'decision_hz':8}),8)
        self.assertEqual(capture_hz({'observation_mode':'spectator','decision_hz':8}),8)
        self.assertEqual(capture_hz({'observation_mode':'spectator','capture_hz':80}),80)
        with self.assertRaises(ValueError):capture_hz({'decision_hz':80})
        for value in (True,0,81,float('nan'),float('inf'),'20'):
            with self.subTest(value=value),self.assertRaises(ValueError):capture_hz({'observation_mode':'spectator','capture_hz':value})


if __name__=='__main__':unittest.main()

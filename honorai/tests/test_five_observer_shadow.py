from copy import deepcopy
import unittest,tempfile,os
from pathlib import Path
from hok_ai.five_observer_shadow import ForecastHistory,status_is_recent,CommittedSlot
from hok_ai.bot_observation import identity
from hok_ai.neural_shadow import queries,prepare_forecast_rows
from test_bot_observer import sample_frame

class FiveShadowTests(unittest.TestCase):
    def test_player_match_manifest_without_observer_id_has_scoped_slot_identity(self):
        a=CommittedSlot(Path('capture/jungle'),{'role_id':1});b=CommittedSlot(Path('capture/roam'),{'role_id':4})
        self.assertNotEqual(a.match_id({'match_index':1}),b.match_id({'match_index':1}))
        self.assertEqual(a.match_id({'match_index':1,'observer_match_id':'canonical'}),'canonical')
    def test_status_without_timestamp_uses_file_freshness_but_never_hides_an_explicit_stale_stamp(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'live.json';p.write_text('{}');os.utime(p,(100,100))
            self.assertTrue(status_is_recent(p,{},now=105));self.assertFalse(status_is_recent(p,{},now=120))
            self.assertFalse(status_is_recent(p,{'checked_unix_s':50},now=105))
    def history(self):return ForecastHistory(dict(role_id=0,hero_id=166,slot_id='clash'))

    def test_independent_histories_use_current_query_without_future_labels(self):
        h=self.history();other=self.history()
        for i in range(18):
            f=sample_frame(100+i*132);key=identity(f['entities'][1]);f['entities'][1]['position_raw'][0]+=i*100
            h.observe(f,'match-a',dict(status='identified_proxy',actor_identity=list(key)))
        windows=queries(list(h.rows),h.frame,{(0,key[2])})
        self.assertEqual(len(windows),1);query=windows[0][-1]
        self.assertIsNone(query['direction_proxy']);self.assertEqual(query['from_tick_ms'],h.tick);self.assertEqual(query['to_tick_ms'],h.tick+132)
        self.assertEqual(len(other.rows),0)
        rows,ix=prepare_forecast_rows(windows,list(h.events));self.assertEqual(len(ix),1)
        self.assertFalse(rows[-1]['effect_history_uses_future_observations'])

    def test_scope_rollback_pause_and_long_gap_reset_context(self):
        for change in ('scope','rollback','pause','gap'):
            h=self.history()
            for i in range(18):h.observe(sample_frame(100+i*132),'match-a',{})
            before=h.tick;f=sample_frame(before+132)
            if change=='scope':f['session_id']+=1
            if change=='rollback':f['match_clock']['logic_tick_ms']=100
            if change=='pause':f['match_clock']['paused']=True
            if change=='gap':f['match_clock']['logic_tick_ms']=before+1600
            h.observe(f,'match-a',{});self.assertEqual(len(h.rows),0,change)

    def test_unknown_or_friendly_role_hint_does_not_become_opponent_specialization(self):
        h=self.history();f=sample_frame(100);key=identity(f['entities'][1])
        h.observe(f,'a',dict(status='unknown_record_only',actor_identity=list(key)));h.observe(sample_frame(232),'a',{})
        row=next(r for r in h.rows if tuple(r['actor_identity'])==key);self.assertEqual(row['role_id'],5)

if __name__=='__main__':unittest.main()

from copy import deepcopy
import unittest

from hok_ai.game_stream import attach_core_buff_timers


class CoreBuffTimerJoinTests(unittest.TestCase):
    def setUp(self):
        self.entity=dict(game_object_id=8,managed_core_sequence=25,camp=1,presentation_config_id=193,
            client_buffs=[dict(config_id=902130,instance_id=17,remaining_ms=None,
                              duration_growth=True,delay_raw=2000)])
        self.effect=dict(config_id=902130,instance_id=17,source_list='holder_list_48',
            remaining_ms=63000,actual_action_duration_ms=75000,
            start_tick_ms=100000,timer_read_tick_ms=112000,observed_guest_ns=123456,
            action_sequence=61,timer_source='BuffSkill_GetRemainingDuration')
        self.native=dict(game_object_id=8,core_sequence=25,camp=1,config_id=193,effects=[self.effect])

    def test_actual_core_timer_can_cover_ui_growth_and_delay(self):
        attach_core_buff_timers(self.entity,self.native)
        buff=self.entity['client_buffs'][0]
        self.assertEqual(buff['remaining_ms'],63000)
        self.assertIsNone(buff['client_config_remaining_ms'])
        self.assertEqual(buff['remaining_time_scope'],'native_Core_active_instance_countdown')
        self.assertEqual(buff['core_timer_observation']['timer_read_tick_ms'],112000)
        self.assertFalse(buff['timer_observation_atomic'])

    def test_recycled_actor_or_buff_instance_does_not_inherit_timer(self):
        for key in ('game_object_id','core_sequence','camp','config_id'):
            native=deepcopy(self.native);native[key]+=1
            attach_core_buff_timers(self.entity,native)
            self.assertIsNone(self.entity['client_buffs'][0]['core_remaining_ms'])
        native=deepcopy(self.native);native['effects'][0]['instance_id']+=1
        attach_core_buff_timers(self.entity,native)
        self.assertEqual(self.entity['client_buffs'][0]['core_timer_status'],'active_instance_missing')

    def test_pending_removed_or_duplicate_records_do_not_replace_active_timer(self):
        for source in ('holder_list_68','holder_list_a0','holder_list_c0'):
            native=deepcopy(self.native);native['effects'][0]['source_list']=source
            attach_core_buff_timers(self.entity,native)
            self.assertIsNone(self.entity['client_buffs'][0]['remaining_ms'])
        native=deepcopy(self.native);native['effects'].append(deepcopy(self.effect))
        attach_core_buff_timers(self.entity,native)
        self.assertEqual(self.entity['client_buffs'][0]['core_timer_status'],'ambiguous_active_instance')

    def test_missing_native_timer_preserves_ui_estimate_and_does_not_invent_zero(self):
        buff=self.entity['client_buffs'][0];buff.update(remaining_ms=8000,remaining_time_basis='client_clock')
        self.effect['remaining_ms']=None
        attach_core_buff_timers(self.entity,self.native)
        self.assertEqual(buff['remaining_ms'],8000)
        self.assertEqual(buff['remaining_time_basis'],'client_clock')
        self.assertEqual(buff['core_timer_status'],'timer_unavailable')

    def test_reapplying_after_identity_change_clears_old_core_result(self):
        self.entity['client_buffs'][0].update(remaining_time_scope='client_config_countdown',remaining_ms=8000)
        attach_core_buff_timers(self.entity,self.native)
        self.assertEqual(self.entity['client_buffs'][0]['remaining_time_scope'],'native_Core_active_instance_countdown')
        self.native['core_sequence']+=1
        attach_core_buff_timers(self.entity,self.native)
        self.assertEqual(self.entity['client_buffs'][0]['remaining_ms'],8000)
        self.assertIsNone(self.entity['client_buffs'][0]['core_timer_observation'])
        self.assertEqual(self.entity['client_buffs'][0]['remaining_time_scope'],'client_config_countdown')

    def test_unknown_identity_fields_are_not_a_valid_match(self):
        entity=dict(client_buffs=deepcopy(self.entity['client_buffs']))
        attach_core_buff_timers(entity,dict(effects=[self.effect]))
        self.assertEqual(entity['client_buffs'][0]['core_timer_status'],'identity_unmatched')

    def test_native_long_sentinel_is_preserved_without_a_fabricated_finite_countdown(self):
        self.effect.update(actual_action_duration_ms=0x3fffffff,remaining_ms=0x3fffffff-12000)
        attach_core_buff_timers(self.entity,self.native)
        buff=self.entity['client_buffs'][0]
        self.assertEqual(buff['core_remaining_ms'],0x3fffffff-12000)
        self.assertEqual(buff['core_countdown_kind'],'sentinel_or_long_duration')
        self.assertIsNone(buff['remaining_ms'])
        self.assertIsNone(buff['core_countdown_ms'])


if __name__=='__main__':unittest.main()

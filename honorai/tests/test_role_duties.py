from copy import deepcopy
import json,time,unittest
from hok_ai.bot_team import TeamCoordinator
from hok_ai.role_duties import RoleDutyPlanner,lane_of
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_tower_guard import TowerGuard
from hok_ai.bot_observation import identity
from hok_ai.bot_match import ROOT,validate_config
from test_bot_match import frame,entity

ROSTER=[dict(role_id=i,hero_id=hero) for i,hero in enumerate((166,107,106,133,175))]
SETTINGS=dict(enabled=True,apply_rule_intents=True,role_duties=dict(enabled=True,farm_side_hint=1,map_key='fixture-map',orientation_evidence='synthetic_test_only'))

def population(tick=100):
    value=frame(tick);value['entities']=[]
    for row in ROSTER:
        a=entity(row['role_id']+1,1,-40000,-40000,row['hero_id']);a['relation_to_self']='ally';a['client_values']={'level':1};value['entities'].append(a)
    value['entities'][0]['relation_to_self']='self';return value

def unit(ident,camp,x,z):
    a=entity(ident,camp,x,z,900+ident);a.update(kind='minions',actor_type_raw=1);return a

def plan(value,settings=None):
    guard=TowerGuard();guard.observe(value,value['entities'][0]);return TeamCoordinator(ROSTER,settings or SETTINGS).plan(value,guard)

class RoleDutyTests(unittest.TestCase):
    def test_native_red_lane_stays_mirrored_when_anchor_is_on_blue_side(self):
        f = population()
        f['self_camp'] = 2
        for a in f['entities']:
            a['camp'] = 2
            a['position_raw'][0] *= -1
            a['position_raw'][2] *= -1
        anchor = unit(50,0,48000,-49000)
        anchor.update(config_id=164101,presentation_config_id=164101)
        f['entities'] += [anchor,unit(51,1,-45000,15000),unit(52,1,15000,-45000)]
        guard = TowerGuard()
        guard.observe(f,f['entities'][0])
        planner = RoleDutyPlanner(dict(farm_side_hint=-1,map_key='fixture',orientation_evidence='fixture',fixed_mirrored_lane=True))
        result = planner.plan(f,guard,dict(enumerate(f['entities'][:5])))
        self.assertEqual(result[3]['target_identity'][0],51)
        self.assertEqual(result[0]['target_identity'][0],52)
        self.assertEqual(result[3]['lane_orientation_basis'],'native_camp_mirror')

    def test_three_lanes_choose_distinct_waves_not_nearest_other_lane(self):
        f=population();f['entities'] += [unit(21,2,-45000,15000),unit(22,2,-16000,-16000),unit(23,2,15000,-45000)]
        duties=plan(f)
        self.assertEqual([duties[r]['target_identity'][0] for r in (0,2,3)],[21,22,23])
        self.assertTrue(all(duties[r]['task']=='clear_assigned_lane' for r in (0,2,3)))
    def test_no_wave_no_role_evidence_never_assigns_unrelated_neutral(self):
        f=population();f['entities'].append(unit(90,0,-40000,-38000));f['entities'][-1]['kind']='resources'
        duties=plan(f)
        for role in (0,2,3):self.assertIsNone(duties[role]['target_identity']);self.assertTrue(duties[role]['bypass_generic_fallback'])
        self.assertEqual(duties[4]['target_identity'][0],4)
    def test_mid_wave_remains_mid_while_crossing_center(self):
        f=population();f['entities'].append(unit(50,2,1000,1000))
        self.assertEqual(lane_of(f['entities'][-1],1),'mid');self.assertEqual(plan(f)[2]['target_identity'][0],50)
    def test_opening_wave_is_role_waypoint_and_cannot_be_attacked(self):
        f=population();f['entities']+=[unit(21,1,-47900,-33400),unit(22,1,-30000,-30000),unit(23,1,-33400,-47900)]
        duties=plan(f)
        self.assertEqual(lane_of(f['entities'][-1],1),'farm')
        self.assertTrue(all(duties[r]['task']=='follow_assigned_wave' for r in (0,2,3)))
        self.assertTrue(all(duties[r]['target_identity'] is None for r in (0,2,3)))
        self.assertEqual(duties[0]['waypoint'],[-47900,0,-33400])
    def test_friendly_wave_and_frontier_stay_in_match_and_age_out(self):
        coordinator=TeamCoordinator(ROSTER,SETTINGS);f=population();f['entities'].append(unit(21,1,20000,-46000));guard=TowerGuard();guard.observe(f,f['entities'][0])
        coordinator.plan(f,guard);empty=population(600);self.assertEqual(coordinator.plan(empty,guard)[3]['task'],'hold_lane_frontier')
        self.assertEqual(coordinator.plan(population(16000),guard)[3]['task'],'wait_assigned_lane_evidence')
        empty=population(100);empty['session_id']=2;self.assertIsNone(coordinator.plan(empty,guard)[3]['waypoint'])
    def test_anchor_updates_persists_and_conflicts_disable_outer_lane_guess(self):
        coordinator=TeamCoordinator(ROSTER,SETTINGS);f=population();anchor=unit(50,0,48000,-49000);anchor.update(config_id=164101,presentation_config_id=164101);f['entities'].append(anchor)
        guard=TowerGuard();guard.observe(f,f['entities'][0]);self.assertEqual(coordinator.plan(f,guard)[3]['lane_orientation_basis'],'current_observed_lane_anchor')
        self.assertEqual(coordinator.plan(population(600),guard)[3]['lane_orientation'],1)
        conflicting=deepcopy(anchor);conflicting['game_object_id']=51;conflicting['position_raw']=[-48000,0,49000];f['entities'].append(conflicting)
        self.assertIsNone(coordinator.plan(f,guard)[3]['lane_orientation'])
    def test_support_escorts_fixed_carry_and_never_richest_jungler(self):
        f=population();f['entities'][1]['client_values']['incoming_gold']=99999;f['entities'][4]['position_raw']=[-39000,0,-40000]
        self.assertEqual(plan(f)[4]['target_identity'][0],4)
        f['entities']=[a for a in f['entities'] if a['presentation_config_id']!=133]
        self.assertEqual(plan(f)[4]['task'],'wait_carry_identity')
    def test_carry_does_not_leave_wave_for_distant_grouped_enemy(self):
        f=population();f['entities'][3]['position_raw']=[20000,0,-46000];f['entities'][2]['position_raw']=[10000,0,-46000]
        enemy=entity(22,2,11000,-46000,166);f['entities'].append(enemy)
        wave=unit(40,2,24000,-46000);f['entities'].append(wave)
        self.assertEqual(plan(f)[3]['target_identity'][0],40)
    def test_mid_clear_has_priority_over_nearby_support(self):
        f=population();f['entities'][2]['position_raw']=[-16000,0,-16000];f['entities'][0]['position_raw']=[-8000,0,-16000]
        f['entities'] += [unit(40,2,-12000,-12000),entity(50,2,-8000,-16000)]
        self.assertEqual(plan(f)[2]['task'],'clear_assigned_lane')
        f['entities']=[a for a in f['entities'] if a['game_object_id']!=40]
        self.assertEqual(plan(f)[2]['task'],'bounded_support_after_clear')
    def test_low_health_uses_allied_structure_without_chasing_enemy(self):
        f=population();f['entities'][3]['hp']=100;home=entity(40,1,-45000,-45000);home.update(kind='resources',actor_type_raw=2);f['entities'].append(home)
        duty=plan(f)[3];self.assertEqual(duty['task'],'disengage');self.assertIsNone(duty['target_identity']);self.assertEqual(duty['waypoint'],home['position_raw'])
    def test_jungle_only_own_half_neutrals_and_never_enemy_lane_units(self):
        f=population();own=unit(30,0,-15000,-10000);own['kind']='resources';enemy=unit(31,0,1000,1000);enemy['kind']='resources';f['entities'] += [own,enemy,unit(40,2,-40000,-39000)]
        self.assertEqual(plan(f)[1]['target_identity'][0],30)
        f['entities']=[a for a in f['entities'] if a['game_object_id']!=30]
        self.assertEqual(plan(f)[1]['task'],'wait_jungle_spawn')
    def test_jungle_does_not_treat_lane_anchor_or_river_resource_as_own_camp(self):
        f=population();anchor=unit(30,0,40000,-49000);anchor.update(kind='resources',config_id=164101,presentation_config_id=164101)
        river=unit(31,0,-1000,-1000);river['kind']='resources';f['entities'] += [anchor,river]
        self.assertEqual(plan(f)[1]['task'],'wait_jungle_spawn')
    def test_tower_zone_not_assigned_for_lane_clear_or_escort(self):
        f=population();wave=unit(40,2,15000,-46000);tower=entity(41,2,16000,-46000);tower.update(kind='resources',actor_type_raw=2);f['entities'] += [wave,tower]
        self.assertIsNone(plan(f)[3]['target_identity'])
        f['entities'][3]['position_raw']=wave['position_raw'];self.assertEqual(plan(f)[4]['task'],'hold_carry_tower_boundary')

class RolePolicyIntegrationTests(unittest.TestCase):
    def setup_policy(self,role):
        cfg=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text(encoding='utf-8'))
        binding=next(a for a in cfg['agents'] if a['role_id']==role);binding=deepcopy(binding);binding['exploratory_skill_attempts']=False
        profile=deepcopy(cfg['touch_profiles'][binding['touch_profile']]);profile['utilities']={'enabled':False}
        return BotPolicy(binding,profile,OpponentLearner(),team_coordinator=TeamCoordinator(ROSTER,SETTINGS))
    def own_frame(self,role,tick):
        f=population(tick)
        for i,a in enumerate(f['entities']):a['relation_to_self']='self' if i==role else 'ally'
        return f
    def test_duty_target_switches_despite_previous_eight_second_lock(self):
        policy=self.setup_policy(3);f=self.own_frame(3,100);f['entities']+=[unit(40,2,20000,-46000)];policy.decide(f)
        f=self.own_frame(3,600);f['entities']+=[unit(40,2,20000,-46000)];first=policy.decide(f);self.assertEqual(first['target_identity'][0],40)
        f=self.own_frame(3,1100);f['entities']+=[unit(40,2,20000,-46000),unit(41,2,-15000,-46000)]
        second=policy.decide(f);self.assertEqual(second['target_identity'][0],41);self.assertEqual(second['decision_source'],'rule_role_duty')
    def test_no_generic_fallback_when_lane_missing_and_no_enemy_needed_for_waypoint(self):
        policy=self.setup_policy(0);policy.decide(self.own_frame(0,100));f=self.own_frame(0,600)
        f['entities'].append(unit(40,0,-39000,-40000));label=policy.decide(f)
        self.assertEqual(label['operation'],'NOOP');self.assertNotIn('target_identity',label)
        f=self.own_frame(0,1100);f['entities'].append(unit(41,1,-45000,-33000));label=policy.decide(f)
        self.assertEqual(label['operation'],'JOYSTICK');self.assertEqual(label['target_kind'],'role_waypoint');self.assertTrue(label['continuous_hold'])
    def test_configured_role_duties_require_matching_map_and_evidence(self):
        cfg=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text(encoding='utf-8'));self.assertEqual(len(validate_config(cfg)),5)
        cfg['team_coordination']['role_duties']['map_key']='wrong'
        with self.assertRaisesRegex(ValueError,'map'):validate_config(cfg)
    def test_duplicate_owned_role_cannot_drop_back_to_generic_targeting(self):
        policy=self.setup_policy(3);f=self.own_frame(3,100);duplicate=deepcopy(f['entities'][3]);duplicate.update(game_object_id=90,id=90,relation_to_self='ally');f['entities'].append(duplicate)
        label=policy.decide(f);self.assertEqual(label['operation'],'NOOP');self.assertEqual(label['reason'],'role_duty_own_role_identity_missing_or_ambiguous')

if __name__=='__main__':unittest.main()

import copy
import unittest
from hok_ai.screen_state_reference import ScreenStateReference
from test_hero_position_evidence import frames
from hok_ai.paired_state_index import project_alignment_frame

MS=1000000


def fixture():
    recorded=frames((10,11,12,13))
    for i,state in enumerate(recorded):
        state.update(host_start_ns=(10+i*20)*MS,host_end_ns=(20+i*20)*MS)
        state['frame']['camera_matrix_raw']=[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.]
        state['frame']['entities'][0]['position_raw']=[i*100,0,20]
    route={'logical_display':2,'physical_display':'123','resolution':[1600,900]}
    shot={'path':'image.png','host_start_perf_ns':25*MS,'host_end_perf_ns':65*MS,
          'route':route,'route_after':copy.deepcopy(route),'display_identity_verified':True,'route_endpoints_equal':True}
    return recorded,shot


class ScreenReferenceTests(unittest.TestCase):
    def test_whole_screenshot_interval_bracketed_without_interpolation_or_truth_claim(self):
        recorded,shot=fixture();out=ScreenStateReference(recorded).bracket(shot)
        self.assertEqual(out['status'],'sampled_state_projection_bracket_only')
        self.assertEqual(out['state_indices'],[0,1,2,3])
        self.assertTrue(out['logic_clock_advanced'])
        self.assertTrue(out['heroes'][0]['raw_position_changed'])
        self.assertEqual(out['heroes'][0]['sampled_projection_bounds_px'],[800.,450.,1040.,450.])
        for key in ('atomic_screen_state_verified','absolute_position_truth_verified','training_enabled','projection_bounds_cover_unsampled_motion'):
            self.assertFalse(out[key])

    def test_narrow_screencap_interval_excludes_route_query_but_keeps_original_total(self):
        recorded,shot=fixture();shot.update(host_start_perf_ns=1*MS,host_end_perf_ns=1500*MS,
            host_screencap_start_perf_ns=42*MS,host_screencap_end_perf_ns=48*MS)
        out=ScreenStateReference(recorded).bracket(shot)
        self.assertEqual(out['state_indices'],[1,2])
        self.assertEqual(out['screenshot_interval_basis'],'screencap_command')

    def test_missing_legacy_interval_stays_broad(self):
        recorded,shot=fixture();out=ScreenStateReference(recorded).bracket(shot)
        self.assertEqual(out['screenshot_interval_basis'],'whole_capture_including_route_and_png_checks')

    def test_partial_screencap_interval_not_mixed_with_legacy_bounds(self):
        recorded,shot=fixture();shot['host_screencap_start_perf_ns']=30*MS
        self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'screenshot_host_interval_unavailable')

    def test_forged_or_reordered_capture_bounds_reject(self):
        for start,end in [(10,30),(30,100),(50,40)]:
            recorded,shot=fixture();shot.update(host_screencap_start_perf_ns=start*MS,host_screencap_end_perf_ns=end*MS)
            self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'screenshot_host_interval_unavailable')

    def test_wrong_display_route_and_resolution_reject(self):
        for field,value in [('route_endpoints_equal',False),('display_identity_verified',False),('route_after',{})]:
            recorded,shot=fixture();shot[field]=value
            self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'game_display_route_unverified_or_changed')

    def test_state_gap_or_changed_process_or_match_does_not_nearest_join(self):
        for field in ('state_available','context','match_id'):
            recorded,shot=fixture()
            if field=='state_available':recorded[1][field]=False
            elif field=='context':recorded[1]['context']['start_stat']='other'
            else:recorded[1][field]='other'
            self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'state_scope_changed_or_read_gap')

    def test_rewind_and_unavailable_camera_reject(self):
        recorded,shot=fixture();recorded[2]['frame']['match_clock']['logic_tick_ms']=1
        self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'clock_rewind_or_unavailable')
        recorded,shot=fixture();recorded[2]['frame']['camera_matrix_raw']=None
        self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'camera_matrix_unavailable_or_invalid')

    def test_missing_bracket_not_filled_from_closest_frame(self):
        recorded,shot=fixture();shot['host_start_perf_ns']=1
        self.assertEqual(ScreenStateReference(recorded).bracket(shot)['reason'],'preceding_or_following_state_missing')

    def test_actor_generation_missing_position_or_identity_becomes_unknown(self):
        for field,value in [('local_slot_generation',2),('position_raw',None),('managed_core_sequence',999)]:
            recorded,shot=fixture();recorded[2]['frame']['entities'][0][field]=value
            self.assertEqual(ScreenStateReference(recorded).bracket(shot)['heroes'][0]['status'],'unknown')

    def test_static_clock_is_observed_not_declared_capture_failure(self):
        recorded,shot=fixture()
        for state in recorded:state['frame']['match_clock'].update(frame_number=10,logic_tick_ms=660)
        out=ScreenStateReference(recorded).bracket(shot)
        self.assertFalse(out['logic_clock_advanced'])
        self.assertEqual(out['status'],'sampled_state_projection_bracket_only')
        self.assertFalse(out['heroes'][0]['fixed_position_per_logic_frame_assumption_eligible'])
        self.assertFalse(out['heroes'][0]['temporal_input_labels_allowed'])

    def test_same_frame_coordinate_changes_are_retained_and_not_input_labels(self):
        recorded,shot=fixture()
        for index in (1,2):recorded[index]['frame']['match_clock'].update(frame_number=11,logic_tick_ms=726)
        out=ScreenStateReference(recorded).bracket(shot);hero=out['heroes'][0]
        self.assertEqual(len(hero['same_frame_position_differences']),1)
        self.assertEqual(hero['same_frame_position_differences'][0]['first_state_index'],1)
        self.assertEqual(hero['same_frame_position_differences'][0]['current_state_index'],2)
        self.assertFalse(hero['fixed_position_per_logic_frame_assumption_eligible'])
        self.assertFalse(hero['temporal_input_labels_allowed'])

    def test_duplicate_actor_id_is_unknown(self):
        recorded,shot=fixture();recorded[2]['frame']['entities'].append(copy.deepcopy(recorded[2]['frame']['entities'][0]))
        self.assertEqual(ScreenStateReference(recorded).bracket(shot)['heroes'][0]['reason'],'actor_identity_changed_or_ambiguous')

    def test_diagnostic_bounds_enforced(self):
        recorded,shot=fixture()
        self.assertEqual(ScreenStateReference(recorded,maximum_game_gap_ms=100).bracket(shot)['reason'],'screenshot_or_state_gap_exceeds_diagnostic_bound')

    def test_compact_index_retains_camera_and_identical_projection_brackets(self):
        recorded,shot=fixture()
        compact=[dict(s,frame=project_alignment_frame(s['frame'])) for s in recorded]
        self.assertEqual(ScreenStateReference(recorded).bracket(shot),ScreenStateReference(compact).bracket(shot))
        compact[0]['frame']['camera_matrix_raw'][0]=999
        self.assertEqual(recorded[0]['frame']['camera_matrix_raw'][0],1.)


if __name__=='__main__':unittest.main()

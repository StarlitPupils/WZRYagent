"""Host-time brackets for diagnostic screen projections, never visual truth.

No time interpolation, camera fitting or image-content inference is performed.
The projection bounds cover sampled states only, not every point of a path.
"""
from bisect import bisect_left, bisect_right
import math

from .game_stream import project_position
from .operation_alignment import actor_key, integer, process_key


class ScreenStateReference:
    def __init__(self, states, *, maximum_host_gap_ms=500, maximum_game_gap_ms=1000):
        if not 0 < maximum_host_gap_ms <= 2000 or not 0 < maximum_game_gap_ms <= 8000:
            raise ValueError('Bounded screen bracket gaps required')
        self.states = list(states)
        self.starts, self.ends = [], []
        previous = -1
        for state in self.states:
            start, end = state.get('host_start_ns'), state.get('host_end_ns')
            if not integer(start) or not integer(end) or not previous <= start <= end:
                raise ValueError('Ordered nonoverlapping state intervals required')
            self.starts.append(start);self.ends.append(end);previous=end
        self.host_gap_ns = maximum_host_gap_ms * 1e6
        self.game_gap_ms = maximum_game_gap_ms

    def bracket(self, screenshot, resolution=(1600, 900)):
        out = {'schema': 'screen-state-reference-v1', 'screenshot_path': screenshot.get('path'),
               'status': 'unknown', 'reason': None, 'heroes': [],
               'atomic_screen_state_verified': False, 'absolute_position_truth_verified': False,
               'training_enabled': False, 'projection_bounds_cover_unsampled_motion': False}

        def reject(reason):
            out['reason'] = reason
            return out

        total_start, total_end = screenshot.get('host_start_perf_ns'), screenshot.get('host_end_perf_ns')
        if ('host_screencap_start_perf_ns' in screenshot) != ('host_screencap_end_perf_ns' in screenshot):
            return reject('screenshot_host_interval_unavailable')
        start = screenshot.get('host_screencap_start_perf_ns', total_start)
        end = screenshot.get('host_screencap_end_perf_ns', total_end)
        if any(not integer(v) for v in (total_start, start, end, total_end)) or not 0 < total_start <= start <= end <= total_end:
            return reject('screenshot_host_interval_unavailable')
        out['screenshot_interval_basis'] = 'screencap_command' if 'host_screencap_start_perf_ns' in screenshot and 'host_screencap_end_perf_ns' in screenshot else 'whole_capture_including_route_and_png_checks'
        route = screenshot.get('route') or {}
        if (screenshot.get('display_identity_verified') is not True or screenshot.get('route_endpoints_equal') is not True or
                route != screenshot.get('route_after') or route.get('resolution') != list(resolution)):
            return reject('game_display_route_unverified_or_changed')
        left = bisect_right(self.ends, start) - 1
        right = bisect_left(self.starts, end)
        if left < 0 or right >= len(self.states):
            return reject('preceding_or_following_state_missing')
        indices = list(range(left, right + 1));selected=[self.states[i] for i in indices]
        contexts = [process_key(s.get('context')) for s in selected]
        keys = [(s.get('match_id'), (s.get('frame') or {}).get('session_id'),
                 ((s.get('frame') or {}).get('match_clock') or {}).get('source_identity')) for s in selected]
        if (any(s.get('state_available') is not True for s in selected) or
                any(c is None or c != contexts[0] for c in contexts) or
                any(not k[0] or k != keys[0] for k in keys)):
            return reject('state_scope_changed_or_read_gap')
        clocks = [s['frame'].get('match_clock') or {} for s in selected]
        ticks = [c.get('logic_tick_ms') for c in clocks];numbers=[c.get('frame_number') for c in clocks]
        if (any(not integer(v) or v < 0 for v in ticks + numbers) or
                ticks != sorted(ticks) or numbers != sorted(numbers)):
            return reject('clock_rewind_or_unavailable')
        out['diagnostic_intervals']={'screencap_ms':(end-start)/1e6,
            'preceding_state_gap_ms':(start-self.ends[left])/1e6,
            'following_state_gap_ms':(self.starts[right]-end)/1e6,
            'maximum_between_state_gap_ms':max((self.starts[b]-self.ends[a])/1e6 for a,b in zip(indices,indices[1:])),
            'game_tick_span_ms':ticks[-1]-ticks[0]}
        if (end - start > self.host_gap_ns or start - self.ends[left] > self.host_gap_ns or
                self.starts[right] - end > self.host_gap_ns or
                any(self.starts[b] - self.ends[a] > self.host_gap_ns for a, b in zip(indices, indices[1:])) or
                ticks[-1] - ticks[0] > self.game_gap_ms):
            return reject('screenshot_or_state_gap_exceeds_diagnostic_bound')
        width, height = resolution
        matrices = [s['frame'].get('camera_matrix_raw') for s in selected]
        if any(not isinstance(m, list) or len(m) != 16 or
               any(type(v) not in (int, float) or not math.isfinite(v) for v in m) for m in matrices):
            return reject('camera_matrix_unavailable_or_invalid')
        out.update(status='sampled_state_projection_bracket_only',
            host_screenshot_interval_ns=[start,end], state_indices=indices,
            game_tick_interval_ms=[ticks[0],ticks[-1]], game_frame_interval=[numbers[0],numbers[-1]],
            logic_clock_advanced=ticks[-1]>ticks[0],
            camera_matrix_changed=any(m != matrices[0] for m in matrices[1:]),
            match_id=keys[0][0], guarded_snapshot_count=sum((s['frame'].get('snapshot_phase_observation') or {}).get('clock_bracket_eligible_for_position_pairing') is True for s in selected))
        first = [e for e in selected[0]['frame'].get('entities',[]) if e.get('kind')=='heroes']
        for entity in first:
            identity=actor_key(entity)
            if identity is None:continue
            row={'actor_identity':identity,'status':'unknown','reason':None,'sampled_projections':[]}
            out['heroes'].append(row);population=[]
            for state in selected:
                matches=[e for e in state['frame'].get('entities',[]) if e.get('game_object_id')==identity[0]]
                if len(matches)!=1 or actor_key(matches[0])!=identity:
                    row['reason']='actor_identity_changed_or_ambiguous';break
                population.append(matches[0])
            if row['reason']:continue
            generations=[e.get('local_slot_generation') for e in population]
            if any(not integer(g) or g<=0 or g!=generations[0] for g in generations):
                row['reason']='actor_local_generation_unavailable_or_changed';continue
            points=[]
            for index,state,e,matrix in zip(indices,selected,population,matrices):
                raw=e.get('position_raw')
                if not isinstance(raw,list) or len(raw)!=3 or any(not integer(v) or abs(v)>200000 for v in raw):
                    row['reason']='position_unavailable_or_off_map';break
                projection=project_position(raw,matrix,width,height)
                if projection is None:
                    row['reason']='projection_behind_camera_or_invalid';break
                points.append(raw)
                row['sampled_projections'].append({'state_index':index,'game_tick_ms':state['frame']['match_clock']['logic_tick_ms'],
                    'position_raw':raw,'projection_px':[projection['x'],projection['y']],
                    'inside_viewport':projection['inside_viewport']})
            if row['reason']:continue
            xy=[p['projection_px'] for p in row['sampled_projections']]
            by_frame={};conflicts=[]
            for state_index,state,raw in zip(indices,selected,points):
                clock=state['frame']['match_clock'];key=(clock['frame_number'],clock['logic_tick_ms'])
                previous=by_frame.get(key)
                if previous and previous['position_raw']!=raw:
                    conflicts.append({'game_frame':key[0],'game_tick_ms':key[1],
                        'first_state_index':previous['state_index'],'current_state_index':state_index,
                        'first_position_raw':previous['position_raw'],'current_position_raw':raw})
                else:by_frame.setdefault(key,{'state_index':state_index,'position_raw':raw})
            row.update(status='sampled_projection_only_visibility_unverified',
                sampled_projection_bounds_px=[min(p[0] for p in xy),min(p[1] for p in xy),max(p[0] for p in xy),max(p[1] for p in xy)],
                raw_position_changed=any(p!=points[0] for p in points[1:]),
                all_sampled_projections_inside_viewport=all(p['inside_viewport'] for p in row['sampled_projections']),
                same_frame_position_differences=conflicts,
                fixed_position_per_logic_frame_assumption_eligible=not conflicts,
                temporal_input_labels_allowed=False,
                physical_input_or_execution_verified=False)
        return out

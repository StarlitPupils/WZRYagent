"""Bounded trajectory diagnostics; confinement is not proof of a decoding fault."""
from collections import deque
import math
from .bot_observation import actors, active, identity


class PositionMotionAudit:
    def __init__(self, seconds=20., small_diameter_raw=1000., maximum_gap_s=3.):
        if seconds <= 0 or small_diameter_raw <= 0:
            raise ValueError('Positive duration and diagnostic diameter required')
        self.seconds=seconds;self.diameter=small_diameter_raw;self.maximum_gap=maximum_gap_s
        self.last=None;self.tracks={};self.players={};self.frames=0;self.skipped=0
        self.advancing_frames=0;self.alert_windows=0;self.maximum_confined_by_camp={1:0,2:0}

    def check(self, frame):
        self.frames+=1
        clock=frame.get('match_clock') or {};tick=clock.get('logic_tick_ms')
        ns=frame.get('host_receive_perf_ns');host=ns/1e9 if type(ns) is int else None
        if clock.get('paused'):
            self.tracks.clear();self.last=None;self.skipped+=1;return
        if tick is None or host is None:
            # A brief rejected identity sample must not reset a twenty-second
            # audit. Preserve only across the same bounded observation gap;
            # scope and clock continuity are checked on the next valid frame.
            if host is None or self.last is None or host-self.last[2]>self.maximum_gap:
                self.tracks.clear();self.last=None
            self.skipped+=1;return
        scope=(frame['session_id'],clock.get('source_identity'))
        previous=self.last;self.last=(scope,tick,host)
        if previous:
            if (scope!=previous[0] or tick<previous[1] or host<previous[2] or
                    host-previous[2]>self.maximum_gap or tick-previous[1]>self.maximum_gap*4000):
                self.tracks.clear()
            elif tick==previous[1]:
                # A stopped replay is not twenty seconds of stationary gameplay.
                if any(host-t['last_host']>self.maximum_gap for t in self.tracks.values()):self.tracks.clear()
                self.skipped+=1;return
        self.advancing_frames+=1;following={};confined={1:0,2:0}
        for actor in actors(frame):
            if actor['kind']!='heroes' or actor.get('camp') not in (1,2):continue
            key=identity(actor)
            stats=self.players.setdefault(key,{'identity':list(key),'name':actor.get('runtime_name'),
                'active_observations':0,'inactive_observations':0,'exact_still_max_game_s':0.,
                'exact_still_max_host_s':0.,'small_area_window_count':0,'small_area_example':None,
                'qualified_twenty_second_windows':0,
                'x_min':None,'x_max':None,'z_min':None,'z_max':None,'position_changes':0})
            if not active(actor):stats['inactive_observations']+=1;continue
            stats['active_observations']+=1
            x,_,z=actor['position_raw'];pos=(x,z)
            for axis,value in (('x',x),('z',z)):
                lo=axis+'_min';hi=axis+'_max'
                stats[lo]=value if stats[lo] is None else min(stats[lo],value)
                stats[hi]=value if stats[hi] is None else max(stats[hi],value)
            track=self.tracks.get(key)
            if track is None:
                track={'pos':pos,'since_tick':tick,'since_host':host,'window':deque(),'last_host':host}
            elif track['pos']!=pos:
                stats['position_changes']+=1
                track.update(pos=pos,since_tick=tick,since_host=host)
            game_age=(tick-track['since_tick'])/1000;host_age=host-track['since_host']
            stats['exact_still_max_game_s']=max(stats['exact_still_max_game_s'],game_age)
            stats['exact_still_max_host_s']=max(stats['exact_still_max_host_s'],host_age)
            native=((actor.get('native_mechanics') or {}).get('mechanics') or {}).get('native_skill_cooldowns') or {}
            cds=tuple((v.get('core_slot'),v.get('remaining_ms')) for v in native.get('slots',[]) if v.get('status')=='read')
            window=track['window'];window.append((host,tick,x,z,actor.get('hp'),cds))
            while len(window)>1 and window[1][0]<=host-self.seconds:window.popleft()
            # Hard cap protects malformed/high-frequency archives without inventing a valid interval.
            if len(window)>4096:window.clear();window.append((host,tick,x,z,actor.get('hp'),cds))
            if host-window[0][0]>=self.seconds and tick>window[0][1]:
                stats['qualified_twenty_second_windows']+=1
                span_x=max(p[2] for p in window)-min(p[2] for p in window)
                span_z=max(p[3] for p in window)-min(p[3] for p in window)
                diameter=math.hypot(span_x,span_z)
                if diameter<=self.diameter:
                    confined[actor['camp']]+=1;stats['small_area_window_count']+=1
                    if stats['small_area_example'] is None:
                        stats['small_area_example']={'from_tick_ms':window[0][1],'to_tick_ms':tick,
                            'host_seconds':host-window[0][0],'game_seconds':(tick-window[0][1])/1000,
                            'bounding_box_diagonal_raw':diameter,'hp_changed':any(p[4]!=window[0][4] for p in window),
                            'cooldowns_changed':any(p[5]!=window[0][5] for p in window)}
            track['last_host']=host;following[key]=track
        self.tracks=following
        for camp,count in confined.items():self.maximum_confined_by_camp[camp]=max(self.maximum_confined_by_camp[camp],count)
        if max(confined.values())>=3:self.alert_windows+=1

    def report(self):
        return {'schema':'position-motion-audit-v1','frames':self.frames,'advancing_frames':self.advancing_frames,
            'skipped_paused_or_repeated_or_unavailable_frames':self.skipped,'threshold_host_s':self.seconds,
            'diagnostic_box_diagonal_raw':self.diameter,'diagnostic_box_diagonal_game_units':self.diameter/1000,
            'three_same_camp_confined_windows':self.alert_windows,
            'maximum_simultaneously_confined_by_camp':self.maximum_confined_by_camp,
            'players':list(self.players.values()),'source_fault_verified':False,'screen_ground_truth_verified':False,
            'note':'Small area is a configurable diagnostic, not a cast range or proof of faulty coordinates. '
                   'Inactive/dead heroes are excluded; attached heroes retain their legitimate shared position. '
                   'Exact-still maxima can be short intervals; confinement requires 20 host seconds of advancing gameplay.'}

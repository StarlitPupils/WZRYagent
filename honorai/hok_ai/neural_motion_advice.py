"""Bounded enemy-motion advice; never predicts an untrained own hero or a cast."""
import json,math,time
from pathlib import Path
from .bot_observation import actors,identity,active


class EnemyMotionAdvice:
    def __init__(self,settings):
        self.settings=settings;self.source=settings['source'];self.scope=None;self.previous={};self.speeds={}
        self.data={};self.gate={};self.next_read=0.;self.last={'status':'not_evaluated','applied':False}

    def update(self,frame):
        clock=frame.get('match_clock') or {};tick=clock.get('logic_tick_ms');scope=(frame['session_id'],clock.get('source_identity'))
        if scope!=self.scope:self.previous.clear();self.scope=scope
        following={};self.speeds={}
        if type(tick) is not int or clock.get('paused'):return
        for actor in actors(frame):
            if actor['kind']!='heroes' or not active(actor):continue
            key=identity(actor);xyz=actor['position_raw'];old=self.previous.get(key)
            if old and 0<tick-old[0]<=500:
                speed=math.hypot(xyz[0]-old[1][0],xyz[2]-old[1][2])*1000/(tick-old[0])
                if math.isfinite(speed) and 0<speed<=25000:self.speeds[key]=speed
            following[key]=(tick,tuple(xyz))
        self.previous=following
        if time.monotonic()<self.next_read:return
        self.next_read=time.monotonic()+.1
        try:
            self.data=json.loads(Path(self.settings['shadow_status']).read_text(encoding='utf-8'))
            self.gate=json.loads(Path(self.settings['promotion_gates']).read_text(encoding='utf-8'))
        except (OSError,ValueError):self.data={};self.gate={}

    def adjust(self,frame,own,target,dx,dz,towers):
        def reject(reason):
            self.last={'status':reason,'applied':False};return dx,dz,self.last
        now=time.time();clock=frame.get('match_clock') or {};tick=clock.get('logic_tick_ms')
        if self.settings.get('enabled') is not True:return reject('disabled')
        if not self.gate.get('stage_readiness',{}).get('limited_enemy_motion_advice'):return reject('evaluation_gate_not_ready')
        if not self.gate.get('checkpoint_sha256') or self.gate['checkpoint_sha256']!=self.data.get('checkpoint_sha256'):return reject('unmatched_checkpoint')
        if not 0<=now-self.gate.get('checked_unix_s',0)<=120:return reject('gate_stale')
        if self.gate.get('source')!=self.source or self.data.get('source')!=self.source or self.data.get('status')!='forecast_only':return reject('source_or_forecast_unavailable')
        if not 0<=now-self.data.get('checked_unix_s',0)<=.25:return reject('forecast_publication_stale')
        if target.get('kind')!='heroes' or target.get('camp')!=3-own.get('camp',0):return reject('not_enemy_hero')
        if not active(target) or not 1500<=math.hypot(dx,dz)<=10000:return reject('target_not_in_limited_movement_band')
        matches=[f for f in self.data.get('forecasts',[]) if tuple(f.get('actor_identity',[]))==identity(target)]
        if len(matches)!=1:return reject('target_forecast_missing_or_ambiguous')
        forecast=matches[0];origin=forecast.get('from_tick_ms')
        if type(tick) is not int or type(origin) is not int or not 0<=tick-origin<=250:return reject('forecast_frame_stale_or_future')
        target_tick=forecast.get('target_tick_ms')
        if type(target_tick) is not int or target_tick!=origin+132 or target_tick<=tick:return reject('forecast_horizon_expired_or_unknown')
        if forecast.get('direction_confidence',0)<.8:return reject('confidence_below_0_80')
        direction=forecast.get('world_direction_xz');speed=self.speeds.get(identity(target))
        if not speed or not isinstance(direction,list) or len(direction)!=2 or not all(type(v) in (int,float) and math.isfinite(v) for v in direction):return reject('motion_unavailable')
        if abs(math.hypot(*direction)-1)>.01:return reject('not_a_moving_unit_direction')
        lead=min(600.,speed*(target_tick-tick)/1000);ax=dx+lead*direction[0];az=dz+lead*direction[1]
        cosine=(ax*dx+az*dz)/(math.hypot(ax,az)*math.hypot(dx,dz))
        if cosine<math.cos(math.radians(10)):return reject('correction_exceeds_10_degrees')
        position=target['position_raw'];predicted=[position[0]+lead*direction[0],position[1],position[2]+lead*direction[1]]
        if towers.contains(predicted) or not towers.segment_safe(own['position_raw'],predicted):return reject('tower_guard_rejected')
        self.last={'status':'bounded_enemy_motion_assist','applied':True,'checkpoint_sha256':self.data['checkpoint_sha256'],
            'target_identity':list(identity(target)),'confidence':forecast['direction_confidence'],
            'lead_raw':lead,'forecast_remaining_ms':target_tick-tick,'maximum_correction_degrees':10,'own_hero_network_inference_used':False,
            'skills_or_target_selection_changed':False,'controlled_outcome_verified':False}
        return ax,az,self.last

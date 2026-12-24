"""Continuous wall-time detection of suspiciously frozen enemy observations."""
import math
import time
from .bot_observation import actors, active as actor_active, identity

SCHEMA='native-enemy-stagnation-guard-v1'


def observation_time(frame):
    """Archived frames retain capture time; decoder wall time is not elapsed play."""
    source=frame.get('source_capture') or {}
    value=source.get('bundle_receive_perf_ns')
    if type(value) is int and value>0:
        return value/1e9,'source_bundle_receive_monotonic'
    return time.monotonic(),'analysis_monotonic'


def current_alert_notice(frame,*,active=True,maximum_age_s=5):
    """Historic faults remain recorded/quarantined, but never pop up as live faults."""
    if not active:return False
    source=frame.get('source_capture') or {}
    stamp=source.get('bundle_receive_perf_ns')
    if source:
        if type(stamp) is not int or stamp<=0:return False
        age=(time.monotonic_ns()-stamp)/1e9
        if not 0<=age<=maximum_age_s:return False
    lag=frame.get('analysis_queue_delay_ms')
    return lag is None or type(lag) in (int,float) and math.isfinite(lag) and 0<=lag<=maximum_age_s*1000


class EnemyStagnationGuard:
    def __init__(self,seconds=20,minimum_enemies=3,maximum_observation_gap_s=3):
        if seconds!=20 or minimum_enemies!=3:raise ValueError('User requires 20 seconds and at least three enemies')
        self.seconds=seconds;self.minimum=minimum_enemies;self.maximum_gap=maximum_observation_gap_s
        self.tracks={};self.scope=None;self.last_tick=None;self.last_host=None;self.alert_active=False

    def break_continuity(self):
        self.tracks.clear();self.scope=None;self.last_tick=None;self.last_host=None

    def check(self,frame,host_s=None,*,active=True):
        now,domain=observation_time(frame) if host_s is None else (host_s,'explicit_test_time')
        clock=frame.get('match_clock');previous_alert=self.alert_active
        unavailable=not active or not clock or clock.get('paused') or frame.get('self_camp') not in (1,2)
        tick=clock.get('logic_tick_ms') if clock else None
        scope=(frame['session_id'],clock['source_identity']) if clock else None
        if (unavailable or scope!=self.scope or self.last_tick is not None and tick is not None and tick<self.last_tick or
                self.last_host is not None and (now<self.last_host or now-self.last_host>self.maximum_gap)):
            self.break_continuity()
        self.scope=scope;self.last_tick=tick;self.last_host=now
        positions=[];cooldowns=[];following={}
        if not unavailable:
            for a in actors(frame):
                if a['kind']!='heroes' or a['camp']!=3-frame['self_camp'] or not actor_active(a):continue
                key=identity(a);before=self.tracks.get(key)
                pos=(a['position_raw'][0],a['position_raw'][2])
                if before is None:before={'position':pos,'position_since_host':now,'position_since_tick':tick,'skills':{}}
                if before['position']!=pos:
                    before.update(position=pos,position_since_host=now,position_since_tick=tick)
                unchanged=now-before['position_since_host']
                if unchanged>=self.seconds:
                    positions.append({'identity':list(key),'unchanged_seconds':unchanged,'position_raw_xz':list(pos),
                        'from_tick_ms':before['position_since_tick']})
                by_slot={}
                for skill in a.get('client_skills') or []:
                    if skill:by_slot.setdefault(skill.get('core_slot'),[]).append(skill)
                slots={};stale=[]
                for slot,values in by_slot.items():
                    if len(values)!=1:continue
                    s=values[0];cd=s.get('cooldown_ms');config=s.get('config_id')
                    native=((a.get('native_mechanics') or {}).get('mechanics') or {}).get('native_skill_cooldowns')
                    if native is not None:
                        rows=[r for r in native.get('slots',[]) if r.get('core_slot')==slot and r.get('status')=='read']
                        if native.get('status')!='read' or len(rows)!=1:continue
                        cd=rows[0].get('remaining_ms');config=rows[0].get('config_id')
                    # Ready/zero, invalid, absent and unknown timers are not frozen positive CDs.
                    if type(cd) not in (int,float) or not math.isfinite(cd) or cd<=0 or config is None:continue
                    old=before['skills'].get(slot)
                    if old is None or old['value']!=(config,cd):
                        old={'value':(config,cd),'since_host':now,'since_tick':tick}
                    slots[slot]=old
                    age=now-old['since_host']
                    if age>=self.seconds:
                        stale.append({'core_slot':slot,'config_id':config,'cooldown_ms':cd,
                            'unchanged_seconds':age,'from_tick_ms':old['since_tick']})
                before['skills']=slots;following[key]=before
                if stale:cooldowns.append({'identity':list(key),'slots':stale,
                    'from_tick_ms':min(s['from_tick_ms'] for s in stale)})
        self.tracks=following
        suspect={tuple(r['identity']) for r in positions+cooldowns}
        blocked=len(suspect)>=self.minimum;self.alert_active=blocked
        starts=[r['from_tick_ms'] for r in positions+cooldowns]
        return {'schema':SCHEMA,'status':'error' if blocked else 'unavailable' if unavailable else 'watching',
            'new_alert':blocked and not previous_alert,'alert_resolved':previous_alert and not blocked,
            'learning_blocked':blocked,'minimum_enemies':self.minimum,'threshold_seconds':self.seconds,
            'suspected_enemy_count':len(suspect),'eligible_enemy_count':len(following),
            'position_stagnation':positions,'positive_cooldown_stagnation':cooldowns,
            'from_tick_ms':min(starts) if blocked else None,'to_tick_ms':tick,
            'source_sequence':frame['sequence'],'scope':list(scope) if scope else None,
            'host_monotonic_s':now,'game_clock_paused':clock.get('paused') if clock else None,
            'timer_clock_domain':domain,'monitoring_active':not unavailable,
            'monitoring_suppressed_reason':'match_inactive' if not active else 'clock_or_camp_unavailable' if unavailable else None,
            'source_fault_verified':False,'automatic_restart_performed':False,
            'note':'Suspected capture staleness; position alone cannot prove whether players actually stopped.'}

"""Derive attributable skill-related Buff appearances from archived observations.

An appearance is not a button press, a hit, or an independently verified cast.
All temporal features use first-observed time, never backdated UI timestamps.
"""
from bisect import bisect_right,bisect_left
from collections import defaultdict
import hashlib
import json
import time
from pathlib import Path

from .atomic_json import save
from .bot_observation import actors,identity
from .bot_storage import open_binary

SCHEMA='native-observed-skill-effect-v1'


class SkillEffectTracker:
    def __init__(self,state=None):
        state=state or {};self.match=state.get('match');self.tick=state.get('tick')
        self.seen={tuple(k):v for k,v in state.get('seen',[])}
        self._next_expiry=-1 if self.seen else None;self._seen_deletions=0

    def _clear_seen(self):
        self.seen.clear();self._next_expiry=None;self._seen_deletions=0

    def _expire(self,tick):
        # No scan before any entry could expire. When due, collect only expired
        # keys rather than allocating a complete replacement dictionary each frame.
        if self._next_expiry is None or tick<=self._next_expiry:return
        expired=[key for key,last in self.seen.items() if not 0<=tick-last<=30000]
        for key in expired:del self.seen[key]
        self._seen_deletions+=len(expired)
        if self._seen_deletions>=max(128,len(self.seen)//8):
            self.seen=dict(self.seen);self._seen_deletions=0
        oldest=min(self.seen.values(),default=None)
        self._next_expiry=None if oldest is None else oldest+30000

    def state(self):return {'match':self.match,'tick':self.tick,'seen':[[list(k),v] for k,v in self.seen.items()]}

    def observe(self,frame,match_id):
        clock=frame.get('match_clock')
        if not clock or clock.get('paused'):self.match=None;self.tick=None;self._clear_seen();return []
        tick=clock['logic_tick_ms'];baseline=(self.match!=match_id or self.tick is None or not 0<=tick-self.tick<=1500)
        if baseline:self._clear_seen()
        self.match=match_id;previous_tick=self.tick;self.tick=tick
        self._expire(tick)
        population=actors(frame);sources={}
        for a in population:
            if a['kind']!='heroes' or a['camp'] not in (1,2):continue
            sources.setdefault(a['game_object_id'],[]).append(a)
        # Resolve each source's slots once per frame, retaining ambiguity.
        # Duplicate slots must not become a single apparently valid match.
        slots_by_source={}
        events={}
        for target in population:
            for b in target.get('client_buffs') or []:
                candidates=sources.get(b.get('originator_object_id'),[])
                if len(candidates)!=1:continue
                source=candidates[0]
                object_id=source['game_object_id']
                if object_id not in slots_by_source:
                    slots={}
                    for skill in source.get('client_skills') or []:
                        if not skill or skill.get('core_slot') not in (1,2,3):continue
                        skill_key=(skill.get('config_id'),skill['core_slot'])
                        slots[skill_key]=None if skill_key in slots else skill['core_slot']
                    slots_by_source[object_id]=slots
                skill_key=(b.get('source_skill_id'),b.get('skill_slot_raw'))
                slot=slots_by_source[object_id].get(skill_key)
                if slot is None or type(b.get('instance_id')) is not int:continue
                key=tuple(identity(target))+(b.get('instance_id'),b.get('config_id'),b['source_skill_id'],source['game_object_id'])
                new=key not in self.seen;self.seen[key]=tick
                if self._next_expiry is None:self._next_expiry=tick+30000
                if not new or baseline:continue
                # Deduplicate several target Buffs observed in the same interval.
                event_key=(tuple(identity(source)),slot,tick)
                if event_key not in events:
                    event_id=hashlib.sha256(json.dumps([match_id,frame['sequence'],event_key],separators=(',',':')).encode()).hexdigest()
                    events[event_key]={'schema':SCHEMA,'event_id':event_id,'match_id':match_id,
                        'source_sequence':frame['sequence'],'actor_identity':list(identity(source)),'camp':source['camp'],
                        'hero_id':source['presentation_config_id'],'core_slot':slot,'source_skill_id':b['source_skill_id'],
                        'from_tick_ms':previous_tick,'first_observed_tick_ms':tick,'targets':[],
                        'actual_input_observed':False,'cast_verified':False,'hit_verified':False,
                        'label_source':'new_client_buff_exact_originator_skill_and_slot_match'}
                events[event_key]['targets'].append({'identity':list(identity(target)),'buff_id':b.get('config_id'),
                    'instance_id':b['instance_id'],'native_start_time_raw':b.get('ui_start_time_raw')})
        return list(events.values())


def update_evidence(source,output):
    source=Path(source);output=Path(output);state_path=output/'skill-effect-state.json'
    state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'last_run_row':-1}
    state.setdefault('self_identities',{})
    tracker=SkillEffectTracker(state.get('tracker'));selected=[]
    began=time.perf_counter();last_progress=began
    for path in sorted((source/'observer/matches').glob('*/manifest.json')):
        m=json.loads(path.read_text(encoding='utf-8'));match=m.get('observer_match_id')
        if not match:continue
        lines=(path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:m['records']]
        for line in lines:
            row=json.loads(line)
            if row['run_row']>state['last_run_row']:selected.append((row,match))
    if selected:
        from .learning_metrics import decode_frame
        def progress(processed):
            save(output/'evidence-extraction-progress.json',{'schema':'native-skill-evidence-progress-v1',
                'status':'extracting' if processed<len(selected) else 'completed','source':str(source),
                'selected_committed_frames':len(selected),'processed_frames':processed,
                'last_run_row':state['last_run_row'],'elapsed_seconds':time.perf_counter()-began,
                'checked_unix_s':time.time(),'raw_archives_changed':False})
        progress(0)
        with open_binary(source/'observer/observations.jsonl.zst') as stream, (output/'observed-skill-effects.jsonl').open('a',encoding='utf-8') as journal:
            for processed,(row,match) in enumerate(selected,1):
                start,end=row['offsets']['observations'];stream.seek(start);raw=stream.read(end-start)
                if len(raw)!=end-start:raise ValueError('Incomplete committed observation for skill evidence')
                f=decode_frame(raw)
                if f['sequence']!=row['source_sequence']:raise ValueError('Skill evidence sequence mismatch')
                self_ids=[list(identity(a)) for a in actors(f) if a.get('relation_to_self')=='self']
                if self_ids:state['self_identities'][match]=self_ids
                for event in tracker.observe(f,match):journal.write(json.dumps(event,ensure_ascii=False,separators=(',',':'))+'\n')
                state['last_run_row']=row['run_row']
                if time.perf_counter()-last_progress>=2:
                    progress(processed);last_progress=time.perf_counter()
            journal.flush()
        state['tracker']=tracker.state();save(state_path,state)
        progress(len(selected))
        # This only accelerates a later exact-prefix extraction. It neither
        # changes the current event journal nor adds a training label.
        from .skill_evidence_cache import seal_evidence
        try:seal_evidence(source,output)
        except (OSError,ValueError) as exc:
            save(output/'skill-evidence-cache-status.json',{'reusable':False,'reason':str(exc)})
    path=output/'observed-skill-effects.jsonl';events={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            r=json.loads(line);events[r['event_id']]=r
    return sorted(events.values(),key=lambda e:(e['match_id'],e['first_observed_tick_ms'],e['event_id']))


def other_friendly_samples(source,output,max_rows=60000):
    from collections import deque
    from .bot_storage import open_text
    from .compact_samples import compact_row
    path=Path(source)/'observer/player-transitions.jsonl.zst';state_path=Path(output)/'skill-effect-state.json'
    if not path.exists() or not state_path.exists():return []
    self_ids=json.loads(state_path.read_text(encoding='utf-8')).get('self_identities',{})
    config_path=Path(source)/'config.json'
    spectator=config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')).get('observation_mode')=='spectator'
    result=deque(maxlen=max_rows)
    with open_text(path) as stream:
        for line in stream:
            r=json.loads(line);known_self=self_ids.get(r.get('match_id'))
            if spectator:
                if (r.get('observation_mode')!='spectator' or r.get('relation_to_observer')!='spectated' or
                        r.get('used_for_specialized_training') is not False or
                        not isinstance(r.get('training_split_group'),str) or not r['training_split_group']):continue
            elif (not known_self or r.get('relation_to_observer')!='friendly' or r.get('actor_identity') in known_self):continue
            if not 0<r.get('hero_id',0)<1024:continue
            result.append(compact_row({**r,'role_id':5,'generic_non_position_teacher':True,'macro_proxy':None,
                'schema':'native-observer-demonstration-v1','self_account_excluded':True,
                'observer_is_player':not spectator}))
    return list(result)


class SkillEffectIndex:
    """An immutable event-list snapshot shared by same-frame actor queries."""
    def __init__(self,events):
        self.by_actor=defaultdict(list);self.by_camp=defaultdict(list)
        for event in events:
            self.by_actor[(event['match_id'],tuple(event['actor_identity']))].append(event)
            self.by_camp[(event['match_id'],event['camp'])].append(event)
        for groups in (self.by_actor,self.by_camp):
            for value in groups.values():value.sort(key=lambda e:e['first_observed_tick_ms'])
        self.actor_ticks={k:[e['first_observed_tick_ms'] for e in v] for k,v in self.by_actor.items()}
        self.camp_ticks={k:[e['first_observed_tick_ms'] for e in v] for k,v in self.by_camp.items()}


def enrich_samples(rows,events,*,index=None):
    index=SkillEffectIndex(events) if index is None else index
    by_actor=index.by_actor;by_camp=index.by_camp;actor_ticks=index.actor_ticks;camp_ticks=index.camp_ticks
    result=[]
    for r in rows:
        key=(r['match_id'],tuple(r['actor_identity']));team=(r['match_id'],r['actor_identity'][3])
        own=by_actor.get(key,[]);allied=by_camp.get(team,[]);times=actor_ticks.get(key,[])
        start=bisect_right(times,r['from_tick_ms']);end=bisect_right(times,r['to_tick_ms'])
        counts=[0.,0.,0.]
        for e in own[start:end]:counts[e['core_slot']-1]+=1
        past_end=bisect_left(times,r['from_tick_ms'])
        prior=own[past_end-1] if past_end else None
        team_end=bisect_left(camp_ticks.get(team,[]),r['from_tick_ms'])
        peer=next((e for e in reversed(allied[max(0,team_end-30):team_end]) if tuple(e['actor_identity'])!=key[1]),None)
        history=[0.]*8
        for event,offset,age_at in ((prior,0,6),(peer,3,7)):
            if event:
                history[offset+event['core_slot']-1]=1.
                history[age_at]=min(1.,max(0.,(r['from_tick_ms']-event['first_observed_tick_ms'])/10000))
        result.append({**r,'effect_slot_counts':counts,'effect_history':history,
            'effect_history_uses_future_observations':False,'effect_label_is_cast_input':False})
    return result

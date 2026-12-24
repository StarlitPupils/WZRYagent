"""Evidence-scoped match metrics from committed archives, never a game connection."""
from collections import Counter,defaultdict,deque
from contextlib import nullcontext
import json,math,hashlib
from pathlib import Path
from .bot_observation import actors,identity,position,distance
from .bot_storage import open_binary
from .bot_tower_guard import TowerGuard
from .atomic_json import save
from .cooldown_quality import has_conflict
try:
    import orjson
    _decode_frame=orjson.loads
except ImportError:
    _decode_frame=json.loads

def decode_frame(raw):
    frame=_decode_frame(raw)
    if frame.get('spectator_observation'):
        from .spectator_observation import analysis_view
        return analysis_view(frame)
    return frame

SCHEMA='native-learning-multimetric-v1'


class MatchMetrics:
    def __init__(self):
        self.previous={};self.players={};self.frames=0;self.last_tick=None;self.observed_ms=0
        self.audit_conflict_frames=0;self.operations=Counter();self.dispatch_failures=0
        self.towers={1:TowerGuard(),2:TowerGuard()};self.scope=None;self.last_event=None

    def state(self):
        scalars={k:getattr(self,k) for k in ('frames','last_tick','observed_ms','audit_conflict_frames','dispatch_failures','scope')}
        return {**scalars,'previous':[[list(k),v] for k,v in self.previous.items()],
            'players':[[list(k),v] for k,v in self.players.items()],'operations':dict(self.operations),
            'towers':{str(c):{'scope':t.scope,'last_tick':t.last_tick,'structures':[[list(k),v] for k,v in t.structures.items()]} for c,t in self.towers.items()}}

    @classmethod
    def restore(cls,state):
        result=cls()
        for k in ('frames','last_tick','observed_ms','audit_conflict_frames','dispatch_failures'):setattr(result,k,state[k])
        result.scope=tuple(state['scope']) if state['scope'] else None
        result.previous={tuple(k):v for k,v in state['previous']};result.players={tuple(k):v for k,v in state['players']}
        result.operations=Counter(state['operations'])
        for camp,row in state['towers'].items():
            tower=result.towers[int(camp)];tower.scope=tuple(row['scope']) if row['scope'] else None
            tower.last_tick=row['last_tick'];tower.structures={tuple(k):v for k,v in row['structures']}
        return result

    def observe(self,frame,operation=None):
        clock=frame.get('match_clock');self.frames+=1
        if not clock or clock.get('paused'):
            self.previous.clear();self.last_tick=None;return
        tick=clock['logic_tick_ms'];scope=(frame['session_id'],clock['source_identity'])
        if scope!=self.scope or self.last_tick is not None and tick<self.last_tick:
            self.previous.clear();self.last_tick=None;self.towers={1:TowerGuard(),2:TowerGuard()}
        self.scope=scope
        dt=tick-self.last_tick if self.last_tick is not None else None;self.last_tick=tick
        if dt is not None and 0<dt<=1500:self.observed_ms+=dt
        group=[a for a in actors(frame) if a['kind']=='heroes' and a['camp'] in (1,2)]
        if any(has_conflict(a) for a in group):self.audit_conflict_frames+=1
        for camp in (1,2):
            own=next((a for a in group if a['camp']==camp),None)
            if own:self.towers[camp].observe(frame,own)
        following={}
        for a in group:
            key=identity(a);control=a.get('client_control') or {};values=a.get('client_values') or {}
            old=self.previous.get(key)
            row=self.players.setdefault(key,{'identity':list(key),'self':a.get('relation_to_self')=='self',
                'observations':0,'valid_transition_ms':0,'gold_observed_ms':0,'incoming_gold_delta':0.,
                'observed_deaths':0,'alive_observed_ms':0,'tower_exclusion_ms':0,'tower_geometry_observed_ms':0,
                'near_ally_ms':0,'ally_geometry_observed_ms':0,'travel_distance_raw':0.,'position_observed_ms':0,
                'hp_loss_fraction_observed':0.,'hp_observed_ms':0,'cooldown_conflict_observations':0})
            row['observations']+=1;row['cooldown_conflict_observations']+=has_conflict(a)
            state={'tick':tick,'position_raw':a['position_raw'],'hp':a.get('hp'),'max_hp':a.get('max_hp'),
                'gold':values.get('incoming_gold'),'dead':control.get('is_dead')}
            following[key]=state
            if old is None:continue
            interval=tick-old['tick']
            if interval==0:following[key]=old;continue
            if not 0<interval<=1500:continue
            row['valid_transition_ms']+=interval
            if old['dead'] is False and state['dead'] is True and a.get('hp')==0:row['observed_deaths']+=1
            ga,gb=old['gold'],state['gold']
            if all(type(v) in (int,float) and math.isfinite(v) for v in (ga,gb)) and 0<=gb-ga<=5000*interval/1000:
                row['gold_observed_ms']+=interval;row['incoming_gold_delta']+=gb-ga
            if old['dead'] is False and state['dead'] is False:
                row['alive_observed_ms']+=interval
                movement=distance(old,a)
                if movement<=12000:
                    row['travel_distance_raw']+=movement;row['position_observed_ms']+=interval
                tower=self.towers[a['camp']]
                if tower.structures:
                    row['tower_geometry_observed_ms']+=interval
                    if tower.contains(a['position_raw']):row['tower_exclusion_ms']+=interval
                allies=[x for x in group if x['camp']==a['camp'] and identity(x)!=key and (x.get('hp') or 0)>0]
                if allies:
                    row['ally_geometry_observed_ms']+=interval
                    if min(distance(a,x) for x in allies)<=8500:row['near_ally_ms']+=interval
                if all(type(x) in (int,float) and math.isfinite(x) for x in (old['hp'],a.get('hp'),a.get('max_hp'))) and old['max_hp']==a['max_hp'] and a['max_hp']>0:
                    row['hp_observed_ms']+=interval;row['hp_loss_fraction_observed']+=max(0,old['hp']-a['hp'])/a['max_hp']
        self.previous=following
        if operation and operation.get('label'):
            action=(operation.get('label') or {}).get('action','UNKNOWN');executed=operation.get('executed') is True
            self.operations['requested_'+action]+=1;self.operations['acknowledged_'+action]+=int(executed)
            if operation.get('status') in ('input_transport_failure','input_transport_error'):self.dispatch_failures+=1

    def report(self):
        rows=[]
        for value in self.players.values():
            row=dict(value)
            row['gold_per_observed_minute']=row['incoming_gold_delta']*60000/row['gold_observed_ms'] if row['gold_observed_ms'] else None
            row['tower_exclusion_fraction']=row['tower_exclusion_ms']/row['tower_geometry_observed_ms'] if row['tower_geometry_observed_ms'] else None
            row['near_ally_fraction']=row['near_ally_ms']/row['ally_geometry_observed_ms'] if row['ally_geometry_observed_ms'] else None
            row.update(kill_credit=None,assist_credit=None,skill_hit_rate=None,tower_aggro_known=False)
            rows.append(row)
        return {'schema':SCHEMA,'frames':self.frames,'observed_contiguous_game_ms':self.observed_ms,
            'players':rows,'operation_requests_and_acknowledgments':dict(self.operations),
            'input_transport_failures':self.dispatch_failures,'cooldown_conflict_frames':self.audit_conflict_frames,
            'actual_skill_success_verified':False,'tower_exclusion_radius_raw':12500,
            'near_ally_distance_raw':8500,'near_ally_is_verified_assist':False,'counterfactual_reward_evaluated':False,
            'gold_metric_semantics':'positive_incoming_gold_field_delta_per_observed_minute_not_verified_total_income',
            'population':'both_teams_observational_metrics_not_a_controlled_policy_comparison'}


def effect_coordination(events):
    recent=defaultdict(deque);pairs=Counter();actors_seen=Counter()
    for e in sorted(events,key=lambda v:(v['match_id'],v['first_observed_tick_ms'])):
        key=(e['match_id'],e['camp']);queue=recent[key];tick=e['first_observed_tick_ms']
        while queue and tick-queue[0]['first_observed_tick_ms']>2000:queue.popleft()
        target={tuple(t['identity']) for t in e['targets']}
        actors_seen[(e['hero_id'],e['core_slot'])]+=1
        for before in queue:
            if before['actor_identity']==e['actor_identity']:continue
            shared=target&{tuple(t['identity']) for t in before['targets']}
            if shared:
                pairs[f"{before['hero_id']}:{before['core_slot']}->{e['hero_id']}:{e['core_slot']}"]+=1
        queue.append(e)
    return {'same_target_effect_pairs_within_2s':dict(pairs),'effect_events_by_hero_and_slot':{f'{h}:{s}':n for (h,s),n in actors_seen.items()},
        'causal_coordination_verified':False,'cast_order_verified':False}


def scan_matches(source,cache=None,state_directory=None,slot='observer'):
    source=Path(source);reports=[];directory=source/slot
    for path in sorted((directory/'matches').glob('*/manifest.json')):
        manifest=json.loads(path.read_text(encoding='utf-8'));metric=MatchMetrics()
        fingerprint=json.dumps(manifest,sort_keys=True)
        cached=(cache or {}).get(str(path))
        if cached and cached.get('manifest_fingerprint')==fingerprint:
            reports.append(cached);continue
        rows=(path.parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:manifest['records']]
        state_path=None;skip=0
        if state_directory is not None:
            state_path=Path(state_directory)/(hashlib.sha256(str(path.resolve()).encode()).hexdigest()+'.json')
            state_path.parent.mkdir(parents=True,exist_ok=True)
            if state_path.exists():
                stored=json.loads(state_path.read_text(encoding='utf-8'));count=stored['records']
                if count<=len(rows) and stored['index_prefix_sha256']==hashlib.sha256('\n'.join(rows[:count]).encode()).hexdigest():
                    metric=MatchMetrics.restore(stored['metric']);skip=count
        op_path=directory/'operations.jsonl.zst'
        with open_binary(directory/'observations.jsonl.zst') as observations,(open_binary(op_path) if op_path.exists() else nullcontext(None)) as operations:
            for line in rows[skip:]:
                index=json.loads(line);start,end=index['offsets']['observations'];observations.seek(start)
                frame=decode_frame(observations.read(end-start))
                if frame['sequence']!=index['source_sequence']:raise ValueError('Metrics index/sequence mismatch')
                op=None
                if 'operations' in index['offsets']:
                    if operations is None:raise ValueError('Indexed operation journal is missing')
                    start,end=index['offsets']['operations'];operations.seek(start);raw=operations.read(end-start)
                    op=json.loads(raw) if raw else None
                    if op and op.get('source_sequence')!=frame['sequence']:raise ValueError('Metrics operation/observation mismatch')
                metric.observe(frame,op)
        if state_path is not None:
            save(state_path,{'records':len(rows),'index_prefix_sha256':hashlib.sha256('\n'.join(rows).encode()).hexdigest(),'metric':metric.state()})
        reports.append({'manifest':str(path),'match_id':manifest.get('observer_match_id') or str(source)+':'+slot+':'+str(manifest['match_index']),'source':str(source),
            'manifest_fingerprint':fingerprint,'capture_gaps':manifest.get('capture_gaps',[]),
            'coverage_complete':manifest.get('complete_start_to_end',False),'winner_verified':manifest.get('winner_verified',False),
            'outcome':manifest.get('outcome'),'status':manifest['status'],**metric.report()})
    return reports

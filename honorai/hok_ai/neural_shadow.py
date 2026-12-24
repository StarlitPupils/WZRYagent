"""Next-interval forecasts from committed archives, with no input transport."""
import argparse,hashlib,json,time,math
from collections import defaultdict,deque
from pathlib import Path
from .runtime_threads import configure_cpu_threads
configure_cpu_threads()
import torch
from .atomic_json import save
from .bot_observation import actors,identity,active
from .bot_observer import player_context
from .bot_rich_features import rich_features
from .bot_storage import open_binary
from .learning_metrics import decode_frame
from .bot_skill_effects import SkillEffectTracker,enrich_samples
from .effect_journal import read_effect_events,merge_effect_events
from .bot_observer_training import WINDOW,add_motion_history,tensor_batch,policy_from_checkpoint,checkpoint_digest


def world_direction(direction,camp):
    if direction==16:return [0.,0.]
    sign=1 if camp==1 else -1
    return [sign*math.cos(direction*math.tau/16),sign*math.sin(direction*math.tau/16)]


def prepare_forecast_rows(windows,effects):
    # Motion history resets per query window. Evidence indexing can be shared
    # across the batch without changing actor/camp/tick matching semantics.
    rows=[];indices=[]
    for window in windows:
        indices.append(list(range(len(rows),len(rows)+WINDOW)))
        rows.extend(add_motion_history(window))
    return enrich_samples(rows,effects),indices


def queries(rows,frame,trained_pairs):
    """The last input is current state; its future direction is always unknown."""
    tick=frame['match_clock']['logic_tick_ms'];tracks=defaultdict(list);population={identity(a):a for a in actors(frame)}
    for row in rows:tracks[(row['match_id'],tuple(row['actor_identity']),row['role_id'],row.get('history_segment'))].append(row)
    result=[]
    for group in tracks.values():
        group.sort(key=lambda r:r['from_tick_ms']);last=group[-1];key=tuple(last['actor_identity']);actor=population.get(key)
        if (not actor or not active(actor) or actor.get('relation_to_self')=='self' or
                (last['role_id'],last['hero_id']) not in trained_pairs or last['to_tick_ms']!=tick):continue
        group=group[-(WINDOW-1):]
        if len(group)!=WINDOW-1 or any(a['to_tick_ms']!=b['from_tick_ms'] for a,b in zip(group,group[1:])):continue
        players,mask=player_context(frame,actor)
        query={**last,'features':rich_features(frame,actor).tolist(),'players':players,'player_mask':mask,
            'from_tick_ms':tick,'to_tick_ms':tick+132,'direction_proxy':None,'macro_proxy':None,
            'skill_transition_labels':[0]*7,'skill_transition_known':[False]*7,'forecast_horizon_ms':132}
        result.append(group+[query])
    return result


def committed_tail(source,allow_closed=False,state=None):
    state={} if state is None else state
    manifests=sorted((source/'observer/matches').glob('*/manifest.json'))
    if not manifests:return None
    path=manifests[-1];manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest['status']!='open' and not allow_closed:return None
    if state.get('manifest')!=str(path):
        state.clear();state.update(manifest=str(path),last_row=-1,index_offset=0,index_records=0,
            rows=deque(maxlen=2400),effects=deque(maxlen=2048),tracker=SkillEffectTracker())
    # Read only newly committed index lines. A partial last line is retried from
    # its original offset. Warm starts retain only the most recent 96 records.
    indices=deque(maxlen=96) if state['last_row']==-1 else []
    next_offset=state.get('index_offset',0);next_records=state.get('index_records',0)
    with (path.parent/'index.jsonl').open('rb') as stream:
        stream.seek(state.get('index_offset',0))
        while manifest['status']=='open' or next_records<manifest['records']:
            offset=stream.tell();line=stream.readline()
            if not line or not line.endswith(b'\n'):break
            indices.append(json.loads(line));next_offset=stream.tell();next_records+=1
    indices=[r for r in indices if r['run_row']>state['last_row']]
    if not indices:
        if not state.get('frame'):return None
        return manifest,state['frame'],list(state['rows']),list(state['effects'])
    rows=state['rows'];effects=state['effects'];tracker=state['tracker'];directory=source/'observer'
    # Curated training journals concatenate selected sample ranges, while the
    # preserved match index still references original committed journal offsets.
    # Read those samples from the original authoritative archive, not a compacted
    # journal whose byte positions mean something different.
    sample_directory=directory
    config_path=source/'config.json'
    if config_path.exists():
        config=json.loads(config_path.read_text(encoding='utf-8'))
        if config.get('curated_from'):sample_directory=Path(config['curated_from'])/'observer'
    with open_binary(directory/'observations.jsonl.zst') as observations,open_binary(sample_directory/'demonstrations.jsonl.zst') as demonstrations:
        transitions_path=sample_directory/'player-transitions.jsonl.zst'
        transitions=open_binary(transitions_path) if transitions_path.exists() else None
        try:
            for index in indices:
                a,b=index['offsets']['observations'];observations.seek(a);frame=decode_frame(observations.read(b-a))
                if frame['sequence']!=index['source_sequence']:raise ValueError('Shadow sequence mismatch')
                if frame.get('match_clock') and not frame['match_clock'].get('paused'):state['frame']=frame
                effects.extend(tracker.observe(frame,manifest['observer_match_id']))
                for name,stream in (('demonstrations',demonstrations),('player_transitions',transitions)):
                    if stream is None or name not in index['offsets']:continue
                    a,b=index['offsets'][name];stream.seek(a);raw=stream.read(b-a)
                    if len(raw)!=b-a:raise ValueError('Incomplete indexed shadow sample range')
                    for line in raw.decode('utf-8').splitlines():
                        row=json.loads(line)
                        if row['source_sequence']!=frame['sequence']:raise ValueError('Shadow sample index mismatch')
                        if name=='player_transitions':
                            self_keys={identity(x) for x in actors(frame) if x.get('relation_to_self')=='self'}
                            if frame.get('spectator_observation'):
                                if row.get('observation_mode')!='spectator' or row.get('used_for_specialized_training') is not False:continue
                            elif not self_keys or row.get('relation_to_observer')!='friendly' or tuple(row['actor_identity']) in self_keys:continue
                            row={**row,'role_id':5,'macro_proxy':None}
                        rows.append(row)
                state['last_row']=index['run_row']
            state.update(index_offset=next_offset,index_records=next_records)
        finally:
            if transitions:transitions.close()
    frame=state.get('frame')
    if frame is None:return None
    tick=frame['match_clock']['logic_tick_ms']
    return manifest,frame,[r for r in rows if r['to_tick_ms']<=tick],list(effects)


class Shadow:
    def __init__(self,device='cpu'):
        self.device=torch.device(device)
        self.signature=None;self.model=None;self.sha=None;self.trained_pairs=set();self.tail_state={}
        self.effect_signature=None;self.archived_effects=[]

    def load(self,path):
        signature=(str(path),path.stat().st_mtime_ns,path.stat().st_size)
        if signature!=self.signature:
            before=checkpoint_digest(path);checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            model=policy_from_checkpoint(checkpoint).to(self.device).eval()
            if checkpoint_digest(path)!=before:raise ValueError('Shadow checkpoint changed during loading')
            self.model=model;self.sha=before;self.signature=signature
            self.trained_pairs={tuple(p) for p in checkpoint.get('trained_role_hero_pairs',[])}

    @torch.no_grad()
    def step(self,source,training,allow_closed=False):
        self.load(training/'latest-candidate.pt')
        base={'schema':'native-neural-shadow-v1','controls_device':False,'opens_collector_connection':False,
            'device':str(self.device),'checkpoint_sha256':self.sha,'source':str(source),'checked_unix_s':time.time(),
            'effect_history_ordering':'match_tick_event_id_v1',
            'forecast_horizon_ms':132,'future_labels_used':False,'own_actor_excluded':True}
        live_path=source/'observer/live-status.json'
        live=json.loads(live_path.read_text(encoding='utf-8')) if live_path.exists() else {}
        if not allow_closed and (time.time()-live.get('checked_unix_s',0)>5 or live.get('game_time_s') is None):
            return {**base,'status':'waiting_for_live_match'}
        if live.get('capture_integrity',{}).get('learning_blocked'):return {**base,'status':'capture_integrity_blocked'}
        tail=committed_tail(source,allow_closed,self.tail_state)
        if tail is None:return {**base,'status':'waiting_for_committed_match'}
        manifest,frame,rows,effects=tail
        age=(time.monotonic_ns()-frame['host_receive_perf_ns'])/1e6
        base.update(frame_age_ms=age,source_sequence=frame['sequence'],match_id=manifest['observer_match_id'])
        if not allow_closed and not 0<=age<=2000:return {**base,'status':'committed_frame_stale'}
        effect_file=training/'observed-skill-effects.jsonl'
        if effect_file.exists():
            signature=(str(effect_file),effect_file.stat().st_mtime_ns)
            if signature!=self.effect_signature:
                self.archived_effects=read_effect_events(effect_file)
                self.effect_signature=signature
        effects=merge_effect_events(effects,self.archived_effects if effect_file.exists() else [])
        windows=queries(rows,frame,self.trained_pairs)
        if not windows:return {**base,'status':'waiting_for_trained_contiguous_actor_history','trained_role_hero_pairs':sorted(self.trained_pairs)}
        rows,indices=prepare_forecast_rows(windows,effects)
        batch=tensor_batch(rows,indices,list(range(len(indices))),self.device)
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        started=time.perf_counter_ns();direction,skill,macro,effect=self.model(*batch[:4]);elapsed=(time.perf_counter_ns()-started)/1e6
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device);elapsed=(time.perf_counter_ns()-started)/1e6
        forecasts=[]
        for i,w in enumerate(indices):
            row=rows[w[-1]];p=direction[i].softmax(-1)
            forecasts.append({'actor_identity':row['actor_identity'],'role_id':row['role_id'],'hero_id':row['hero_id'],
                'from_tick_ms':row['from_tick_ms'],'target_tick_ms':row['to_tick_ms'],'direction_class':int(p.argmax()),
                'direction_class_frame':'camp_canonical_xz','world_direction_xz':world_direction(int(p.argmax()),row['actor_identity'][3]),
                'direction_confidence':float(p.max()),'conditional_effect_slot_distribution':effect[i].softmax(-1).tolist(),
                'effect_is_cast_probability':False,'movement_may_include_forced_displacement':True})
        return {**base,'status':'archive_forecast_verification' if allow_closed else 'forecast_only',
            'frame_age_ms':(time.monotonic_ns()-frame['host_receive_perf_ns'])/1e6,
            'inference_ms':elapsed,'forecasts':forecasts,'live_control_eligible':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runtime',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--once',action='store_true');p.add_argument('--archive-check',action='store_true')
    p.add_argument('--poll-seconds',type=float,default=.1)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);shadow=Shadow(args.device);last=None
    if not .05<=args.poll_seconds<=2:p.error('Poll interval must be 0.05..2 seconds')
    while not (args.output/'STOP_SHADOW').exists():
        try:
            runtime=json.loads(args.runtime.read_text(encoding='utf-8'));result=shadow.step(Path(runtime['control']['source']),Path(runtime['training']['output']),args.archive_check)
            marker=(result.get('source_sequence'),result.get('checkpoint_sha256'),result['status'])
            if marker!=last and result.get('forecasts'):
                with (args.output/'neural-forecasts.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(result,ensure_ascii=False)+'\n')
            last=marker
        except Exception as exc:result={'status':'error','error':f'{type(exc).__name__}: {exc}','controls_device':False,'checked_unix_s':time.time()}
        save(args.output/'shadow-status.json',result)
        if args.once:break
        time.sleep(args.poll_seconds)


if __name__=='__main__':main()

"""One frozen observer network for five independent committed match journals.

Reads archived states only. No ADB, collector connection, policy override, or
optimizer. Predictions retain slot/session identity and cannot dispatch input.
"""
import argparse
from collections import deque
import json,time
from pathlib import Path
from .runtime_threads import configure_cpu_threads
configure_cpu_threads()
import torch
from .atomic_json import save
from .bot_observer import DemonstrationTracker
from .bot_observation import identity,actors
from .bot_skill_effects import SkillEffectTracker
from .bot_storage import open_binary
from .learning_metrics import decode_frame
from .neural_shadow import Shadow,queries,prepare_forecast_rows,world_direction
from .bot_observer_training import tensor_batch,checkpoint_digest


class ForecastHistory:
    def __init__(self,binding):
        self.binding=binding;self.tracker=DemonstrationTracker();self.effects=SkillEffectTracker()
        self.rows=deque(maxlen=2400);self.events=deque(maxlen=2048);self.scope=None;self.tick=None;self.frame=None

    def observe(self,frame,match_id,focus):
        clock=frame.get('match_clock') or {};tick=clock.get('logic_tick_ms');scope=(frame.get('session_id'),clock.get('source_identity'),match_id)
        if type(tick) is not int or clock.get('paused'):
            self.rows.clear();self.events.clear();self.tracker.reset();self.frame=None;self.tick=None;return
        if scope!=self.scope or self.tick is not None and (tick<self.tick or tick-self.tick>1500):
            self.rows.clear();self.events.clear();self.tracker.reset();self.effects=SkillEffectTracker()
        self.scope=scope;self.tick=tick;role_map={}
        population=actors(frame)
        for actor in population:
            if actor.get('kind')=='heroes' and actor.get('relation_to_self')=='self':role_map[identity(actor)]=self.binding['role_id']
        key=tuple(focus.get('actor_identity') or [])
        if key and focus.get('status')=='identified_proxy' and any(identity(a)==key and a.get('camp')==3-frame.get('self_camp',0) for a in population):
            role_map[key]=self.binding['role_id']
        self.tracker.observe(frame,role_map)
        for row in self.tracker.player_transitions:
            row={**row,'role_id':row['role_id'] if row['role_id'] is not None else 5,'match_id':match_id,'macro_proxy':None}
            self.rows.append(row)
        self.events.extend(self.effects.observe(frame,match_id));self.frame=frame


def status_is_recent(path,live,now=None):
    # Existing five-account statuses predate checked_unix_s. File freshness is
    # advisory only; the actual forecast still requires fresh host_receive_ns.
    stamp=live.get('checked_unix_s')
    if type(stamp) not in (int,float):stamp=Path(path).stat().st_mtime
    return 0<=(time.time() if now is None else now)-stamp<=10


class CommittedSlot:
    def __init__(self,root,binding):
        self.root=Path(root);self.binding=binding;self.history=ForecastHistory(binding)
        self.manifest=None;self.index_offset=0;self.last_sequence=None;self.stream=None;self.closed=False

    def close(self):
        if self.stream:self.stream.close();self.stream=None

    def match_id(self,manifest):
        return manifest.get('observer_match_id') or str(self.root.resolve())+':'+str(manifest['match_index'])

    def poll(self):
        manifests=sorted((self.root/'matches').glob('*/manifest.json'))
        if not manifests:return dict(status='waiting_for_committed_match')
        path=manifests[-1];manifest=json.loads(path.read_text('utf-8'))
        if self.manifest!=path:
            self.close();self.manifest=path;self.index_offset=0;self.history=ForecastHistory(self.binding)
        if manifest['status']!='open':return dict(status='waiting_for_next_match')
        live_path=self.root/'live-status.json';live=json.loads(live_path.read_text('utf-8')) if live_path.exists() else {}
        if not status_is_recent(live_path,live):return dict(status='agent_status_stale')
        if live.get('hero_binding',{}).get('status')!='matched':return dict(status='hero_binding_not_matched')
        indices=[]
        with (path.parent/'index.jsonl').open('rb') as f:
            f.seek(self.index_offset)
            while True:
                start=f.tell();line=f.readline()
                if not line.endswith(b'\n'):f.seek(start);break
                indices.append(json.loads(line))
            self.index_offset=f.tell()
        # Prediction only consumes a bounded recent history. Original recording
        # and training pipelines retain every frame; no archival frames are cut.
        if len(indices)>96:self.history=ForecastHistory(self.binding);indices=indices[-96:]
        if self.stream is None:self.stream=open_binary(self.root/'observations.jsonl.zst')
        for index in indices:
            begin,end=index['offsets']['observations']
            if hasattr(self.stream.raw,'refresh_index') and end>self.stream.raw.size:self.stream.raw.refresh_index()
            self.stream.seek(begin);raw=self.stream.read(end-begin);frame=decode_frame(raw)
            if frame['sequence']!=index['source_sequence']:raise ValueError('Committed slot sequence mismatch')
            self.history.observe(frame,self.match_id(manifest),live.get('opponent_role_focus') or {})
            self.last_sequence=frame['sequence']
        if not self.history.frame:return dict(status='waiting_for_advancing_history')
        age=(time.monotonic_ns()-self.history.frame['host_receive_perf_ns'])/1e6
        if not 0<=age<=2000:return dict(status='committed_frame_stale',frame_age_ms=age)
        return dict(status='ready_for_forecast',frame_age_ms=age,source_sequence=self.last_sequence,match_id=self.match_id(manifest))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--once',action='store_true');a=p.parse_args()
    config=json.loads((a.source/'config.json').read_text('utf-8'));report=json.loads((a.checkpoint.parent/'latest-training.json').read_text('utf-8'))
    if report.get('status')!='trained_shadow_only' or checkpoint_digest(a.checkpoint)!=report.get('checkpoint_sha256'):raise ValueError('Completed fixed observer checkpoint required')
    bindings=[b for b in config['agents'] if b.get('enabled')]
    if len(bindings)!=5:raise ValueError('Expected five account journals')
    a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);shadow=Shadow(a.device);shadow.load(a.checkpoint)
    slots={b['slot_id']:CommittedSlot(a.source/b['slot_id'],b) for b in bindings};last=None
    try:
        while not (a.output/'STOP_SHADOW').exists():
            started=time.perf_counter();windows=[];owners=[];statuses={}
            for name,slot in slots.items():
                try:
                    status=slot.poll();statuses[name]=status
                    if status['status']!='ready_for_forecast':continue
                    history=slot.history;frames=queries(list(history.rows),history.frame,shadow.trained_pairs)
                    for window in frames:owners.append(name);windows.append((window,list(history.events)))
                    if not frames:statuses[name]['status']='waiting_for_trained_actor_history'
                except (OSError,ValueError,KeyError) as error:
                    statuses[name]=dict(status='unavailable',error=str(error));slot.history=ForecastHistory(slot.binding)
            forecasts={name:[] for name in slots};elapsed=None
            if windows:
                rows=[];indices=[]
                for window,events in windows:
                    enriched,ix=prepare_forecast_rows([window],events);offset=len(rows);rows.extend(enriched);indices.extend([[offset+j for j in x] for x in ix])
                batch=tensor_batch(rows,indices,list(range(len(indices))),shadow.device)
                if shadow.device.type=='cuda':torch.cuda.synchronize(shadow.device)
                began=time.perf_counter()
                with torch.no_grad():direction,skill,macro,effect=shadow.model(*batch[:4])
                if shadow.device.type=='cuda':torch.cuda.synchronize(shadow.device)
                elapsed=(time.perf_counter()-began)*1000
                for i,index in enumerate(indices):
                    row=rows[index[-1]];prob=direction[i].softmax(-1);name=owners[i]
                    forecasts[name].append(dict(actor_identity=row['actor_identity'],role_id=row['role_id'],hero_id=row['hero_id'],
                        from_tick_ms=row['from_tick_ms'],target_tick_ms=row['to_tick_ms'],direction_class=int(prob.argmax()),
                        direction_confidence=float(prob.max()),world_direction_xz=world_direction(int(prob.argmax()),row['actor_identity'][3]),
                        conditional_effect_slot_distribution=effect[i].softmax(-1).tolist(),effect_is_cast_probability=False))
            result=dict(schema='five-observer-shadow-v1',checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=shadow.sha,
                device=str(shadow.device),parameters=sum(v.numel() for v in shadow.model.parameters()),
                shared_model_copies=1,slots={k:{**v,'forecasts':forecasts[k]} for k,v in statuses.items()},
                inference_ms=elapsed,step_ms=(time.perf_counter()-started)*1000,controls_device=False,
                actual_actions_use_this_network=False,future_labels_used=False,own_actor_excluded=True,opens_collector_connection=False,checked_unix_s=time.time())
            marker=tuple((k,v.get('source_sequence')) for k,v in statuses.items())
            if marker!=last and any(forecasts.values()):
                with (a.output/'forecasts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
            last=marker;save(a.output/'status.json',result)
            if a.once:break
            time.sleep(max(0,.1-(time.perf_counter()-started)))
    finally:
        for slot in slots.values():slot.close()

if __name__=='__main__':main()

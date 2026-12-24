"""Per-match, per-actor replay diagnostics on a frozen neural checkpoint (CPU)."""
from collections import defaultdict
import hashlib,io,json,time
from pathlib import Path
from .runtime_threads import configure_cpu_threads
configure_cpu_threads()
import torch
from .atomic_json import save
from .bot_observer_training import (ObserverPolicy,SCHEMA,load_samples,make_windows,add_motion_history,
    integrity_filter,evaluate,policy_from_checkpoint)
from .bot_skill_effects import other_friendly_samples,enrich_samples
from .bot_storage import open_text


def motion_metrics(source,match_ids):
    result={};previous={};path=Path(source)/'observer/player-transitions.jsonl.zst'
    if not path.exists():return result
    _,integrity=integrity_filter(Path(source),[])
    with open_text(path) as stream:
        for line in stream:
            r=json.loads(line)
            if r.get('match_id') not in match_ids:continue
            if any(r['match_id']==q['match_id'] and r['to_tick_ms']>=q['from_tick_ms'] and
                   (q['active'] or r['from_tick_ms']<=q['to_tick_ms']) for q in integrity['ranges']):continue
            key=(r['match_id'],tuple(r['actor_identity']),r.get('history_segment'));old=previous.get(key);previous[key]=r
            label=r.get('direction_proxy');old_label=old.get('direction_proxy') if old else None
            name=r['match_id']+'|'+':'.join(map(str,r['actor_identity']))
            item=result.setdefault(name,{'actor_identity':r['actor_identity'],'match_id':r['match_id'],
                'transitions':0,'direction_changes':0,'abrupt_reversals_within_300ms':0,'proxy_is_actual_input':False})
            if not old or old['to_tick_ms']!=r['from_tick_ms'] or label is None or old_label is None:continue
            item['transitions']+=1;item['direction_changes']+=int(label!=old_label)
            if label<16 and old_label<16:
                delta=min(abs(label-old_label),16-abs(label-old_label))
                if delta>=6 and r['to_tick_ms']-r['from_tick_ms']<=300:item['abrupt_reversals_within_300ms']+=1
    for item in result.values():
        item['direction_change_fraction']=item['direction_changes']/item['transitions'] if item['transitions'] else None
        item['rapid_reversal_fraction']=item['abrupt_reversals_within_300ms']/item['transitions'] if item['transitions'] else None
    return result


def evaluate_source(source,evidence_output,checkpoint,output,match_ids,reference_report):
    source=Path(source);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frozen=output/'checkpoint.pt'
    if not frozen.exists():
        raw=Path(checkpoint).read_bytes();tmp=output/'checkpoint.tmp.pt';tmp.write_bytes(raw);tmp.replace(frozen)
        save(output/'checkpoint-provenance.json',{'source':str(checkpoint),'sha256':hashlib.sha256(raw).hexdigest(),
            'frozen_unix_s':time.time(),'reference_report':reference_report,'evaluation_is_online_prequential':False})
    raw=frozen.read_bytes();weights=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    provenance=json.loads((output/'checkpoint-provenance.json').read_text(encoding='utf-8'))
    reference_report=provenance['reference_report']
    torch.set_num_threads(1);model=policy_from_checkpoint(weights);model.eval()
    pairs={tuple(p) for p in weights.get('trained_role_hero_pairs',[])}
    config_path=source/'config.json'
    config=json.loads(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
    rows=load_samples(source/'observer/demonstrations.jsonl.zst',teacher_heroes=weights['teacher_hero_ids'],
        allow_actual_spectator_heroes=config.get('observation_mode')=='spectator')
    rows+=other_friendly_samples(source,Path(evidence_output))
    rows,integrity=integrity_filter(source,rows)
    events=[];path=Path(evidence_output)/'observed-skill-effects.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            event=json.loads(line)
            if not any(event['match_id']==q['match_id'] and event['first_observed_tick_ms']>=q['from_tick_ms'] and
                       (q['active'] or event['first_observed_tick_ms']<=q['to_tick_ms']) for q in integrity['ranges']):events.append(event)
    rows=add_motion_history(enrich_samples(rows,events));windows=make_windows(rows);groups=defaultdict(list)
    for i,w in enumerate(windows):
        row=rows[w[-1]]
        if row['match_id'] in match_ids and (row['role_id'],row['hero_id']) in pairs:
            groups[(row['match_id'],tuple(row['actor_identity']),row['role_id'])].append(i)
    result=[];enabled=torch.tensor(reference_report.get('cooldown_heads_enabled',[False]*7),dtype=torch.bool)
    for (match,actor,role),indices in groups.items():
        result.append({'match_id':match,'actor_identity':list(actor),'role_id':role,'hero_id':actor[2],
            'camp':actor[3],'source':str(source),'metrics':evaluate(model,rows,windows,indices,torch.device('cpu'),enabled),
            'partition':reference_report.get('match_splits',{}).get(match,'unassigned'),
            'is_replay_diagnostic':True,'is_prospective_evaluation':False,'model_controls_actor':False})
    value={'schema':'native-hero-replay-diagnostics-v1','checkpoint_sha256':hashlib.sha256(raw).hexdigest(),
        'checkpoint':str(frozen),'source':str(source),'matches':list(match_ids),'actors':result,'integrity':integrity,
        'completed_unix_s':time.time(),'all_game_frames_used':False,
        'resident_row_limits_per_source':{'enemy_specialists':120000,'other_friendlies':60000},
        'evaluated_rows':len(rows),'recordings_discarded':False,'motion_proxies':motion_metrics(source,match_ids)}
    save(output/'evaluation.json',value);return value

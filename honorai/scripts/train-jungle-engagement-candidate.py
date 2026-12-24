"""Ground a combat-opportunity auxiliary head in past frames, without fabricating actions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_candidate_eval import combined_caches
from hok_ai.bot_recording import export_match,save
from hok_ai.bot_reward_training import replay_agent
from hok_ai.bot_recurrent_candidate import fit_recurrent
from hok_ai.training_resources import lower_training_priority,training_budget
from hok_ai.torch_device import training_device


def key(row):
    return (str(Path(row['source_run']).resolve()),row['agent'],row.get('dataset_episode_index'),
        row['session_id'],row['from_sequence'],row['to_sequence'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--cache-list',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--epochs',type=int,default=60);args=parser.parse_args()
    device=training_device(args.device);args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'resource-policy.json',{'priority':lower_training_priority(),'budget':training_budget(args.source,device)})
    if not training_budget(args.source,device)['ready']:raise RuntimeError('Defer experiment under resource pressure')
    config=json.loads((args.source/'config.json').read_text(encoding='utf-8'))
    binding=next(b for b in config['agents'] if b.get('enabled') and b['slot_id']=='jungle')
    path=sorted((args.source/'jungle/matches').glob('*/manifest.json'))[-1]
    manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest['status']!='closed':raise ValueError('Use a closed immutable source episode')
    start=time.perf_counter();export=args.output/'indexed-episode'
    export_match(path,export,config,reference_only=True)
    reference_s=time.perf_counter()-start
    reward=json.loads((args.source/'jungle/reward-config.json').read_text(encoding='utf-8'))
    save(args.output/'status.json',{'status':'replaying_verified_real_episode','unix_s':time.time()})
    start=time.perf_counter();rows,replay=replay_agent(export,binding,reward,args.output/'enriched-replay.jsonl')
    replay_s=time.perf_counter()-start
    teacher={}
    for r in rows:
        r.update(source_run=str(args.source.resolve()),dataset_episode_index=manifest['match_index'])
        teacher[key(r)]=r
    streams,provenance=combined_caches(json.loads(args.cache_list.read_text(encoding='utf-8')))
    count=0;known=Counter();seen=set();overlay=[]
    for stream in streams:
        for r in stream:
            enriched=teacher.get(key(r))
            if enriched is None:continue
            for field in ('reward','config_hash','actor_identity','from_tick_ms','to_tick_ms','rich_features','rich_next_features'):
                if r[field]!=enriched[field]:raise ValueError('Teacher overlay transition differs: '+field)
            r['engagement_teacher']=enriched['engagement_teacher'];seen.add(key(r));count+=1
            label=r['engagement_teacher'];known[str(label['label']) if label['known'] else 'unknown']+=1
            overlay.append({'transition_key':key(r),'engagement_teacher':label})
    if seen!=set(teacher):raise ValueError('Some enriched transitions were absent from verified caches')
    raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in overlay).encode('utf-8')
    (args.output/'teacher-overlay.jsonl').write_bytes(raw)
    save(args.output/'replay-verification.json',{'reward_replay':replay,'reference_export_s':reference_s,'reward_replay_s':replay_s,
        'overlay_rows':count,'teacher_counts':dict(known),'teacher_overlay_sha256':hashlib.sha256(raw).hexdigest(),
        'source_manifest':str(path.resolve()),'source_manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'original_caches_rewritten':False,'counterfactual_actions_or_rewards_added':False})
    save(args.output/'cache-provenance.json',{'caches':provenance})
    reports={}
    for name,enabled in (('gru_without_engagement',False),('gru_with_engagement',True)):
        budget=training_budget(args.source,device)
        if not budget['ready']:save(args.output/'status.json',{'status':'deferred_for_resources',**budget});return
        save(args.output/'status.json',{'status':'training','model':name,'unix_s':time.time()})
        reports[name]=fit_recurrent(streams,args.output/name,device=args.device,epochs=args.epochs,engagement_head=enabled)
    if reports['gru_without_engagement']['split']!=reports['gru_with_engagement']['split']:raise ValueError('Comparison splits differ')
    summary={'schema':'native-jungle-engagement-comparison-v1','same_transition_splits':True,
        'teacher_is_same_frame_rule_proxy':True,'counterfactual_rewards_fabricated':False,
        'models':{name:{'parameters':r['model_parameters'],'samples':r['samples'],'test':r['after']['test'],
            'engagement_head':r.get('engagement_head'),'training_s':r['training_s'],'rejection_reasons':r['rejection_reasons']} for name,r in reports.items()},
        'deployment':'shadow_only','live_win_rate_improvement_verified':False}
    save(args.output/'comparison.json',summary);save(args.output/'status.json',{'status':'completed','unix_s':time.time()})
    print(json.dumps({'teacher_counts':dict(known),'samples':reports['gru_with_engagement']['samples'],
        'engagement_head':reports['gru_with_engagement'].get('engagement_head'),'deployment':'shadow_only'},ensure_ascii=False))


if __name__=='__main__':main()

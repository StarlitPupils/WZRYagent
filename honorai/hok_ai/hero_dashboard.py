"""Local dashboard snapshots: only closed matches, explicit hero/side identities."""
from collections import defaultdict
import argparse,hashlib,json,math,time
from pathlib import Path
from .atomic_json import save
from .learning_metrics import effect_coordination
from .learning_metrics import decode_frame
from .bot_storage import open_binary,open_text
from .bot_observation import actors,identity

ROOT=Path(__file__).resolve().parents[1]
DASHBOARD_VERSION=4
HEROES={166:('亚瑟','对抗'),107:('赵云','打野'),106:('小乔','中路'),133:('狄仁杰','发育'),175:('钟馗','游走'),108:('墨子','游走'),
    155:('艾琳',None),162:('娜可露露',None),177:('成吉思汗',None),502:('裴擒虎',None),135:('项羽',None),
    521:('司空震',None),523:('海月',None),116:('阿轲',None),144:('程咬金',None),163:('橘右京',None),132:('马可波罗',None),
    182:('干将莫邪',None),178:('杨戬',None),115:('高渐离',None),190:('诸葛亮',None),174:('虞姬',None),126:('夏侯惇',None)}


def load(path,default=None):
    return json.loads(Path(path).read_text(encoding='utf-8')) if Path(path).exists() else default


def iso_time(text):
    from datetime import datetime
    return datetime.fromisoformat(text).timestamp() if text else 0


def add_counts(rows):
    """Only merge nonoverlapping segments. Never average percentages directly."""
    result=dict(rows[0]);sums=[k for k in result if k not in ('identity','self') and type(result[k]) in (int,float) and
        not k.endswith(('_fraction','_minute')) and result[k] is not None]
    for key in sums:result[key]=sum(r.get(key,0) for r in rows)
    for name,numerator,denominator,multiplier in (
        ('gold_per_observed_minute','incoming_gold_delta','gold_observed_ms',60000),
        ('tower_exclusion_fraction','tower_exclusion_ms','tower_geometry_observed_ms',1),
        ('near_ally_fraction','near_ally_ms','ally_geometry_observed_ms',1)):
        result[name]=result[numerator]*multiplier/result[denominator] if result[denominator] else None
    return result


def continuation_groups(segments):
    """Merge only explicit continuation with agreeing clock, scope and wall time."""
    aliases={};by_match={s['match_id']:s for s in segments}
    for segment in segments:
        config=load(Path(segment['source'])/'config.json',{});resume=config.get('resume_observed_match') or {}
        previous=by_match.get(resume.get('match_id'))
        if not previous:continue
        a=load(previous['manifest']);b=load(segment['manifest'])
        gap=b['first_tick_ms']-a['last_tick_ms'];wall=iso_time(b.get('opened_utc'))-iso_time(a.get('closed_utc'))
        if a.get('scope')==b.get('scope')==resume.get('scope') and 0<=gap<=5000 and 0<=wall<=10:
            aliases[segment['match_id']]=previous['match_id']
    def canonical(key):
        seen=set()
        while key in aliases and key not in seen:seen.add(key);key=aliases[key]
        return key
    return canonical


def roster_metadata(segment):
    directory=Path(segment['manifest']).parents[2];manifest=load(segment['manifest']);lines=(Path(segment['manifest']).parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:manifest['records']]
    names={}
    with open_binary(directory/'observations.jsonl.zst') as stream:
        for at in sorted({0,min(100,len(lines)-1),max(0,len(lines)//2)}):
            row=json.loads(lines[at]);a,b=row['offsets']['observations'];stream.seek(a);frame=decode_frame(stream.read(b-a))
            if frame['sequence']!=row['source_sequence']:raise ValueError('Roster index mismatch')
            for actor in actors(frame):
                if actor['kind']=='heroes':names[tuple(identity(actor))]=actor.get('display_name') or actor.get('runtime_name')
    return names


def operation_metrics(segments):
    result={}
    for segment in segments:
        directory=Path(segment['manifest']).parents[2];path=directory/'operations.jsonl.zst'
        if not path.exists():continue
        manifest=load(segment['manifest']);lines=(Path(segment['manifest']).parent/'index.jsonl').read_text(encoding='utf-8').splitlines()[:manifest['records']]
        with open_binary(path) as stream:
            for line in lines:
                index=json.loads(line)
                if 'operations' not in index['offsets']:continue
                a,b=index['offsets']['operations'];stream.seek(a);raw=stream.read(b-a)
                if not raw:continue
                record=json.loads(raw)
                if record['source_sequence']!=index['source_sequence']:raise ValueError('Operation metrics sequence mismatch')
                key=tuple((record.get('label') or {}).get('actor_identity') or [])
                if len(key)!=4:continue
                r=result.setdefault(key,{'requests':0,'acknowledged':0,'movement_requests':0,'continuous_hold_requests':0,
                    'pointer_down_events':0,'pointer_up_events':0,'latencies_ms':[],'request_latencies_ms':[],
                    'input_start_latencies_ms':[],'input_start_latency_by_operation':{},
                    'neural_advice_evaluated':0,'neural_advice_applied':0,'neural_advice_fallback_reasons':{},
                    'request_latency_by_operation':{},'configured_gesture_exceeds_150ms':0})
                r['requests']+=1;r['acknowledged']+=record.get('executed') is True
                advice=(record.get('label') or {}).get('neural_motion_advice') or {}
                if advice:
                    r['neural_advice_evaluated']+=1
                    r['neural_advice_applied']+=advice.get('applied') is True and record.get('executed') is True
                    if advice.get('applied') is not True:
                        reason=advice.get('status','unknown');reasons=r['neural_advice_fallback_reasons'];reasons[reason]=reasons.get(reason,0)+1
                if record['label'].get('action')=='MOVE':r['movement_requests']+=1;r['continuous_hold_requests']+=record.get('continuous_hold') is True
                for event in record.get('pointer_events') or []:
                    r['pointer_down_events']+=event.get('event')=='DOWN';r['pointer_up_events']+=event.get('event')=='UP'
                start,end=record.get('host_start_ns'),record.get('host_end_ns')
                if start is not None and end is not None and 0<=end-start<=10_000_000_000:r['latencies_ms'].append((end-start)/1e6)
                pipeline=record.get('pipeline_latency') or {}
                begin=pipeline.get('request_to_input_start_upper_bound_ms')
                if type(begin) in (int,float) and math.isfinite(begin) and begin>=0:
                    r['input_start_latencies_ms'].append(begin)
                    r['input_start_latency_by_operation'].setdefault(record['label'].get('operation','UNKNOWN'),[]).append(begin)
                full=pipeline.get('request_to_ack_ms')
                if type(full) in (int,float) and math.isfinite(full) and full>=0:
                    r['request_latencies_ms'].append(full)
                    r['request_latency_by_operation'].setdefault(record['label'].get('operation','UNKNOWN'),[]).append(full)
                r['configured_gesture_exceeds_150ms']+=pipeline.get('irreducible_configured_gesture_exceeds_target') is True
    for row in result.values():
        values=sorted(row.pop('latencies_ms'));row['ack_latency_samples']=len(values)
        row['ack_latency_p50_ms']=values[math.ceil(.5*len(values))-1] if values else None
        row['ack_latency_p95_ms']=values[math.ceil(.95*len(values))-1] if values else None
        row['continuous_hold_fraction']=row['continuous_hold_requests']/row['movement_requests'] if row['movement_requests'] else None
        full=sorted(row.pop('request_latencies_ms'));row['request_to_ack_samples']=len(full)
        row['request_to_ack_p50_ms']=full[math.ceil(.5*len(full))-1] if full else None
        row['request_to_ack_p95_ms']=full[math.ceil(.95*len(full))-1] if full else None
        begin=sorted(row.pop('input_start_latencies_ms'));row['input_start_latency_samples']=len(begin)
        row['request_to_input_start_p50_ms']=begin[math.ceil(.5*len(begin))-1] if begin else None
        row['request_to_input_start_p95_ms']=begin[math.ceil(.95*len(begin))-1] if begin else None
        row['request_to_input_start_max_ms']=max(begin) if begin else None
        row['input_start_over_150ms']=sum(v>=150 for v in begin)
        for op,values in row['input_start_latency_by_operation'].items():
            values.sort();row['input_start_latency_by_operation'][op]={'samples':len(values),
                'p95_ms':values[math.ceil(.95*len(values))-1],'max_ms':max(values),'over_150ms':sum(v>=150 for v in values)}
        for op,values in row['request_latency_by_operation'].items():
            values.sort();row['request_latency_by_operation'][op]={'samples':len(values),'p95_ms':values[math.ceil(.95*len(values))-1],
                'max_ms':max(values),'over_150ms':sum(v>=150 for v in values)}
        row['actual_game_input_accepted_verified']=False
    return result


def build(runtime_path,output,evaluate_neural=False):
    runtime=load(runtime_path);metrics=load(Path(runtime['learning_metrics']['output'])/'match-metrics.json')
    if not metrics:raise ValueError('Waiting for match metrics')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'games').mkdir(exist_ok=True);source=Path(runtime['control']['source'])
    config=load(source/'config.json');training=Path(runtime['training']['output']);report=load(training/'latest-training.json',{})
    historical={str(source):str(training),**{h['source']:h['output'] for h in config.get('demonstration_history_sources',[])}}
    closed=defaultdict(list);pending=[]
    canonical=continuation_groups(metrics['matches'])
    for segment in metrics['matches']:
        if segment['status']=='closed':closed[canonical(segment['match_id'])].append(segment)
        else:pending.append(segment['match_id'])
    events={};utilities=[]
    for raw_source,directory in historical.items():
        path=Path(directory)/'observed-skill-effects.jsonl'
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                event=json.loads(line);events[event['event_id']]=event
        path=Path(raw_source)/'observer/utility-events.jsonl.zst'
        if path.exists():
            with open_text(path) as stream:
                for line in stream:utilities.append(json.loads(line))
    games=[]
    for match,segments in closed.items():
        manifests=[load(s['manifest']) for s in segments];key=hashlib.sha256(match.encode()).hexdigest()[:16]
        signature=hashlib.sha256(json.dumps([s['manifest_fingerprint'] for s in segments]).encode()).hexdigest()
        cached=load(output/'games'/f'{key}.json')
        if cached and cached.get('dashboard_version')==DASHBOARD_VERSION and cached.get('recording_fingerprint')==signature and (not evaluate_neural or cached.get('replay_evaluation_ready')):
            games.append(cached);continue
        save(output/'build-status.json',{'status':'building_match','match_id':match,'checked_unix_s':time.time()})
        evaluations=[]
        if evaluate_neural:
            from .hero_evaluation import evaluate_source
            for segment in segments:
                evidence=historical.get(segment['source'])
                if not evidence:continue
                identity=hashlib.sha256((match+segment['source']+signature).encode()).hexdigest()[:20]
                directory=output/'replay-evaluations'/identity;value=load(directory/'evaluation.json')
                if not value:
                    existing=[load(p) for p in (output/'replay-evaluations').glob('*/evaluation.json')]
                    value=next((e for e in existing if e['source']==segment['source'] and e['matches']==[segment['match_id']]),None)
                    if value and not value.get('motion_proxies'):
                        from .hero_evaluation import motion_metrics
                        value['motion_proxies']=motion_metrics(segment['source'],[segment['match_id']])
                if not value:
                    value=evaluate_source(segment['source'],evidence,training/'latest-candidate.pt',directory,[segment['match_id']],report)
                evaluations.append(value)
        by_actor=defaultdict(list)
        for s in segments:
            for player in s['players']:by_actor[tuple(player['identity'])].append((s,player))
        raw_matches={s['match_id'] for s in segments}
        match_events=[e for e in events.values() if e['match_id'] in raw_matches]
        names={}
        for segment in segments:names.update(roster_metadata(segment))
        operation_summary=operation_metrics(segments)
        players=[]
        for actor,group in by_actor.items():
            group.sort(key=lambda g:load(g[0]['manifest'])['first_tick_ms'])
            included=[];end=-1;overlap=False
            for s,p in group:
                manifest=load(s['manifest'])
                if manifest['first_tick_ms']<end:overlap=True;continue
                included.append(p);end=manifest['last_tick_ms']
            stats=add_counts(included);hero=actor[2];camp=actor[3]
            diag=[a for e in evaluations for a in e['actors'] if tuple(a['actor_identity'])==actor]
            selected=max(diag,key=lambda a:a['metrics'].get('samples',0)) if diag else None
            effect=[e for e in match_events if tuple(e['actor_identity'])==actor]
            utility=[e for e in utilities if e.get('match_id') in raw_matches and tuple(e.get('actor_identity',[]))==actor]
            utility_counts={name:sum(e.get('action')==name for e in utility) for name in ('RECOVER','RECALL','SUMMONER')}
            role=selected['role_id'] if selected else None
            role_name=['对抗','打野','中路','发育','游走'][role] if role is not None and role<5 else None
            role_basis='observed_teacher_specialist' if role_name else 'unknown_record_only'
            self_camp=next((key[3] for key,parts in by_actor.items() if any(p['self'] for s,p in parts)),None)
            source_config=load(Path(group[0][0]['source'])/'config.json',{})
            expected=source_config.get('teacher_hero_ids',[])
            if not role_name and source_config.get('teacher_roles_user_confirmed') and camp!=self_camp and hero in expected and sorted(k[2] for k in by_actor if k[3]==camp)==sorted(expected):
                role=expected.index(hero);role_name=['对抗','打野','中路','发育','游走'][role];role_basis='user_confirmed_teacher_room_role'
            if not role_name and stats['self'] and hero==source_config.get('observer_binding',{}).get('hero_id'):
                role=source_config['observer_binding']['role_id'];role_name=['对抗','打野','中路','发育','游走'][role];role_basis='configured_own_hero_binding'
            skill_counts={str(slot):sum(e['core_slot']==slot for e in effect) for slot in (1,2,3)}
            coordination=0
            for e in effect:
                targets={tuple(t['identity']) for t in e['targets']}
                for other in match_events:
                    if (other['camp']==camp and tuple(other['actor_identity'])!=actor and
                        0<=e['first_observed_tick_ms']-other['first_observed_tick_ms']<=2000 and
                        targets&{tuple(t['identity']) for t in other['targets']}):coordination+=1
            den=stats['valid_transition_ms']
            quality=stats['cooldown_conflict_observations']/stats['observations'] if stats['observations'] else None
            self_actor=stats['self'];operations={}
            if self_actor:
                for s in segments:
                    for name,n in s['operation_requests_and_acknowledgments'].items():operations[name]=operations.get(name,0)+n
            motion=[v for e in evaluations for v in e.get('motion_proxies',{}).values() if tuple(v['actor_identity'])==actor]
            motion_value=max(motion,key=lambda v:v['transitions']) if motion else None
            player={'actor_key':':'.join(map(str,actor)),'hero_id':hero,'hero_name':names.get(actor) or HEROES.get(hero,(f'英雄 {hero}',None))[0],
                'camp':camp,'self':self_actor,'role':role_name or '位置未核实','role_id':role,
                'role_basis':role_basis,'motion_proxy':motion_value,
                'operation_stability':operation_summary.get(actor),'utility_proxy_events':utility_counts,
                'statistics':stats,'cooldown_conflict_fraction':quality,'effect_events_by_slot':skill_counts,
                'same_target_coordination_proxy_pairs':coordination,'operations':operations,
                'transport_failures':sum(s['input_transport_failures'] for s in segments) if self_actor else None,
                'alive_fraction':stats['alive_observed_ms']/den if den else None,
                'movement_raw_per_second':stats['travel_distance_raw']/(stats['position_observed_ms']/1000) if stats['position_observed_ms'] else None,
                'replay':selected,'replay_unknown_reason':'本账号未作为模仿训练对象' if self_actor else '无已训练角色/英雄组合或连续窗口不足',
                'overlapping_segments_excluded':overlap,'replay_segment_selection':'largest_nonmerged_segment_if_multiple',
                'checkpoint_sha256':next((e['checkpoint_sha256'] for e in evaluations if selected and selected in e['actors']),None),
                'skill_hit_rate':None,'actual_enemy_input_stability':None,'assist_credit':None,'outcome_is_policy_improvement':False}
            players.append(player)
        episode=next((m.get('episode') for m in manifests if m.get('winner_verified')),None) or {}
        game={'id':key,'match_id':match,'recording_fingerprint':signature,'status':'closed','dashboard_version':DASHBOARD_VERSION,
            'source_match_ids':sorted(raw_matches),'continuation_join_verified':len(raw_matches)>1,
            'started_unix_s':min(iso_time(m.get('opened_utc')) for m in manifests),
            'closed_unix_s':max(iso_time(m.get('closed_utc')) for m in manifests),
            'duration_observed_ms':sum(s['observed_contiguous_game_ms'] for s in segments),
            'clock_first_ms':min(m['first_tick_ms'] for m in manifests),'clock_last_ms':max(m['last_tick_ms'] for m in manifests),
            'segments':len(segments),'frames':sum(s['frames'] for s in segments),
            'complete_coverage':len(segments)==1 and segments[0]['coverage_complete'],
            'winner_verified':bool(episode.get('winner') in (1,2)),'winner_camp':episode.get('winner'),
            'self_camp':episode.get('self_camp',next((p['camp'] for p in players if p['self']),None)),
            'capture_gaps':sum(len(s.get('capture_gaps',[])) for s in segments),
            'players':sorted(players,key=lambda p:(p['camp'],p['role_id'] if p['role_id'] is not None else 6,p['hero_id'])),
            'replay_evaluation_ready':evaluate_neural,'updated_unix_s':time.time(),
            'definitions':{'replay':'冻结检查点对历史记录的回放诊断；可能包含训练数据，不是实战策略准确率',
                'unknown':'未知保留为空，不按 0 处理','coverage':'仅统计捕获到的连续区间，不把截段视为完整比赛'}}
        save(output/'games'/f'{key}.json',game);games.append(game)
    games.sort(key=lambda g:g['closed_unix_s'],reverse=True)
    prior=load(output/'dashboard.json',{})
    result={'schema':'honor-hero-dashboard-v1','updated_unix_s':time.time(),'games':games,
        'source_updated_unix_s':metrics['checked_unix_s'],'pending_match_ids':pending,
        'training_batch':report.get('batch'),'training_device':report.get('device'),
        'neural_controls_device':False,'update_policy':'closed_match_once_with_recording_fingerprint',
        'metric_definitions':{'cooldown':'冲突占比是已观测英雄帧中存在冲突的比例，不代表整帧失效',
            'economy':'incoming_gold 字段正增量/有有效经济字段的观测分钟',
            'tower':'保守塔排除几何区域内的可见存活时间占比，不是塔伤',
            'coordination':'同队不同英雄在两秒内出现同目标效果的代理事件，不保证因果配合',
            'confidence':'置信度与校准误差仅来自模型回放，不是胜率',
            'operations':'己方输入请求及模拟器回执，无法确认游戏接受；对方真实输入未知'}}
    # Keep a stable snapshot/ETag while only the training batch changes mid-match.
    if prior.get('games')!=result['games'] or prior.get('pending_match_ids')!=pending or not prior:
        save(output/'dashboard.json',result)
    save(output/'build-status.json',{'status':'ready','games':len(games),'checked_unix_s':time.time()})
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,default=ROOT/'.runtime/current-bot-training.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--once',action='store_true');p.add_argument('--no-neural',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from .training_resources import lower_training_priority
    lower_training_priority()
    while not (args.output/'STOP_DASHBOARD_BUILD').exists():
        try:build(args.runtime,args.output,not args.no_neural)
        except Exception as exc:
            save(args.output/'build-status.json',{'status':'error','error':f'{type(exc).__name__}: {exc}','checked_unix_s':time.time()})
            if args.once:raise
        if args.once:break
        time.sleep(10)


if __name__=='__main__':main()

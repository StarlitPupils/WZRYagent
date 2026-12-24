"""Read committed recordings and completed training reports, without a collector."""
import argparse,json,sys,time,math,hashlib
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.learning_metrics import scan_matches,effect_coordination
from hok_ai.neural_readiness import assess


def build(runtime_path,output):
    runtime=json.loads(runtime_path.read_text(encoding='utf-8'));source=Path(runtime['control']['source'])
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    training=Path(runtime['training']['output']);output.mkdir(parents=True,exist_ok=True)
    cache_file=output/'match-metrics.json';old=json.loads(cache_file.read_text(encoding='utf-8')) if cache_file.exists() else {}
    cache={r['manifest']:r for r in old.get('matches',[])}
    sources=[{'source':str(source),'output':str(training)},*config.get('demonstration_history_sources',[])]
    matches=[];events={};seen=set()
    for item in sources:
        if item['source'] in seen:continue
        seen.add(item['source']);matches+=scan_matches(item['source'],cache,output/'metric-states')
        path=Path(item['output'])/'observed-skill-effects.jsonl'
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                event=json.loads(line);events[event['event_id']]=event
    report=json.loads((training/'latest-training.json').read_text(encoding='utf-8'))
    shadow_path=output/'shadow-status.json'
    shadow=json.loads(shadow_path.read_text(encoding='utf-8')) if shadow_path.exists() else None
    if shadow and time.time()-shadow.get('checked_unix_s',0)>10:shadow=None
    forecast_path=output/'neural-forecasts.jsonl'
    if shadow and forecast_path.exists():
        with forecast_path.open(encoding='utf-8') as stream:
            recent=[json.loads(line) for line in deque(stream,maxlen=300) if line.endswith('\n')]
        recent=[r for r in recent if r.get('status')=='forecast_only' and r.get('checkpoint_sha256')==shadow.get('checkpoint_sha256') and r.get('source')==str(source)]
        shadow['latency_samples']=len(recent)
        if recent:
            quantile=lambda key:sorted(r[key] for r in recent)[math.ceil(.95*len(recent))-1]
            shadow.update(forecast_frame_age_p95_ms=quantile('frame_age_ms'),inference_p95_ms=quantile('inference_ms'),
                latency_statistics_population='latest_300_eligible_forecasts_same_checkpoint_not_all_capture_frames')
    readiness=assess(report,shadow=shadow)
    readiness.update(checked_unix_s=time.time(),checkpoint_sha256=report.get('checkpoint_sha256'),
        training_batch=report['batch'],source=str(source),
        limited_advice_user_authorized=runtime.get('neural_adoption',{}).get('enabled',False),
        automatic_broad_policy_promotion_enabled=False)
    if runtime.get('neural_adoption',{}).get('enabled'):
        archived=source/'source/neural_motion_advice.py';current=ROOT/'hok_ai/neural_motion_advice.py'
        loaded_current=archived.exists() and hashlib.sha256(archived.read_bytes()).digest()==hashlib.sha256(current.read_bytes()).digest()
        readiness['checks']['loaded_advice_implementation_current']=loaded_current
        if not loaded_current:
            readiness['stage_readiness']['limited_enemy_motion_advice']=False
            readiness['stage_readiness']['broad_policy_release']=False
            readiness['blocked_by'].append('loaded_advice_implementation_current')
            readiness['limited_advice_blocked_by'].append('loaded_advice_implementation_current')
    value={'schema':'native-learning-dashboard-v1','checked_unix_s':time.time(),'matches':matches,
        'training_report':str(training/'latest-training.json'),'training_batch':report['batch'],
        'evaluation':{k:report[k] for k in ('validation','test')},'neural_readiness':readiness,
        'shadow_latency':shadow,
        'skill_effect_coordination_proxies':effect_coordination(list(events.values())),
        'metric_families':['direction_and_turns','role_balance','calibration','skill_effect_proxies','survival_and_economy',
            'team_proximity','tower_geometry','transport','capture_quality','verified_outcomes'],
        'actual_win_rate':None,'controlled_policy_improvement_verified':False}
    save(cache_file,value);save(output/'neural-promotion-gates.json',readiness)
    fmt=lambda v:f'{100*v:.2f}%' if v is not None else '未知'
    lines=['# 多维学习指标与神经网络迭代','',f'生成时间戳 {value["checked_unix_s"]:.0f}；GPU 批次 {report["batch"]}；参数 {report["parameters"]:,}。',
        '','| 留出分区 | 方向准确率 | 角误差 | 宏平均召回 | ECE↓ | 转向响应 | 同样本模型/惯性基线 | 效果槽位 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for part in ('validation','test'):
        p=report[part];pair=p.get('paired_previous_direction_comparison',{});angle=p.get('moving_mean_angle_error_degrees')
        lines.append(f'| {part} | {fmt(p.get("direction_accuracy"))} | {angle:.2f}° | {fmt(p.get("direction_macro_recall"))} | {fmt(p.get("direction_ece_10_bins"))} | {fmt(p.get("direction_change_response",{}).get("accuracy"))} | {fmt(pair.get("model_accuracy"))} / {fmt(pair.get("baseline_accuracy"))} | {fmt(p.get("effect_slot_given_event",{}).get("accuracy"))} |' if angle is not None else f'| {part} | 无可评估数据 |')
    lines+=['','方向与效果槽位均为观测代理标签；效果槽位准确率只在出现可归因效果事件的窗口计算。',
        '同样本对照才用于衡量是否超过惯性；各分区仍是反复观察的留出集，需要新增未来对局复核。',
        '','| 记录段 | 帧数 | 连续覆盖秒 | 己方账号死亡转变 | 收入字段增量/分钟 | 塔排除区占比 | 邻近队友占比 | 已核实结算 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for m in matches:
        own=next((p for p in m['players'] if p['self']),{})
        gold=own.get('gold_per_observed_minute');name=Path(m['source']).name+'/'+Path(m['manifest']).parent.name
        lines.append(f'| {name} | {m["frames"]:,} | {m["observed_contiguous_game_ms"]/1000:.1f} | {own.get("observed_deaths","未知")} | {gold:.1f} | {fmt(own.get("tower_exclusion_fraction"))} | {fmt(own.get("near_ally_fraction"))} | {m["winner_verified"]} |' if gold is not None else f'| {name} | {m["frames"]:,} | {m["observed_contiguous_game_ms"]/1000:.1f} | {own.get("observed_deaths","未知")} | 未知 | {fmt(own.get("tower_exclusion_fraction"))} | {fmt(own.get("near_ally_fraction"))} | {m["winner_verified"]} |')
    lines+=['','以上保留双方每名英雄的独立分母，完整 JSON 含观测时间、缺口、血量下降、移动、冷却冲突和输入回执。',
        '收入是 incoming_gold 字段正增量代理；死亡是可见存活到死亡转变，不能替代结算 KDA。塔排除区不是仇恨/伤害证明，邻近队友不是助攻。',
        '记录段不是完整比赛数；断档、截段和未核实结果均保留。统计包含不同操作来源，不能用作策略因果优劣比较。',
        '','神经网络当前阶段：旁路评估。后续依次进入有限建议、受限动作和协同在线训练，每阶段保留回退。',
        '当前未满足：'+ '、'.join(readiness['blocked_by'])+'。',
        '墨子与钟馗的技能语义保持分离；当前模型未获得钟馗自身训练支持时，不接管钟馗动作。',
        '','胜率、技能命中率、真实助攻及端到端神经策略收益：尚无足够核实证据。']
    (output/'LEARNING_METRICS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'report':str(output/'LEARNING_METRICS.md'),'batch':report['batch'],'segments':len(matches),'blocked_by':readiness['blocked_by']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,default=ROOT/'.runtime/current-bot-training.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    while not (args.output/'STOP_METRICS').exists():
        try:
            build(args.runtime,args.output);save(args.output/'metrics-worker-status.json',{'status':'updated','checked_unix_s':time.time()})
        except Exception as exc:
            save(args.output/'metrics-worker-status.json',{'status':'error','error':f'{type(exc).__name__}: {exc}','checked_unix_s':time.time()})
            if not args.watch:raise
        if not args.watch:break
        time.sleep(60)

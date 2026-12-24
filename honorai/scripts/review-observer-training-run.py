"""Bind a completed shadow checkpoint to comparable multi-metric evidence."""
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save

def get(data,path):
    for key in path.split('.'):
        if not isinstance(data,dict):return None
        data=data.get(key)
    return data

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--wait-seconds',type=int,default=0);a=p.parse_args()
    if not 0<=a.wait_seconds<=3600:raise ValueError('Bounded wait required')
    deadline=time.monotonic()+a.wait_seconds;path=a.run/'latest-training.json'
    while not path.exists():
        if time.monotonic()>=deadline:raise TimeoutError('Completed report not yet available')
        time.sleep(2)
    report=json.loads(path.read_text('utf-8'))
    if report.get('status')!='trained_shadow_only' or report.get('controls_device') is not False:raise ValueError('Completed shadow report required')
    checkpoint=a.run/'latest-candidate.pt'
    with checkpoint.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    if sha!=report['checkpoint_sha256']:raise ValueError('Completed checkpoint differs from report')
    definitions=[('方向准确率','direction_accuracy',True),('配对方向准确率','paired_previous_direction_comparison.model_accuracy',True),
        ('移动角误差（度）','moving_mean_angle_error_degrees',False),('方向变化识别率','direction_change_response.accuracy',True),
        ('停步识别率','stopped_recall',True),('方向校准误差 ECE','direction_ece_10_bins',False),
        ('条件效果槽位准确率','effect_slot_given_event.accuracy',True),('意图代理准确率','macro_intent_proxy.accuracy',True)]
    comparisons={}
    for part in ('validation','test'):
        before=report['before_training'][part];after=report[part]
        for key in ('samples','direction_labeled_samples'):
            if before.get(key)!=after.get(key):raise ValueError('Evaluation denominator changed: '+part+'.'+key)
        metrics=[]
        for name,key,higher in definitions:
            first,last=get(before,key),get(after,key)
            metrics.append(dict(name=name,key=key,before=first,after=last,delta=last-first if first is not None and last is not None else None,
                improved=(last>first if higher else last<first) if first is not None and last is not None else None,higher_is_better=higher))
        roles=[]
        for role,values in after.get('direction_accuracy_by_role',{}).items():
            old=before.get('direction_accuracy_by_role',{}).get(role,{})
            if values.get('samples')!=old.get('samples'):raise ValueError('Role denominator changed')
            roles.append(dict(role=role,samples=values.get('samples'),before=old.get('accuracy'),after=values.get('accuracy'),
                paired_comparison=after.get('paired_comparison_by_role',{}).get(role)))
        slots=[]
        for slot,values in after.get('skill_transition_proxies',{}).items():
            old=before.get('skill_transition_proxies',{}).get(slot,{})
            slots.append(dict(slot=slot,before=old,after=values))
        comparisons[part]=dict(samples=after.get('samples'),metrics=metrics,roles=roles,skills=slots,
            paired_baseline=after.get('paired_previous_direction_comparison'),unknown_labels_not_imputed=True)
    sealed=ROOT/'runs/web-spectator-20261024-140518/capture';fresh=ROOT/'runs/web-spectator-20261024-134403/capture'
    registry='\n'.join(str(key).lower().replace('\\','/') for key in report.get('match_splits',{}))
    if str(sealed).lower().replace('\\','/') in registry or str(fresh).lower().replace('\\','/') in registry:
        raise ValueError('Reserved professional evaluation group unexpectedly entered training registry')
    result=dict(schema='completed-observer-training-review-v1',run=str(a.run.resolve()),checkpoint_sha256=sha,
        samples=report['samples'],windows=report['windows'],selected_epoch=report.get('selected_epoch'),epochs=report['epochs'],warm_started=report.get('warm_started'),
        architecture=report.get('architecture'),parameters=report.get('parameters'),precision=report.get('precision'),experience_replay=report.get('experience_replay'),
        comparisons=comparisons,all_metrics_are_observation_proxies=True,controls_device=False,controller_promotion_allowed=False,
        newly_sealed_test_scored=False,fresh_professional_validation_used_for_gradients=False,raw_archives_modified=False,
        original_match_identity_disjoint_verified=False,completed_unix_s=report['completed_unix_s'])
    a.output.mkdir(parents=True,exist_ok=False);save(a.output/'review.json',result)
    lines=['# 本轮大网络续训结果','',f'唯一记录 {report["samples"]:,}；训练窗口 {report["windows"]["train"]:,}；选择第 {report.get("selected_epoch")} 轮。',
        f'架构 {report.get("architecture")}，参数 {report.get("parameters"):,}，精度 {report.get("precision")}；warm start：{report.get("warm_started")}。',
        '',f'检查点 SHA256：`{sha}`。','', '同一历史分区的训练前后对照；新职业 test 继续封存，未评分。']
    for part,values in comparisons.items():
        lines+=['',f'## {part} · {values["samples"]:,} 个窗口','','| 指标 | 训练前 | 训练后 |','| --- | ---: | ---: |']
        for metric in values['metrics']:
            fmt=lambda v:'未知' if v is None else f'{v:.6f}'
            lines.append(f'| {metric["name"]} | {fmt(metric["before"])} | {fmt(metric["after"])} |')
    lines+=['','上述指标不是实际按键、技能命中率、胜率或五智能体协同验收。单项退步需保留，训练损失不能代替能力结论。',
        '新职业回放泛化与真实比赛身份独立排重仍需进一步验收；本报告不授予控制器晋升。']
    (a.output/'REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(run=str(a.run),sha256=sha,samples=report['samples'],windows=report['windows'],selected_epoch=report.get('selected_epoch'),warm_started=report.get('warm_started'))))

if __name__=='__main__':main()

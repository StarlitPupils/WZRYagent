"""Publish a compact evidence-based training/control summary without a collector."""
import json,time,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save


def build():
    runtime=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'))
    source=Path(runtime['control']['source']);training=Path(runtime['training']['output'])
    status=json.loads((source/'observer/live-status.json').read_text(encoding='utf-8'))
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    paths=[source,*[Path(h['source']) for h in config.get('demonstration_history_sources',[])]]
    segments=[];seen=set()
    for directory in paths:
        for path in sorted((directory/'observer/matches').glob('*/manifest.json')):
            m=json.loads(path.read_text(encoding='utf-8'));key=(str(directory),m['match_index'])
            if key in seen:continue
            seen.add(key);segments.append({'source':str(directory),'manifest':str(path),'match_id':m.get('observer_match_id'),
                'records':m['records'],'status':m['status'],'close_reason':m.get('close_reason'),
                'first_tick_ms':m['first_tick_ms'],'last_tick_ms':m['last_tick_ms'],
                'winner_verified':m.get('winner_verified',False),'complete_start_to_end':m.get('complete_start_to_end',False)})
    latest=training/'latest-training.json'
    report=json.loads(latest.read_text(encoding='utf-8')) if latest.exists() else None
    data={'checked_unix_s':time.time(),'source':str(source),'training':str(training),'runtime_status':status,
        'segments':segments,'match_group_count':len({s['match_id'] for s in segments}),
        'verified_result_segments':sum(s['winner_verified'] for s in segments),
        'training_report':report,'neural_device_control':False,'ability_improvement_verified':False}
    save(training/'OVERVIEW.json',data)
    lines=['# 钟馗控制与九英雄训练进度','',
        f'当前状态：{status["status"]}；本次采集 {status["frames"]:,} 帧；输入成功回执 {status["input_dispatches"]:,} 次。',
        f'采集状态更新时间距生成报告 {time.time()-status["checked_unix_s"]:.1f} 秒；当前英雄 ID：{status.get("self_hero_ids")}。',
        '',f'保留 {len(segments)} 个比赛记录段，按显式比赛 ID 分 {data["match_group_count"]} 组；已核实结算 {data["verified_result_segments"]} 段。',
        '采集缺口与未核实终局均保留；这些记录段不能直接用来报告胜率。']
    if report:
        lines+=['',f'GPU 模型第 {report["batch"]} 批，参数 {report["parameters"]:,}，训练行数 {report["samples"]:,}。',
                f'技能来源效果事件 {report["observed_attributable_effect_events"]:,} 条；效果监督窗口 {report["effect_training_windows"]:,} 个。',
                '', '| 独立留出分区 | 样本数 | 训练前方向准确率 | 训练后方向准确率 | 上一方向基线 | 训练后角误差 |',
                '| --- | ---: | ---: | ---: | ---: | ---: |']
        fmt=lambda v: f'{v*100:.2f}%' if v is not None else '待核实'
        for part in ('validation','test'):
            after=report[part];before=report['before_training'][part]
            angle=after.get('moving_mean_angle_error_degrees');angle_text=f'{angle:.2f}°' if angle is not None else '待核实'
            lines.append(f'| {part} | {after.get("samples",0):,} | {fmt(before.get("direction_accuracy"))} | {fmt(after.get("direction_accuracy"))} | {fmt(after.get("previous_direction_baseline",{}).get("accuracy"))} | {angle_text} |')
        lines+=['','同一分区覆盖五名敌方和己方其他英雄；阵容更换、记录缺口及尚未证实的效果归因仍影响解释。',
                '上一方向基线只使用紧邻历史可用的样本，样本数与模型总评估不同；这张表不能直接证明模型超过或低于该基线。',
                '上述方向准确率不是胜率；上一方向基线用于检查模型是否学到了超出惯性的信息。',
                '',f'详细训练前后与效果评估：[PROGRESS.md]({(training/"PROGRESS.md").as_posix()})。']
    else:lines+=['','GPU 正在准备历史回放或训练，尚无本轮完成报告。']
    lines+=['','当前钟馗仍由规则与在线模仿策略控制；新 GPU 候选未部署。',
            '',f'当前模型与权重：[模型索引]({(ROOT/"docs/CURRENT_MODEL_LOCATIONS_20261020.md").as_posix()})。']
    (training/'OVERVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'overview':str(training/'OVERVIEW.md'),'trained':report is not None,
        'batch':report.get('batch') if report else None,'match_groups':data['match_group_count']}))


if __name__=='__main__':build()

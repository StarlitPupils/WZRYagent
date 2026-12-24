"""Index current live weights and completed shadow candidates without loading Torch."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save


def file_info(path):
    path=Path(path);raw=path.read_bytes();stat=path.stat()
    return {'path':str(path.resolve()),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
        'modified_unix_s':stat.st_mtime}


def candidate(folder):
    report=folder/'evaluation.json';checkpoint=folder/'candidate.pt'
    if not report.is_file() or not checkpoint.is_file():return None
    value=json.loads(report.read_text(encoding='utf-8'))
    return {**file_info(checkpoint),'evaluation':str(report.resolve()),'schema':value.get('schema'),
        'parameters':value.get('parameters',value.get('model_parameters')),'samples':value.get('samples'),
        'deployment':'shadow_only','controls_device':False,'rejection_reasons':value.get('rejection_reasons'),
        'action_exclusions':value.get('action_exclusions'),'hardware':value.get('hardware')}


def build():
    pointer=ROOT/'.runtime/current-bot-training.json';runtime=json.loads(pointer.read_text(encoding='utf-8'))
    source=Path(runtime['control']['source']);training=Path(runtime['training']['output'])
    config=json.loads((source/'config.json').read_text(encoding='utf-8'));accounts=[]
    spectator=config.get('observation_mode')=='spectator' or config.get('mode')=='spectator_observation'
    if spectator or config.get('mode')=='human_advanced_bot_observation':
        status_path=source/'observer/live-status.json'
        status=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
        models={}
        roles=('clash','jungle','mid','farm','roam')
        keys=[(f'{camp}:{role}',f'camp-{camp}-{role}') for camp in (1,2) for role in roles] if spectator else [(role,role) for role in roles]
        updates=status.get('spectator_learning_updates' if spectator else 'learning_updates') or {}
        for key,filename in keys:
            path=source/'observer'/f'{filename}-latest-model.npz'
            models[key]={**file_info(path),'controls_device':False,
                'observed_samples':updates.get(key,0)} if path.exists() else None
        completed=[candidate(p) for p in sorted(training.glob('batch-*'))]
        completed=[p for p in completed if p is not None]
        if not completed and (training/'latest-candidate.pt').exists() and (training/'latest-training.json').exists():
            seed_report=json.loads((training/'latest-training.json').read_text(encoding='utf-8'))
            completed=[{**file_info(training/'latest-candidate.pt'),'evaluation':str(training/'latest-training.json'),
                'schema':seed_report.get('schema'),'parameters':seed_report.get('parameters'),'samples':seed_report.get('samples'),
                'deployment':'shadow_only','controls_device':False,'seeded_completed_checkpoint':True}]
        controller_weights=source/'observer/latest-control-model.npz'
        return {'schema':'native-current-model-index-v1','checked_unix_s':time.time(),
            'runtime_pointer':str(pointer),'control_source':str(source),'training_output':str(training),
            'accounts':[],'observer_models':models,'shadow_candidates':{'observer_temporal':completed[-1] if completed else None},
            'active_controller_weights':{**file_info(controller_weights),'controls_device':True} if config.get('execute_control') and controller_weights.exists() else None,
            'neural_shadow':runtime.get('neural_shadow'),'learning_metrics':runtime.get('learning_metrics'),
            'neural_adoption':runtime.get('neural_adoption'),'neural_advice_actual_application':status.get('neural_motion_advice'),
            'real_game_win_probability_model_deployed':False,'native_MAPPO_on_policy_training_enabled':False,
            'online_controller':'spectator_read_only' if spectator else ('zhongkui_rules_with_nine_hero_shadow_training' if config.get('execute_control') else 'human_input_only'),
            'observation_mode':'spectator' if spectator else 'player_match','observer_status':status,
            'historical_training_output':runtime['training'].get('previous_output')}
    for binding in config['agents']:
        if not binding.get('enabled'):continue
        role=binding['slot_id'];folder=source/role;status=folder/'live-status.json'
        live=json.loads(status.read_text(encoding='utf-8')) if status.is_file() else {}
        entry={'role':role,'hero':runtime.get('hero_roles',{}).get(role),'hero_id':binding['hero_id'],
            'vm_index':binding['vm_index'],'live_status':live.get('status'),'status_age_s':time.time()-status.stat().st_mtime if status.exists() else None,
            'learning_updates':live.get('learning_updates'),'directory':str(folder.resolve()),
            'in_memory_model_may_be_newer_than_snapshot':True}
        for key,names in [('opponent',('latest-model.npz','opponent-model.npz','initial-opponent-model.npz')),
                ('utility',('latest-utility-model.npz','utility-model.npz','initial-utility-model.npz')),
                ('navigation',('latest-navigation.json','navigation.json','initial-navigation.json'))]:
            files=[folder/name for name in names if (folder/name).is_file()]
            entry[key]=file_info(max(files,key=lambda p:p.stat().st_mtime)) if files else None
        entry['opponent']['controls_device']=True
        entry['utility']['controls_device']=True
        entry['navigation']['artifact_kind']='observed_navigation_graph_not_neural_weights'
        entry['startup_seeds']={key:str((ROOT/binding[key]).resolve()) for key in ('model','utility_model','navigation_graph') if binding.get(key)}
        accounts.append(entry)
    shadows={}
    for name,pattern in [('feedforward32','candidate'),('feedforward128','feature-comparison/rich-*'),
            ('recurrent_gru','recurrent-candidate'),('cooperative_ctde','cooperative-candidate')]:
        choices=[]
        for batch in sorted(training.glob('batch-*')):
            folders=sorted(batch.glob(pattern))
            for folder in folders:
                value=candidate(folder)
                if value is not None:choices.append(value)
        shadows[name]=choices[-1] if choices else None
    fallback=runtime['training'].get('latest_cooperative_candidate')
    if fallback and Path(fallback).is_file():shadows['prior_curated_cooperative']=candidate(Path(fallback).parent)
    return {'schema':'native-current-model-index-v1','checked_unix_s':time.time(),
        'runtime_pointer':str(pointer),'control_source':str(source),'training_output':str(training),
        'accounts':accounts,'shadow_candidates':shadows,'real_game_win_probability_model_deployed':False,
        'native_MAPPO_on_policy_training_enabled':False,'online_controller':'rules_with_account_specific_opponent_and_utility_models',
        'index_is_snapshot_refresh_command':'E:/miniconda/python.exe D:/honorAI/scripts/index-native-models.py'}


def main():
    index=build();save(ROOT/'.runtime/current-models.json',index)
    if index['online_controller'] in ('human_input_only','zhongkui_rules_with_nine_hero_shadow_training','spectator_read_only'):
        control=index['online_controller']=='zhongkui_rules_with_nine_hero_shadow_training'
        spectator=index['online_controller']=='spectator_read_only'
        lines=['# 当前模型位置索引','',
            ('当前实例 1 钟馗由规则与在线模仿策略局内控制；已配置门槛保护的有限敌方移动神经辅助。是否通过门槛及实际应用次数见运行状态；未接管技能或完整自身策略。'
             if index.get('neural_adoption',{}).get('enabled') else '当前实例 1 钟馗由规则与在线模仿策略局内控制；GPU 九英雄观察候选仍为旁路。') if control else ('当前为游戏内实时观战，只读记录双方十人并学习。所有模型均不发送操作；尚待真实观战验证数据覆盖范围。' if spectator else '当前为实例 1 手动操作、只读观察训练。所有模型均不发送操作。'),
            '',f'采集目录：`{index["control_source"]}`。',f'GPU 训练目录：`{index["training_output"]}`。',
            '',f'当前状态：`{index["observer_status"].get("status")}`；角色学习样本：`{index["observer_status"].get("spectator_learning_updates" if spectator else "learning_updates")}`。',
            '',('双方十个位置的在线模仿快照：' if spectator else '五位置在线模仿快照：')]
        for role,value in index['observer_models'].items():
            lines.append(f'- {role}：'+(f'[{Path(value["path"]).name}]({Path(value["path"]).as_posix()})；观察样本 {value["observed_samples"]}。' if value else '等待首个模型快照。'))
        controller=index.get('active_controller_weights')
        if controller:lines+=['',f'当前钟馗控制器在线模仿快照：[latest-control-model.npz]({Path(controller["path"]).as_posix()})；内存权重可能更新。']
        model=index['shadow_candidates']['observer_temporal']
        lines+=['','新增 GPU 网络包含十玩家上下文注意力、角色和英雄嵌入、GRU、历史运动、移动方向、技能效果和宏意图头。',
            '冷却变化是事件代理，不能解释成已确认命中；基本攻击与回城不通过冷却不变生成负标签。回城等事件另存 utility-events。',
            '',('最新完成候选：['+model['path']+']('+Path(model['path']).as_posix()+')。') if model else '尚无完成的高级人机 GPU 候选，等待合格观察样本。',
            '',f'旧训练与权重保留在：`{index.get("historical_training_output")}`。',
            '','此前五账号模型位置表：[切换前索引](CURRENT_MODEL_LOCATIONS_PRE_OBSERVATION_20261020.md)。',
            '',('详细流程：[实时观战观察训练](SPECTATOR_OBSERVATION_20261021.md)。' if spectator else '详细流程：[单账号观察训练](ADVANCED_HUMAN_OBSERVATION_20261020.md)。')]
        progress=Path(index['training_output'])/'PROGRESS.md'
        lines+=['',f'训练前后报告：[PROGRESS.md]({progress.as_posix()})。']
        if index.get('learning_metrics'):
            metrics=Path(index['learning_metrics']['output'])/'LEARNING_METRICS.md'
            lines+=['',f'多维学习指标：[LEARNING_METRICS.md]({metrics.as_posix()})；只读神经网络预测不发操作。']
        (ROOT/'docs/CURRENT_MODEL_LOCATIONS_20261020.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(json.dumps({'index':str(ROOT/'.runtime/current-models.json'),'mode':'spectator' if spectator else 'human_observation','completed_gpu_candidate':model is not None}))
        return
    lines=['# 当前模型位置索引','',f'索引生成：{datetime.now().astimezone().isoformat(timespec="seconds")}。',
        '','当前账号操作由规则策略、各账号对手模仿模型和辅助动作模型共同决定。GPU 神经网络候选尚未部署控制。内存中的在线权重会继续更新，磁盘快照可能稍早；模型训练完成批次也会继续增加。',
        '',f'运行入口：[current-bot-training.json]({index["runtime_pointer"].replace(chr(92),"/")})；机器可读模型索引：[current-models.json]({(ROOT/".runtime/current-models.json").as_posix()})。',
        '','## 当前账号权重','', '| 位置 / 英雄 / 实例 | 对手方向与宏意图模仿权重 | 恢复、回城、召唤师技能事件模型 |', '| --- | --- | --- |']
    for account in index['accounts']:
        link=lambda key:f'[{Path(account[key]["path"]).name}]({account[key]["path"].replace(chr(92),"/")})'
        lines.append(f'| {account["role"]} / {account["hero"]} / {account["vm_index"]} | {link("opponent")} | {link("utility")} |')
    lines+=['','五账号各有自己的在线权重。对手模仿模型采用带有效位的 128 维状态、17 类方向和宏意图分类；辅助动作模型分别记录恢复、回城和召唤师技能事件代理。它们学习可观测状态变化，不代表完整恢复了对方真实操作。',
        '','各账号目录还含 `initial-opponent-model.npz`、`initial-utility-model.npz` 启动快照，`latest-navigation.json` 导航图，以及奖励、操作与原始四通道记录。停止时另写 `opponent-model.npz`、`utility-model.npz`、`navigation.json`。导航图不属于神经网络权重。',
        '','## 最新完成的 GPU 候选','', '| 模型 | 参数量 | 权重 | 评估报告 |', '| --- | ---: | --- | --- |']
    titles={'feedforward32':'32 维前馈 Actor / Value','feedforward128':'128 维前馈 Actor / Value','recurrent_gru':'GRU 时序 Actor / Value + 打野交战头','cooperative_ctde':'五角色共享 GRU Actor + 集中式 Critic','prior_curated_cooperative':'此前隔离 151 条错误目标标签的联合基线'}
    for key,model in index['shadow_candidates'].items():
        if model is None:continue
        path=model['path'].replace('\\','/');evaluation=model['evaluation'].replace('\\','/')
        lines.append(f'| {titles[key]} | {model["parameters"]:,} | [candidate.pt]({path}) | [evaluation.json]({evaluation}) |')
    lines+=['','这些候选均为旁路。共享网络的角色适配和独立循环记忆不等于每个账号分别保存一个大型神经网络文件。参数数量取自对应已完成报告。最新只表示训练顺序靠后，不能当作实战最优。',
        '','集中式 Critic 的输出是奖惩价值，不是已校准胜率。`hok_ai/win_probability.py` 有胜率建模代码，但当前原生局内链路没有部署经独立真实对局校准的胜率模型；`hok_ai/models.py` 的通用模拟训练网络也不属于当前原生设备控制权重。',
        '','结构代码：`hok_ai/bot_learning.py`（在线模仿）、`hok_ai/bot_utility.py`（辅助动作）、`hok_ai/bot_reward_training.py`（前馈）、`hok_ai/bot_recurrent_candidate.py`（时序）、`hok_ai/bot_cooperative.py` 与 `hok_ai/bot_team_training.py`（协同）。',
        '', '## 刷新索引','', '```powershell','& E:\\miniconda\\python.exe D:\\honorAI\\scripts\\index-native-models.py','```',
        '','仅扫描模型元数据和权重哈希，不加载 PyTorch、不连接采集器、不发游戏输入，不复制或移动权重。']
    (ROOT/'docs/CURRENT_MODEL_LOCATIONS_20261020.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'index':str(ROOT/'.runtime/current-models.json'),'document':str(ROOT/'docs/CURRENT_MODEL_LOCATIONS_20261020.md'),
        'accounts':len(index['accounts']),'shadow_models':sum(v is not None for v in index['shadow_candidates'].values())},ensure_ascii=False))

if __name__=='__main__':main()

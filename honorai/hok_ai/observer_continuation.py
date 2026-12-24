"""Keep the original held-out group when recovering an interrupted capture."""
import json
from pathlib import Path


def continuation_partition(root,previous_source):
    root=Path(root).resolve();previous=Path(previous_source).resolve()
    if not previous.is_relative_to(root/'runs'):raise ValueError('Workspace continuation required')
    config=json.loads((previous/'config.json').read_text(encoding='utf-8'))
    summary=json.loads((previous/'summary.json').read_text(encoding='utf-8'))
    record=config.get('spectator_partition_reservation') or {}
    if (config.get('observation_mode')!='spectator' or config.get('execute_control') is not False or
            summary.get('execute') is not False or record.get('partition') not in ('train','validation','test') or
            record.get('group')!=config.get('spectator_training_group')):
        raise ValueError('Verified stopped spectator continuation required')
    registry=json.loads((root/'.runtime/spectator-partitions.json').read_text(encoding='utf-8'))
    if registry['captures'].get(record['group'],{}).get('partition')!=record['partition']:
        raise ValueError('Original reserved partition differs')
    return {**record,'continuation_of_source':str(previous),'new_original_match_independence_claimed':False}

"""Reserve a whole future capture session before its first observation exists."""
import json
from pathlib import Path
import time
from .atomic_json import save


def reserve_capture(root,source):
    root=Path(root).resolve();source=Path(source).resolve()
    if not source.is_relative_to(root/'runs') or source.exists():
        raise ValueError('Partition reservation requires a new workspace capture')
    path=root/'.runtime/spectator-partitions.json'
    state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {
        'schema':'native-prospective-spectator-partitions-v1','captures':{}}
    if state.get('schema')!='native-prospective-spectator-partitions-v1':raise ValueError('Unknown partition registry')
    key=str(source)
    if key in state['captures']:raise ValueError('Capture partition already reserved')
    # Historical groups have already trained. Reserve two future sessions for
    # evaluation first, then continue a 3/1/1 train/validation/test cycle.
    n=len(state['captures']);partition=('validation','test')[n] if n<2 else ('train','train','validation','test','train')[(n-2)%5]
    priority=state.get('priority_reservations',[])
    if not isinstance(priority,list):raise ValueError('Invalid priority partition queue')
    request=priority[0] if priority else None
    if request:
        if (not isinstance(request,dict) or request.get('partition') not in ('validation','test') or
                not isinstance(request.get('purpose'),str) or not request['purpose']):
            raise ValueError('Priority reservations may only preserve future evaluation data')
        partition=request['partition']
    record=dict(group=key,partition=partition,reserved_unix_s=time.time(),
        reserved_before_capture_creation=True,original_replay_identity_disjoint_verified=False)
    if request:
        record['priority_request']=request
        state['priority_reservations']=priority[1:]
    state['captures'][key]=record;path.parent.mkdir(parents=True,exist_ok=True);save(path,state)
    return record

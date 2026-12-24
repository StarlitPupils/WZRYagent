"""Conservative readiness checks; unavailable metadata never stops acquisition."""
import json
from pathlib import Path


def optimizer_intake(config):
    """A reserved holdout capture may add evaluation evidence, never trigger SGD."""
    reservation=config.get('spectator_partition_reservation')
    if reservation is None:return True  # Legacy training sources retain their splits.
    if (not isinstance(reservation,dict) or reservation.get('partition') not in ('train','validation','test') or
            not config.get('spectator_training_group') or
            reservation.get('group')!=config.get('spectator_training_group')):
        raise ValueError('Invalid reserved capture partition; optimizer intake blocked')
    return reservation['partition']=='train'


def ready_segments(source):
    agent=Path(source)/'observer';selected=[];pending=[]
    def read(path):
        try:return json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError):return None
    for path in sorted((agent/'matches').glob('*/manifest.json')):
        m=read(path)
        if (not isinstance(m,dict) or type(m.get('match_index')) is not int or m['match_index']<1 or
                m.get('status') not in ('open','closed')):
            pending.append(dict(path=str(path),reason='manifest_temporarily_unavailable_or_invalid'));continue
        if m['status']!='closed':continue
        first,last=m.get('first_tick_ms'),m.get('last_tick_ms')
        if type(first) is not int or type(last) is not int:
            pending.append(dict(path=str(path),reason='closed_manifest_clock_unknown'));continue
        if last-first<=420000:continue
        reports=[read(p) for p in agent.glob(f"consistency-audits/match-{m['match_index']:06d}-check-*/report.json")]
        if len(reports)==3 and all(isinstance(r,dict) and r.get('status')=='passed' for r in reports):selected.append((path,m))
    return selected,pending

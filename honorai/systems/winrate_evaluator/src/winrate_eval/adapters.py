"""Optional native-frame envelope adapter; does not read devices or infer metrics."""
from .contracts import SCHEMA

def native_snapshot(frame,*,match_id,source_id,patch_version,observed_at_ms,signals=None,observations=None,quality_issues=None):
    clock=frame.get('match_clock') or {};session=frame.get('session_id');clock_source=clock.get('source_identity')
    if type(session) is not int or session<=0 or type(clock_source) is not int or clock_source<=0:
        raise ValueError('Known session and match-clock source required; no lobby match is invented')
    tick=clock.get('logic_tick_ms')
    if type(tick) is not int or tick<0:raise ValueError('Known match clock required')
    if not isinstance(match_id,str) or not match_id.strip():raise ValueError('Explicit match/recording id required; pointers are not match ids')
    return dict(schema=SCHEMA,match_id=match_id,source_id=source_id,sequence=frame['sequence'],
        game_time_ms=tick,observed_at_ms=observed_at_ms,phase='paused' if clock.get('paused') else 'playing',
        patch_version=patch_version,origin='live',signals={} if signals is None else signals,
        observations={} if observations is None else observations,quality_issues=[] if quality_issues is None else quality_issues)


"""Bounded scalar-only measurements of capture cadence, separate from game ticks."""
from collections import deque
import math


def capture_hz(config):
    spectator=config.get('observation_mode')=='spectator'
    value=config.get('capture_hz',config.get('decision_hz',3)) if spectator else config.get('decision_hz',3)
    maximum=80 if spectator else 30
    if type(value) not in (int,float) or not math.isfinite(value) or not 1<=value<=maximum:
        raise ValueError(f'Capture frequency must be finite and between 1 and {maximum} Hz')
    return float(value)


class CaptureCadence:
    def __init__(self,target_hz,maximum=256):
        self.target=target_hz;self.rows=deque(maxlen=maximum)

    def observe(self,frame,started_ns,finished_ns):
        request=frame.get('bundle_request_start_perf_ns',started_ns)
        clock=frame.get('match_clock') or {}
        scope=(frame.get('session_id'),clock.get('source_identity')) if clock else None
        self.rows.append((request,max(0,(finished_ns-started_ns)/1e6),scope,clock.get('logic_tick_ms')))

    def report(self):
        rows=list(self.rows);span=(rows[-1][0]-rows[0][0])/1e9 if len(rows)>1 else 0
        intervals=[(b[0]-a[0])/1e6 for a,b in zip(rows,rows[1:]) if b[0]>a[0]]
        comparable=[(a,b) for a,b in zip(rows,rows[1:]) if a[2] is not None and a[2]==b[2] and a[3] is not None and b[3]>=a[3]]
        advances=sum(b[3]>a[3] for a,b in comparable);duplicates=sum(b[3]==a[3] for a,b in comparable)
        quantile=lambda values,p:sorted(values)[math.ceil(p*len(values))-1] if values else None
        return {'schema':'native-capture-cadence-v1','target_hz':self.target,'window_frames':len(rows),
            'window_host_seconds':span,'actual_capture_hz':(len(rows)-1)/span if span>0 else None,
            'request_interval_p50_ms':quantile(intervals,.5),'request_interval_p95_ms':quantile(intervals,.95),
            'work_before_status_p95_ms':quantile([r[1] for r in rows],.95),
            'advancing_logic_intervals':advances,'repeated_logic_intervals':duplicates,
            'observed_logic_advances_per_host_second':advances/span if span>0 else None,
            'capture_frames_are_not_unique_logic_ticks':True,'hard_realtime_guarantee':False}

"""Capture-to-input-start budget, with completion timing retained separately."""
import math
from collections import defaultdict,deque

TARGET_MS=150.


def measured(frame,label,dispatch,*,bundle_ready_ns,decision_start_ns,dispatch_end_ns,record_ms=None):
    start=frame.get('bundle_request_start_perf_ns');received=frame.get('host_receive_perf_ns')
    injection=dispatch.get('host_start_ns');ack=dispatch.get('host_end_ns')
    ack_known=dispatch.get('executed') is True and type(ack) is int and type(injection) is int and ack>=injection
    delta=lambda a,b:(a-b)/1e6 if type(a) is int and type(b) is int and a>=b else None
    duration=label.get('duration_ms',0) if label and label.get('operation') in ('HOLD','DRAG') else 0
    notified=dispatch.get('input_start_ack_host_ns');sent=dispatch.get('host_input_command_sent_ns')
    start_known=(dispatch.get('executed') is True and type(notified) is int and type(injection) is int and
        type(ack) is int and injection<=notified<=ack and
        dispatch.get('input_start_observation')=='guest_pre_input_command_notification')
    result={'schema':'native-host-pipeline-latency-v2','target_ms':TARGET_MS,
        'target_endpoint':'guest_pre_input_command_boundary_notification_received',
        'request_to_input_start_upper_bound_ms':delta(notified,start) if start_known else None,
        'receive_to_input_start_upper_bound_ms':delta(notified,received) if start_known else None,
        'request_to_command_sent_ms':delta(sent,start) if start_known else None,
        'command_sent_to_start_notification_ms':delta(notified,sent) if start_known else None,
        'input_command_start_observed':start_known,'actual_motion_event_start_verified':False,
        'capture_request_to_bundle_ms':delta(bundle_ready_ns,start),'bundle_to_decision_ms':delta(decision_start_ns,bundle_ready_ns),
        'decision_and_dispatch_ms':delta(dispatch_end_ns,decision_start_ns),
        'decision_before_input_ms':delta(injection,decision_start_ns) if ack_known else None,
        'input_to_ack_ms':delta(ack,injection) if ack_known else None,
        'request_to_ack_ms':delta(ack,start) if ack_known else None,
        'receive_to_ack_ms':delta(ack,received) if ack_known else None,
        'configured_gesture_ms':duration,'gesture_duration_included_in_start_target':False,
        'irreducible_configured_gesture_exceeds_target':duration>=TARGET_MS,
        'recording_after_input_ms':record_ms,'executed':dispatch.get('executed') is True,
        'operation':label.get('operation') if label else None,
        'ack_means_android_command_returned':True,'game_effect_completion_ms':None,'game_effect_latency_verified':False,
        'guest_capture_start_to_host_one_way_ms':None,'all_instances_target_verified':False}
    total=result['request_to_ack_ms']
    result['under_150ms_to_ack']=total<TARGET_MS if total is not None else None
    begin=result['request_to_input_start_upper_bound_ms']
    result['under_150ms_to_input_start']=begin<TARGET_MS if begin is not None else None
    result['request_to_ack_minus_configured_gesture_ms']=max(0,total-duration) if total is not None else None
    return result


class LatencyWindow:
    def __init__(self,maximum=2048):self.rows=deque(maxlen=maximum)
    def observe(self,row):self.rows.append(row)
    def report(self):
        groups=defaultdict(list)
        for row in self.rows:groups[row.get('operation') or 'UNSPECIFIED'].append(row)
        result={}
        starts={}
        for name,rows in groups.items():
            values=sorted(r['request_to_ack_ms'] for r in rows if r.get('request_to_ack_ms') is not None)
            result[name]={'samples':len(values),'p50_ms':values[math.ceil(.5*len(values))-1] if values else None,
                'p95_ms':values[math.ceil(.95*len(values))-1] if values else None,'max_ms':max(values) if values else None,
                'breaches':sum(v>=TARGET_MS for v in values),
                'gesture_minimum_exceeds_target':sum(r.get('irreducible_configured_gesture_exceeds_target',False) for r in rows)}
            values=sorted(r['request_to_input_start_upper_bound_ms'] for r in rows if r.get('request_to_input_start_upper_bound_ms') is not None)
            starts[name]={'samples':len(values),'unknown_start_samples':sum(r.get('request_to_input_start_upper_bound_ms') is None for r in rows),
                'p50_ms':values[math.ceil(.5*len(values))-1] if values else None,
                'p95_ms':values[math.ceil(.95*len(values))-1] if values else None,
                'max_ms':max(values) if values else None,'breaches':sum(v>=TARGET_MS for v in values)}
        return {'target_ms':TARGET_MS,'population':'latest_2048_frames_including_noops_separately',
            'target_endpoint':'guest_pre_input_command_boundary_notification_received',
            'by_input_start':starts,'by_operation':result,'by_operation_endpoint':'command_completion_ack',
            'game_effect_latency_verified':False,'actual_motion_event_start_verified':False,'hard_realtime_guarantee':False}

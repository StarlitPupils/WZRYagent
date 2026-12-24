"""Explicit user-authorized bounded neural movement trial, with synchronous IPC."""
import json,math,re,socket,struct,time
from collections import Counter
from .bot_observation import actors,active,identity
from .live_motion_inputs import LiveMotionInputs,payload_digest
from .motion_protocol import PackedInput,encode_request

SCHEMA='five-neural-movement-trial-v1'
MAX_PACKET=256*1024

def exact(sock,n):
    out=bytearray()
    while len(out)<n:
        part=sock.recv(n-len(out))
        if not part:raise ConnectionError('Inference connection closed')
        out.extend(part)
    return bytes(out)

def exchange(port,request,timeout=.04):
    began=time.perf_counter();raw=encode_request(request)
    if len(raw)>MAX_PACKET:raise ValueError('Inference request exceeds bound')
    with socket.create_connection(('127.0.0.1',port),timeout=timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);sock.settimeout(max(.001,timeout-(time.perf_counter()-began)))
        sock.sendall(struct.pack('<I',len(raw))+raw)
        sock.settimeout(max(.001,timeout-(time.perf_counter()-began)));size=struct.unpack('<I',exact(sock,4))[0]
        if not 1<=size<=8192:raise ValueError('Inference reply exceeds bound')
        sock.settimeout(max(.001,timeout-(time.perf_counter()-began)));reply=json.loads(exact(sock,size))
    if not isinstance(reply,dict):raise ValueError('Inference reply must be an object')
    if time.perf_counter()-began>timeout:raise TimeoutError('Inference budget expired')
    return reply

def validate_trial(settings):
    if settings.get('schema')!=SCHEMA or settings.get('enabled') is not True or settings.get('authorized_by_user') is not True:
        raise ValueError('Explicit neural movement trial authorization required')
    if settings.get('scope')!='bounded_enemy_motion_movement_only' or settings.get('maximum_correction_degrees')!=10 or settings.get('minimum_confidence')!=.8:
        raise ValueError('Neural movement trial bounds changed')
    if type(settings.get('port')) is not int or not 1024<=settings['port']<=65535 or not isinstance(settings.get('run_id'),str) or not settings['run_id']:
        raise ValueError('Invalid local inference binding')
    if not re.fullmatch('[0-9a-f]{64}',settings.get('checkpoint_sha256','')):raise ValueError('Pinned model digest required')
    if settings.get('offline_promotion_gate_passed') is not False:raise ValueError('Experimental trial must retain the failed offline gate')

class LiveMotionAdvice:
    # Navigation continues to select its waypoint. This bounded local heading
    # correction is applied only while the segment points toward the enemy.
    supports_navigation_steering=True
    def __init__(self,settings,binding):
        validate_trial(settings);self.settings=settings;self.binding=binding;self.inputs=LiveMotionInputs(binding)
        self.previous={};self.speeds={};self.last={'status':'not_evaluated','applied':False};self.requests=0;self.applied=0
        self.decisions=Counter();self.last_control_step=None
    def record_control_result(self,action,result):
        advice=action.get('neural_motion_advice') or {}
        reason=advice.get('status') or 'controller_'+str(action.get('reason') or action.get('action') or 'unknown')
        self.decisions[reason]+=1
        self.last_control_step=dict(source_sequence=action.get('source_sequence'),operation=action.get('operation'),
            reason=reason,model_correction_proposed=advice.get('applied') is True,
            model_correction_dispatched=advice.get('corrected_movement_dispatched') is True,
            input_executed=result.get('executed') is True)
    def reset(self):self.inputs.reset();self.previous.clear();self.speeds={}
    def update(self,frame,focus=None):
        old_scope=self.inputs.scope;self.inputs.update(frame,focus);tick=self.inputs.tick;self.speeds={}
        if old_scope!=self.inputs.scope:self.previous.clear()
        following={}
        if tick is None:self.previous.clear();return
        for actor in actors(frame):
            if actor.get('kind')!='heroes' or not active(actor):continue
            key=identity(actor);xyz=actor['position_raw'];old=self.previous.get(key)
            if old and 0<tick-old[0]<=500:
                speed=math.hypot(xyz[0]-old[1][0],xyz[2]-old[1][2])*1000/(tick-old[0])
                if math.isfinite(speed) and 0<speed<=25000:self.speeds[key]=speed
            following[key]=(tick,tuple(xyz))
        self.previous=following
    def adjust(self,frame,own,target,dx,dz,towers):
        def reject(reason,**values):
            self.last=dict(status=reason,applied=False,experimental_user_authorized=True,**values);return dx,dz,self.last
        tick=(frame.get('match_clock') or {}).get('logic_tick_ms');scope=[frame.get('session_id'),(frame.get('match_clock') or {}).get('source_identity')]
        if (self.inputs.frame is None or frame['sequence']!=self.inputs.frame['sequence'] or self.inputs.scope!=tuple(scope) or
            type(tick) is not int or (frame.get('match_clock') or {}).get('paused')):return reject('current_frame_not_prepared')
        age=(time.monotonic_ns()-frame['host_receive_perf_ns'])/1e6
        if not 0<=age<=100:return reject('observation_stale',frame_age_ms=age)
        if not active(own) or not active(target) or target.get('kind')!='heroes' or target.get('camp')!=3-own.get('camp',0):return reject('not_active_enemy_hero')
        separation=math.hypot(target['position_raw'][0]-own['position_raw'][0],target['position_raw'][2]-own['position_raw'][2]);length=math.hypot(dx,dz)
        if not 1500<=separation<=10000 or length<1e-6:return reject('outside_movement_band')
        tx=target['position_raw'][0]-own['position_raw'][0];tz=target['position_raw'][2]-own['position_raw'][2]
        if (dx*tx+dz*tz)/(length*separation)<.75:return reject('navigation_or_heading_not_toward_enemy')
        speed=self.speeds.get(identity(target))
        if not speed:return reject('velocity_unknown')
        try:
            payload=self.inputs.query(target,packed=True)
            if payload is None:return reject('contiguous_history_unavailable')
            payload=payload if isinstance(payload,PackedInput) else PackedInput.pack(payload)
        except (ValueError,TypeError):return reject('invalid_model_input')
        request=dict(schema=SCHEMA,run_id=self.settings['run_id'],slot=self.binding['slot_id'],checkpoint_sha256=self.settings['checkpoint_sha256'],
            scope=scope,source_sequence=frame['sequence'],actor_identity=list(identity(target)),from_tick_ms=tick,target_tick_ms=tick+132,
            deadline_perf_ns=time.perf_counter_ns()+40_000_000,payload=payload,payload_sha256=payload_digest(payload),payload_encoding=payload.encoding)
        self.requests+=1;began=time.perf_counter_ns()
        try:reply=exchange(self.settings['port'],request)
        except (OSError,ValueError,TypeError,KeyError):return reject('inference_unavailable_or_timeout')
        if reply.get('status')!='predicted':return reject('inference_rejected',server_status=reply.get('status'),server_reason=reply.get('reason'))
        for key in ('run_id','slot','checkpoint_sha256','scope','source_sequence','actor_identity','from_tick_ms','target_tick_ms','payload_sha256'):
            if reply.get(key)!=request[key]:return reject('inference_identity_mismatch')
        probability=reply.get('direction_confidence');direction=reply.get('direction_class')
        if type(probability) not in (int,float) or not math.isfinite(probability) or not .8<=probability<=1:return reject('confidence_below_0_80',
            confidence=probability if type(probability) in (int,float) and math.isfinite(probability) else None)
        if type(direction) is not int or not 0<=direction<16:return reject('predicted_stop_or_unknown')
        sign=1 if target['camp']==1 else -1;vx=sign*math.cos(direction*math.tau/16);vz=sign*math.sin(direction*math.tau/16)
        lead=min(600.,speed*.132);ax=dx+lead*vx*length/separation;az=dz+lead*vz*length/separation
        size=math.hypot(ax,az)
        if size<1e-6:return reject('zero_corrected_vector')
        angle=math.degrees(math.acos(max(-1.,min(1.,(ax*dx+az*dz)/(size*length)))))
        if angle>10:return reject('correction_exceeds_10_degrees')
        if angle<.01:return reject('no_material_direction_change')
        xyz=target['position_raw'];predicted=[xyz[0]+lead*vx,xyz[1],xyz[2]+lead*vz]
        if towers.contains(predicted) or not towers.segment_safe(own['position_raw'],predicted):return reject('tower_guard_rejected')
        if (time.monotonic_ns()-frame['host_receive_perf_ns'])/1e6>140:return reject('decision_budget_expired')
        self.applied+=1;self.last=dict(status='experimental_bounded_neural_move',applied=True,experimental_user_authorized=True,
            checkpoint_sha256=request['checkpoint_sha256'],target_identity=request['actor_identity'],source_sequence=frame['sequence'],
            confidence=probability,direction_class=direction,forecast_horizon_ms=132,payload_sha256=request['payload_sha256'],
            payload_encoding=payload.encoding,
            original_world_vector=[dx,dz],corrected_world_vector=[ax,az],correction_degrees=angle,lead_raw=lead,
            inference_ms=reply.get('inference_ms'),request_to_reply_ms=(time.perf_counter_ns()-began)/1e6,
            offline_promotion_gate_passed=False,controlled_outcome_verified=False,skills_or_target_selection_changed=False)
        return ax,az,self.last

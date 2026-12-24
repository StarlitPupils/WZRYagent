from copy import deepcopy
import json,math,socket,struct,threading,time,unittest
from unittest.mock import Mock,patch
import numpy as np
from test_bot_match import frame,ROOT
from hok_ai.bot_observation import identity
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_policy import BotPolicy
from hok_ai.bot_match import neural_dispatch_evidence
from hok_ai.live_motion_inputs import LiveMotionInputs,window_payload,payload_digest
from hok_ai.live_motion_advice import LiveMotionAdvice,SCHEMA,exchange,validate_trial
from hok_ai.live_motion_server import answer,handle,validate_request,Batcher

def settings():
    return dict(schema=SCHEMA,enabled=True,authorized_by_user=True,scope='bounded_enemy_motion_movement_only',
        maximum_correction_degrees=10,minimum_confidence=.8,port=18891,run_id='test-trial',checkpoint_sha256='a'*64,
        offline_promotion_gate_passed=False)

def history():
    binding=dict(slot_id='clash',role_id=0,hero_id=166);advice=LiveMotionAdvice(settings(),binding)
    for i in range(18):
        f=frame(100+i*132);target=f['entities'][1];target['position_raw']=[7000,0,i*100]
        advice.update(f,dict(status='identified_proxy',actor_identity=list(identity(target))))
    return advice,f

class LiveInputTests(unittest.TestCase):
    def test_live_window_is_identical_to_canonical_training_and_has_no_future_label(self):
        from hok_ai.neural_shadow import prepare_forecast_rows
        from hok_ai.bot_observer_training import tensor_batch
        advice,f=history();inputs=advice.inputs;target=f['entities'][1];payload=inputs.query(target)
        self.assertIsNotNone(payload)
        group=[r for r in inputs.rows if tuple(r['actor_identity'])==identity(target)][-15:]
        from hok_ai.bot_observer import player_context
        from hok_ai.bot_rich_features import rich_features
        players,mask=player_context(f,target)
        query={**group[-1], 'features':rich_features(f,target).tolist(),'players':players,'player_mask':mask,
            'from_tick_ms':inputs.tick,'to_tick_ms':inputs.tick+132,'direction_proxy':None,'macro_proxy':None,
            'skill_transition_labels':[0]*7,'skill_transition_known':[False]*7}
        rows,ix=prepare_forecast_rows([group+[query]],list(inputs.events));batch=tensor_batch(rows,ix,[0],'cpu')
        for key,tensor in zip(('features','roles','players','player_mask'),batch[:4]):
            expected=tensor[0].numpy();np.testing.assert_array_equal(np.asarray(payload[key],dtype=expected.dtype),expected)
        self.assertIsNone(rows[-1]['direction_proxy']);self.assertFalse(rows[-1]['effect_history_uses_future_observations'])
    def test_identity_gap_pause_and_role_change_require_a_new_history(self):
        for change in ('identity','gap','pause','scope','role'):
            advice,f=history();target=f['entities'][1];self.assertIsNotNone(advice.inputs.query(target))
            f=deepcopy(f);f['match_clock']['logic_tick_ms']+=132;f['sequence']+=1
            if change=='identity':f['entities'][1]['managed_core_sequence']+=1
            if change=='gap':f['match_clock']['logic_tick_ms']+=1600
            if change=='pause':f['match_clock']['paused']=True
            if change=='scope':f['session_id']+=1
            advice.inputs.update(f,{})
            self.assertIsNone(advice.inputs.query(f['entities'][1]),change)

class InferenceProtocolTests(unittest.TestCase):
    def test_nonobject_reply_is_rejected_as_a_protocol_error(self):
        with socket.socket() as server:
            server.bind(('127.0.0.1',0));server.listen()
            def serve():
                sock,_=server.accept()
                with sock:
                    from hok_ai.live_motion_advice import exact
                    size=struct.unpack('<I',exact(sock,4))[0];exact(sock,size)
                    sock.sendall(struct.pack('<I',2)+b'[]')
            thread=threading.Thread(target=serve);thread.start()
            try:
                with self.assertRaisesRegex(ValueError,'object'):exchange(server.getsockname()[1],{})
            finally:thread.join(1)
    def test_shared_batcher_returns_each_request_own_prediction(self):
        from concurrent.futures import ThreadPoolExecutor
        barrier=threading.Barrier(5);sizes=[]
        def predict(payloads):
            sizes.append(len(payloads));return [(p,.9) for p in payloads]
        batcher=Batcher(predict)
        try:
            def call(i):barrier.wait(timeout=1);return batcher(i)
            with ThreadPoolExecutor(5) as pool:result=list(pool.map(call,range(5)))
            self.assertEqual(result,[(i,.9) for i in range(5)]);self.assertEqual(sum(sizes),5)
        finally:batcher.close()
    def test_gpu_worker_warmup_failure_prevents_ready_service(self):
        def fail():raise ValueError('CUDA initialization failed')
        with self.assertRaisesRegex(RuntimeError,'CUDA initialization'):Batcher(lambda values:values,warmup=fail)
    def request(self):
        advice,f=history();payload=advice.inputs.query(f['entities'][1]);cfg=settings()
        request=dict(schema=SCHEMA,run_id=cfg['run_id'],slot='clash',checkpoint_sha256=cfg['checkpoint_sha256'],
            scope=[1,99],source_sequence=f['sequence'],actor_identity=list(identity(f['entities'][1])),
            from_tick_ms=f['match_clock']['logic_tick_ms'],target_tick_ms=f['match_clock']['logic_tick_ms']+132,
            payload=payload,payload_sha256=payload_digest(payload),deadline_perf_ns=time.perf_counter_ns()+40_000_000)
        return request,cfg
    def test_tcp_roundtrip_echoes_exact_frame_and_payload(self):
        request,cfg=self.request()
        with socket.socket() as server:
            server.bind(('127.0.0.1',0));server.listen();errors=[]
            def serve():
                try:
                    sock,_=server.accept()
                    with sock:handle(sock,cfg,{'clash'},{(0,166)},lambda p:(12,.95))
                except BaseException as error:errors.append(error)
            thread=threading.Thread(target=serve);thread.start()
            try:
                request['deadline_perf_ns']=time.perf_counter_ns()+40_000_000
                reply=exchange(server.getsockname()[1],request)
                self.assertEqual(reply['status'],'predicted');self.assertEqual(reply['payload_sha256'],request['payload_sha256']);self.assertEqual(reply['direction_class'],12)
            finally:thread.join(1)
            self.assertFalse(errors)
    def test_invalid_or_expired_inputs_never_reach_predictor(self):
        for case in ('deadline','hash','slot','hero','shape','mask','nan','unknown','model','run'):
            request,cfg=self.request();predict=Mock(return_value=(1,.9))
            if case=='deadline':request['deadline_perf_ns']=time.perf_counter_ns()-1
            if case=='hash':request['payload_sha256']='wrong'
            if case=='slot':request['slot']='other'
            if case=='hero':request['actor_identity'][2]=175
            if case=='shape':request['payload']['features'].pop()
            if case=='mask':request['payload']['player_mask'][0][0]=0
            if case=='nan':request['payload']['features'][0][0]=float('nan')
            if case=='unknown':request['payload']['features'][0][0]=1;request['payload']['features'][0][64]=0
            if case=='model':request['checkpoint_sha256']='b'*64
            if case=='run':request['run_id']='other'
            if case not in ('nan','hash'):request['payload_sha256']=payload_digest(request['payload'])
            with self.assertRaises((ValueError,TypeError)):answer(request,cfg,{'clash'},{(0,166)},predict)
            predict.assert_not_called()
    def test_late_prediction_is_rejected_even_if_cuda_finishes(self):
        request,cfg=self.request()
        def late(payload):request['deadline_perf_ns']=time.perf_counter_ns()-1;return 12,.99
        with self.assertRaisesRegex(ValueError,'exceeded'):answer(request,cfg,{'clash'},{(0,166)},late)
    def test_trial_authority_and_failed_gate_are_explicit(self):
        for key,value in [('authorized_by_user',False),('offline_promotion_gate_passed',True),('checkpoint_sha256','z'*64),('maximum_correction_degrees',90)]:
            cfg=settings();cfg[key]=value
            with self.assertRaises(ValueError):validate_trial(cfg)

class LiveControlTests(unittest.TestCase):
    def test_navigation_waypoint_is_retained_while_explicit_trial_can_correct_heading(self):
        cfg=json.loads((ROOT/'configs/bot_match.json').read_text('utf-8'));binding=deepcopy(cfg['agents'][0]);binding.update(hero_id=166,role_id=0)
        profile=deepcopy(cfg['touch_profiles']['standard1600']);profile['projection_calibrated']=True
        route=dict(waypoint=[8000,0,0],goal_frontier_gap_raw=0,first_edge=[[0,0],[1,0]])
        for enabled in (False,True):
            nav=Mock();nav.route.return_value=deepcopy(route);policy=BotPolicy(binding,profile,OpponentLearner(),nav)
            advisor=Mock();advisor.supports_navigation_steering=enabled;advisor.adjust.side_effect=lambda f,o,t,x,z,g:(x,z+100,dict(applied=True))
            policy.enemy_motion_advice=advisor;policy.decide(frame(100));f=frame(300);f['entities'][1]['position_raw']=[9000,0,0]
            with patch.object(policy.towers,'direction',wraps=policy.towers.direction) as guard:label=policy.decide(f)
            self.assertEqual(label['navigation'],route);self.assertEqual(label['operation'],'JOYSTICK');guard.assert_called_once()
            self.assertEqual(advisor.adjust.call_count,int(enabled))
    def ready(self):
        advice,f=history();towers=Mock();towers.contains.return_value=False;towers.segment_safe.return_value=True
        return advice,f,towers
    def reply(self,port,request):
        return {**{k:v for k,v in request.items() if k not in ('payload','deadline_perf_ns')},
            'status':'predicted','direction_class':12,'direction_confidence':.95,'inference_ms':4.}
    def test_model_changes_world_direction_and_joystick_endpoint_then_dispatch_is_counted(self):
        advice,f,towers=self.ready();f['entities'][1]['position_raw'][0]=9000;cfg=json.loads((ROOT/'configs/bot_match.json').read_text('utf-8'))
        binding=deepcopy(cfg['agents'][0]);binding.update(hero_id=166,role_id=0)
        profile=deepcopy(cfg['touch_profiles']['standard1600']);profile['projection_calibrated']=True
        policy=BotPolicy(binding,profile,OpponentLearner());policy.enemy_motion_advice=advice;policy.decide(frame())
        baseline=BotPolicy(binding,profile,OpponentLearner());baseline.decide(frame());original=baseline.decide(f)
        f['host_receive_perf_ns']=time.monotonic_ns()
        with patch('hok_ai.live_motion_advice.exchange',side_effect=self.reply):label=policy.decide(f)
        self.assertEqual(label['operation'],'JOYSTICK');self.assertTrue(label['continuous_hold'])
        self.assertTrue(label['neural_motion_advice']['applied']);self.assertNotEqual(label['end'],original['end'])
        self.assertTrue(neural_dispatch_evidence(label,{'executed':True}));self.assertFalse(label['neural_motion_advice']['game_acceptance_verified'])
        self.assertFalse(neural_dispatch_evidence(label,{'executed':False}))
        label['operation']='NOOP';self.assertFalse(neural_dispatch_evidence(label,{'executed':True}))
    def test_stale_mismatch_timeout_low_confidence_and_tower_preserve_original_vector(self):
        for case in ('stale','identity','timeout','confidence','tower','stop','angle','route_away'):
            advice,f,towers=self.ready();own,target=f['entities'][:2];dx,dz=7000,1700
            f['host_receive_perf_ns']=time.monotonic_ns()
            def reply(port,request):
                result=self.reply(port,request)
                if case=='identity':result['source_sequence']+=1
                if case=='confidence':result['direction_confidence']=.79
                if case=='stop':result['direction_class']=16
                if case=='timeout':raise TimeoutError('budget')
                return result
            if case=='stale':f['host_receive_perf_ns']-=200_000_000
            if case=='tower':towers.contains.return_value=True
            if case=='angle':target['position_raw']=[1500,0,0];advice.speeds[identity(target)]=25000;dx,dz=1500,0
            if case=='route_away':dx,dz=-7000,1700
            with patch('hok_ai.live_motion_advice.exchange',side_effect=reply):ax,az,result=advice.adjust(f,own,target,dx,dz,towers)
            self.assertEqual((ax,az),(dx,dz),case);self.assertFalse(result['applied'],case)
    def test_unit_vector_imitation_input_gets_same_angular_correction_as_raw_vector(self):
        advice,f,towers=self.ready();f['host_receive_perf_ns']=time.monotonic_ns();own,target=f['entities'][:2]
        with patch('hok_ai.live_motion_advice.exchange',side_effect=self.reply):
            ax,az,r=advice.adjust(f,own,target,7000,0,towers);bx,bz,s=advice.adjust(f,own,target,1,0,towers)
        self.assertTrue(r['applied']);self.assertTrue(s['applied']);self.assertAlmostEqual(az/ax,bz/bx)
    def test_final_guard_reversion_is_not_counted_as_neural_dispatch(self):
        label=dict(operation='JOYSTICK',world_direction=[1,0],neural_motion_advice=dict(applied=True,original_world_vector=[8000,0]))
        self.assertFalse(neural_dispatch_evidence(label,{'executed':True}))

if __name__=='__main__':unittest.main()

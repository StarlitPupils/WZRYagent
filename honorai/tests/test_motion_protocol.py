import copy,json,struct,unittest
import numpy as np
from hok_ai.motion_protocol import PackedInput,payload_digest,encode_request,decode_request,MAGIC
from hok_ai.live_motion_server import answer
from hok_ai.bot_observer import DemonstrationTracker
from hok_ai.bot_observation import identity
from hok_ai.live_motion_inputs import LiveMotionInputs
import test_live_motion_trial as fixtures
settings=fixtures.settings
from test_bot_match import frame,entity

class MotionProtocolTests(unittest.TestCase):
    def request(self):return fixtures.InferenceProtocolTests().request()
    def test_all_model_tensors_remain_bit_exact_at_training_dtypes(self):
        request,_=self.request();payload=request['payload'];packed=PackedInput.pack(payload)
        for key,dtype in [('features',np.float32),('roles',np.int64),('players',np.float32),('player_mask',np.bool_)]:
            np.testing.assert_array_equal(np.asarray(packed[key]),np.asarray(payload[key],dtype=dtype))
        request.update(payload=packed,payload_sha256=packed.digest)
        encoded=encode_request(request);decoded=decode_request(encoded)
        self.assertEqual(decoded['payload'].data,packed.data);self.assertEqual(payload_digest(decoded['payload']),packed.digest)
        self.assertEqual(len(packed.data),19632)
    def test_binary_request_reaches_same_prediction_with_scope_and_digest_checks(self):
        request,cfg=self.request();payload=PackedInput.pack(request['payload']);request.update(payload=payload,payload_sha256=payload.digest)
        decoded=decode_request(encode_request(request));result=answer(decoded,cfg,{'clash'},{(0,166)},lambda p:(12,.91))
        self.assertEqual(result['direction_class'],12);self.assertEqual(result['payload_sha256'],payload.digest)
        data=bytearray(payload.data);data[0]^=1;decoded['payload']=PackedInput(bytes(data))
        with self.assertRaisesRegex(ValueError,'digest'):answer(decoded,cfg,{'clash'},{(0,166)},lambda p:(12,.91))
    def test_truncated_malformed_mask_and_nonfinite_inputs_are_rejected(self):
        request,_=self.request();packed=PackedInput.pack(request['payload']);raw=encode_request({**request,'payload':packed,'payload_sha256':packed.digest})
        for packet in (MAGIC,raw[:-1],MAGIC+struct.pack('<I',9000)+raw[8:]):
            with self.assertRaises(ValueError):decode_request(packet)
        broken=bytearray(packed.data);broken[-1]=2
        with self.assertRaisesRegex(ValueError,'Boolean'):PackedInput(bytes(broken))
        request['payload']['features'][0][0]=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):PackedInput.pack(request['payload'])
    def test_legacy_json_still_roundtrips(self):
        request,_=self.request();self.assertEqual(decode_request(encode_request(request)),request)

class SelectedHistoryTests(unittest.TestCase):
    def population(self,i):
        f=frame(100+i*132);f['entities']=[]
        for camp in (1,2):
            for j,hero in enumerate((166,107,106,133,175)):
                actor=entity((camp-1)*5+j+1,camp,(-4000 if camp==1 else 6000)+j*500,i*100,hero)
                if camp==1 and j:actor['relation_to_self']='friendly'
                f['entities'].append(actor)
        return f
    def test_selecting_enemy_histories_preserves_full_ten_player_features(self):
        full=DemonstrationTracker();subset=DemonstrationTracker()
        for i in range(22):
            f=self.population(i);keys={identity(x) for x in f['entities'] if x['camp']==2}
            full.observe(f,{});subset.observe(f,{},identities_to_track=keys)
            self.assertEqual(subset.player_transitions,[r for r in full.player_transitions if tuple(r['actor_identity']) in keys])
        self.assertTrue(all(sum(r['player_mask'])==10 for r in subset.player_transitions))
    def test_cache_is_bounded_per_active_enemy_and_retires_missing_identity(self):
        h=LiveMotionInputs(dict(role_id=0,hero_id=166,slot_id='clash'))
        for i in range(85):h.update(self.population(i))
        self.assertEqual(len(h.rows),75);self.assertEqual(len(h.tracker.previous),5)
        f=self.population(85);removed=identity(f['entities'][-1]);f['entities'].pop();h.update(f)
        self.assertNotIn(removed,h.rows.groups);self.assertEqual(len(h.rows),60)
    def test_reason_counts_distinguish_control_guard_from_executed_model_action(self):
        from hok_ai.live_motion_advice import LiveMotionAdvice
        a=LiveMotionAdvice(settings(),dict(role_id=0,hero_id=166,slot_id='clash'))
        a.record_control_result(dict(source_sequence=1,operation='NOOP',reason='self_identity_missing_or_ambiguous'),dict(executed=False))
        self.assertEqual(a.requests,0);self.assertEqual(a.decisions['controller_self_identity_missing_or_ambiguous'],1)
        a.record_control_result(dict(source_sequence=2,operation='JOYSTICK',neural_motion_advice=dict(status='experimental_bounded_neural_move',applied=True,corrected_movement_dispatched=True)),dict(executed=True))
        self.assertTrue(a.last_control_step['model_correction_dispatched'])

if __name__=='__main__':unittest.main()

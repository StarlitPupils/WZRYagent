from copy import deepcopy
from pathlib import Path
import socket
import struct
import threading
import unittest
from unittest.mock import patch
import zlib

from hok_ai.core_stream import decode_frame
from hok_ai.game_stream import GameClient
from hok_ai.cooldown_quality import annotate,feature_value,observed_skill,usable,NATIVE_SCHEMA
from hok_ai.bot_consistency_audit import verify_bundle,confirm_reports
from hok_ai.capture_stagnation import EnemyStagnationGuard
from test_consistency_audit import bundle
from test_capture_stagnation import observation
from test_core_stream import checked

FIXTURE=Path(__file__).parent/'fixtures/hkm5-synthetic-native-frame.bin'

def native_bundle(first=0,second=0,presentation=1418):
    f,h,channels=bundle()
    channels[2]['protocol']='HKM5'
    for i,(a,b,n) in enumerate(zip(f['entities'],h['entities'],channels[2]['actors'])):
        skills=[{'core_slot':s,'config_id':16600+s*10,'cooldown_ms':presentation if s==1 else 0,
                 'is_cd_ready':s!=1,'level':1,'is_enabled':True} for s in (0,1,2,3,5,6,7)]
        originals=[{'core_slot':s,'config_id':16600+s*10,'raw_fixed':int((first if s==1 else 0)*8192),
                    'remaining_ms':first if s==1 else 0,'confirmed':True} for s in (1,2,3,6)]
        auxiliary=[{'core_slot':s,'config_id':16600+s*10,'raw_fixed':0,'remaining_ms':0,'confirmed':True} for s in (0,5,7)]
        for target in (a,b):target.update(client_skills=deepcopy(skills),cooldowns=deepcopy(originals),
            auxiliary_skills=deepcopy(auxiliary),observed_guest_ns=100000000,managed_observed_guest_ns=100100000)
        n['mechanics']['native_skill_cooldowns']={'status':'read','slots':[
            {'core_slot':s,'config_id':16600+s*10,'remaining_ms':second if s==1 else 0,
             'observed_guest_ns':105000000,'status':'read'} for s in (0,1,2,3,5,6,7)]}
        a['native_mechanics']=deepcopy(n)
    f['native_mechanics_observation']=deepcopy(channels[2])
    annotate(f)
    return f,h,channels

def verify(f,h,c):
    with patch('hok_ai.bot_consistency_audit.game_stream.decode_frame',return_value=h), \
         patch('hok_ai.bot_consistency_audit.core_stream.decode_frame',side_effect=c):
        return verify_bundle(f,(b'hks',b'hke',b'hkv',b'hkm5'))

class NativeCooldownResolutionTests(unittest.TestCase):
    def test_replay_speed_scales_elapsed_sampling_tolerance_without_hiding_real_conflict(self):
        f,h,c=native_bundle(first=5000,second=4700)
        for a in f['entities']:
            for s in a['native_mechanics']['mechanics']['native_skill_cooldowns']['slots']:
                s['observed_guest_ns']=200000000
        f['match_clock']['frame_speed']=1
        annotate(f);self.assertFalse(usable(f['entities'][0],1))
        f['match_clock']['frame_speed']=4
        annotate(f);self.assertTrue(usable(f['entities'][0],1))
        self.assertEqual(f['entities'][0]['cooldown_source_quality']['1']['tolerance_ms'],500)
        f['entities'][0]['native_mechanics']['mechanics']['native_skill_cooldowns']['slots'][1]['remaining_ms']=9000
        annotate(f);self.assertFalse(usable(f['entities'][0],1))

    def test_actual_native_encoder_fixture_preserves_all_eight_slots(self):
        raw=FIXTURE.read_bytes();f=decode_frame(raw)
        self.assertEqual(f['protocol'],'HKM5')
        slots=f['actors'][0]['mechanics']['native_skill_cooldowns']['slots']
        self.assertEqual([s['core_slot'] for s in slots],[1,2,3,4,6,0,5,7])
        self.assertEqual(slots[0]['remaining_ms'],4321)
        self.assertEqual(slots[1]['remaining_ms'],0)
        self.assertTrue(all(s['castable'] is None for s in slots))
        self.assertEqual(len(f['actors'][0]['mechanics']['skill_restrictions']['slots']),16)

    def test_malformed_native_cooldown_values_identity_time_and_padding_rejected(self):
        # Native ability/force/skill prefix consumes 16 records; CD header then slot1.
        at=160+17*64
        for delta,fmt,value in ((0,'I',12),(4,'H',2),(6,'H',2),(8,'Q',0),(16,'Q',0),
                                (24,'Q',0),(32,'I',0),(36,'i',-1),(40,'i',99),(44,'B',1)):
            raw=bytearray(FIXTURE.read_bytes());struct.pack_into('<'+fmt,raw,at+delta,value)
            with self.subTest(delta=delta),self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_old_protocol_cannot_silently_accept_new_records(self):
        raw=bytearray(FIXTURE.read_bytes());raw[:6]=b'HKM4\x04\x01'
        with self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_stale_presentation_does_not_replace_live_native_samples_or_mutate_raw(self):
        f,h,c=native_bundle();a=f['entities'][0];s=a['client_skills'][1]
        self.assertEqual(f['cooldown_source_quality_schema'],NATIVE_SCHEMA)
        self.assertEqual(s['cooldown_ms'],1418);self.assertFalse(s['is_cd_ready'])
        self.assertTrue(usable(a,1));self.assertEqual(feature_value(a,s),0)
        view=observed_skill(a,s);self.assertTrue(view['is_cd_ready']);self.assertEqual(view['cooldown_ms'],0)
        self.assertTrue(a['cooldown_source_quality']['1']['presentation_value_differs'])
        self.assertEqual(verify(f,h,c)['status'],'passed')

    def test_first_cast_native_cross_sample_can_validate_previously_unconfirmed_hks(self):
        f,_,_=native_bundle(first=5000,second=4934,presentation=0);a=f['entities'][0]
        a['cooldowns'][0]['confirmed']=False;a['cooldowns'][0]['remaining_ms']=None
        annotate(f);self.assertEqual(feature_value(a,a['client_skills'][1]),4934)

    def test_native_conflict_is_still_masked_and_confirmed_as_error(self):
        f,h,c=native_bundle(first=0,second=4000,presentation=0)
        self.assertFalse(usable(f['entities'][0],1));self.assertIsNone(observed_skill(f['entities'][0],f['entities'][0]['client_skills'][1]))
        first=verify(f,h,c);second=deepcopy(first);second['sequence']+=4
        self.assertEqual(first['status'],'incomplete');self.assertTrue(first['independent_disagreements'])
        result=confirm_reports(first,second,132)
        self.assertEqual(result['status'],'error');self.assertIn('native cooldown',result['errors'][0])

    def test_absent_native_does_not_fall_back_to_presentation_zero(self):
        f,h,c=native_bundle(presentation=0);a=f['entities'][0]
        a['native_mechanics']['mechanics']['native_skill_cooldowns']['slots'][1]['status']='unavailable'
        annotate(f);self.assertFalse(usable(a,1));self.assertIsNone(feature_value(a,a['client_skills'][1]))

    def test_wrong_skill_generation_or_configuration_is_not_reconciled(self):
        for problem in ('generation','config','skew'):
            f,_,_=native_bundle();a=f['entities'][0];n=a['native_mechanics']
            if problem=='generation':n['core_sequence']+=1
            if problem=='config':n['mechanics']['native_skill_cooldowns']['slots'][1]['config_id']+=1
            if problem=='skew':n['mechanics']['native_skill_cooldowns']['slots'][1]['observed_guest_ns']+=1000000000
            annotate(f)
            with self.subTest(problem=problem):self.assertFalse(usable(a,1))

    def test_audit_rebuilds_native_selection_and_rejects_forged_quality(self):
        f,h,c=native_bundle();f['entities'][0]['cooldown_source_quality']['1']['effective_cooldown_ms']=123
        report=verify(f,h,c);self.assertEqual(report['status'],'error')
        self.assertTrue(any('cooldown_source_quality' in e for e in report['errors']))

    def test_stagnation_uses_live_native_countdown_but_keeps_three_enemy_threshold(self):
        for frozen in (False,True):
            guard=EnemyStagnationGuard()
            for second in range(21):
                f=observation(second,True,5000)
                for a in f['entities'][1:]:
                    a['native_mechanics']={'mechanics':{'native_skill_cooldowns':{'status':'read','slots':[
                        {'core_slot':2,'config_id':16620,'status':'read','remaining_ms':5000 if frozen else 60000-second*1000}]}}}
                report=guard.check(f,second)
            with self.subTest(frozen=frozen):self.assertEqual(report['learning_blocked'],frozen)

    def test_bnd7_real_tcp_framing_and_legacy_next_pull(self):
        directory=FIXTURE.parent
        game=bytearray((directory/'hks5-training-frame.bin').read_bytes())
        struct.pack_into('<QQ',game,16,31,1);struct.pack_into('<I',game,92,0)
        struct.pack_into('<I',game,92,zlib.crc32(game)&0xffffffff)
        parts=[bytes(game)]
        for sequence,name,protocol in ((2,'hke2-synthetic-native-frame.bin',b'HKE3\x03\x01'),
                                      (3,'hkv2-synthetic-native-frame.bin',b'HKV3\x03\x01'),
                                      (4,FIXTURE.name,b'HKM5\x05\x01')):
            raw=bytearray((directory/name).read_bytes());raw[:6]=protocol
            struct.pack_into('<Q',raw,24,sequence);parts.append(checked(raw))
        following=bytearray(game);struct.pack_into('<Q',following,24,5);struct.pack_into('<I',following,92,0)
        struct.pack_into('<I',following,92,zlib.crc32(following)&0xffffffff)
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);port=listener.getsockname()[1];errors=[]
        def serve():
            try:
                with listener.accept()[0] as peer:
                    peer.settimeout(2);self.assertEqual(peer.recv(4),b'BND7');payload=b''.join(parts)
                    for at in range(0,len(payload),127):peer.sendall(payload[at:at+127])
                    self.assertEqual(peer.recv(4),b'PULL');peer.sendall(following)
            except BaseException as error:errors.append(error)
            finally:listener.close()
        thread=threading.Thread(target=serve);thread.start()
        try:
            with GameClient(port=port) as client:
                f,raws=client.pull_with_core(5,include_vision=True,vision_version=5,bundle=True,
                    include_mechanics=True,mechanics_version=11)
                self.assertEqual(f['transport_mode'],'BND7');self.assertEqual(raws[-1][:4],b'HKM5')
                self.assertEqual(client.pull()[0]['sequence'],5)
        finally:thread.join(3)
        if errors:raise errors[0]

if __name__=='__main__':unittest.main()

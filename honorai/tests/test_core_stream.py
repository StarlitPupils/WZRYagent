from pathlib import Path
import socket
import struct
import threading
import unittest
import zlib

from hok_ai.core_stream import decode_frame,frame_size,pull_on_socket
from hok_ai.game_stream import GameClient

FIXTURE=Path(__file__).parent/'fixtures/hke2-synthetic-native-frame.bin'


def checked(data):
    data=bytearray(data);struct.pack_into('<I',data,12,0)
    struct.pack_into('<I',data,12,zlib.crc32(data)&0xffffffff)
    return bytes(data)


class CoreStreamTests(unittest.TestCase):
    def setUp(self):self.raw=FIXTURE.read_bytes()

    def test_native_encoder_identity_timer_and_categories(self):
        frame=decode_frame(self.raw);actor=frame['actors'][0];effect=actor['effects'][0]
        self.assertEqual(frame['protocol'],'HKE2')
        self.assertEqual((actor['game_object_id'],actor['core_sequence'],actor['config_id'],actor['camp']),(8,9,537,1))
        self.assertEqual((effect['config_id'],effect['instance_id'],effect['layers']),(902130,13,2))
        self.assertEqual(effect['remaining_ms'],60000)
        self.assertEqual(effect['control_effect_type'],'hard')
        self.assertTrue(actor['has_hard_control_buff'])
        self.assertFalse(actor['has_soft_control_buff'])
        self.assertFalse(actor['all_mechanical_control_states_complete'])

    def test_hke1_compatibility_has_unknown_control(self):
        raw=bytearray(self.raw);raw[:6]=b'HKE1\x01\x01'
        struct.pack_into('<I',raw,188,1);raw[220:224]=bytes(4)
        frame=decode_frame(checked(raw));actor=frame['actors'][0]
        self.assertEqual(frame['protocol'],'HKE1')
        self.assertIsNone(actor['has_hard_control_buff'])
        self.assertEqual(actor['effects'][0]['remaining_ms'],60000)

    def test_native_controller_summary_and_signed_repress(self):
        raw=bytearray(self.raw);raw[:6]=b'HKE3\x03\x01'
        struct.pack_into('<BBHi',raw,152,1,3,2,1)
        actor=decode_frame(checked(raw))['actors'][0]
        self.assertTrue(actor['native_controller']['is_repressed'])
        self.assertEqual(actor['native_controller']['out_of_control_type'],'terror')
        self.assertEqual(actor['native_controller']['out_of_control_entries'],2)
        struct.pack_into('<BBHi',raw,152,3,1,1,-1)
        state=decode_frame(checked(raw))['actors'][0]['native_controller']
        self.assertFalse(state['is_repressed'])
        self.assertEqual(state['source'],'global_fallback')
        self.assertFalse(state['all_mechanical_control_states_complete'])

    def test_invalid_controller_never_fabricates_uncontrolled(self):
        raw=bytearray(self.raw);raw[:6]=b'HKE3\x03\x01'
        state=decode_frame(checked(raw))['actors'][0]['native_controller']
        self.assertIsNone(state['is_repressed'])
        self.assertIsNone(state['out_of_control_type'])
        for flags,kind,count in ((2,0,0),(1,4,1),(1,3,0),(1,0,129),(0,1,1)):
            struct.pack_into('<BBHi',raw,152,flags,kind,count,0)
            with self.subTest(flags=flags,kind=kind,count=count),self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_missing_timer_does_not_invent_zero(self):
        raw=bytearray(self.raw);struct.pack_into('<iI',raw,184,0,2);struct.pack_into('<I',raw,200,0)
        effect=decode_frame(checked(raw))['actors'][0]['effects'][0]
        self.assertIsNone(effect['remaining_ms'])
        self.assertIsNone(effect['actual_action_duration_ms'])

    def test_crc_truncation_and_trailing_bytes(self):
        raw=bytearray(self.raw);raw[-1]^=1
        for bad in (raw,self.raw[:-1],self.raw+b'\0',b''):
            with self.subTest(length=len(bad)),self.assertRaises(ValueError):decode_frame(bad)

    def test_header_bounds_before_body_allocation(self):
        raw=bytearray(self.raw[:96]);struct.pack_into('<I',raw,56,513)
        with self.assertRaises(ValueError):frame_size(raw)
        raw=bytearray(self.raw[:96]);struct.pack_into('<I',raw,60,16385)
        with self.assertRaises(ValueError):frame_size(raw)

    def test_camp_is_signed_and_wire_identity_kept(self):
        raw=bytearray(self.raw);struct.pack_into('<i',raw,120,-1)
        self.assertEqual(decode_frame(checked(raw))['actors'][0]['camp'],-1)

    def test_arena_offsets_cannot_overlap_or_escape(self):
        for off in (1,64,0xffffffff):
            raw=bytearray(self.raw);struct.pack_into('<I',raw,136,off)
            with self.subTest(offset=off),self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_bad_timestamps_status_and_categories(self):
        for offset,fmt,value in ((40,'Q',0),(144,'I',4),(192,'Q',0),(188,'I',4),(220,'B',5),(222,'B',4),(223,'B',1)):
            raw=bytearray(self.raw);struct.pack_into('<'+fmt,raw,offset,value)
            with self.subTest(offset=offset),self.assertRaises(ValueError):decode_frame(checked(raw))

    def test_unknown_configuration_blocks_control_conclusion(self):
        raw=bytearray(self.raw);struct.pack_into('<I',raw,188,1);raw[220:224]=bytes(4)
        actor=decode_frame(checked(raw))['actors'][0]
        self.assertIsNone(actor['has_hard_control_buff'])
        self.assertFalse(actor['control_buff_categories_complete'])

    def test_list_membership_does_not_merge_pending_effects(self):
        raw=bytearray(self.raw);struct.pack_into('<I',raw,172,2)
        actor=decode_frame(checked(raw))['actors'][0]
        self.assertFalse(actor['has_hard_control_buff'])
        self.assertEqual(actor['effects'][0]['source_list'],'holder_list_a0')

    def test_fragmented_tcp_reply_and_version_request(self):
        left,right=socket.socketpair();left.settimeout(2);right.settimeout(2)
        errors=[]
        def server():
            try:
                self.assertEqual(right.recv(4),b'COR2')
                for i in range(0,len(self.raw),7):right.sendall(self.raw[i:i+7])
            except BaseException as error:errors.append(error)
            finally:right.close()
        thread=threading.Thread(target=server);thread.start()
        try:
            frame,raw=pull_on_socket(left,2);self.assertEqual(raw,self.raw)
            self.assertEqual(frame['protocol'],'HKE2')
        finally:left.close();thread.join(3)
        if errors:raise errors[0]

    def test_identity_mismatch_never_joins_recycled_core_actor(self):
        for field,value in [('managed_core_sequence',10),('camp',2),('presentation_config_id',150)]:
            entity={'game_object_id':8,'managed_core_sequence':9,'camp':1,'presentation_config_id':537}
            entity[field]=value
            client=GameClient.__new__(GameClient)
            client.pull=lambda:({'session_id':31,'entities':[entity]},b'hks')
            client.pull_core=lambda version:(decode_frame(self.raw),self.raw)
            frame,_=client.pull_with_core(2)
            self.assertIsNone(frame['entities'][0]['core_effects'])

    def test_checked_join_preserves_distinct_observation_and_ui_unknown(self):
        entity={'game_object_id':8,'managed_core_sequence':9,'camp':1,'presentation_config_id':537,
                'client_buffs':None,'client_buffs_complete':False}
        client=GameClient.__new__(GameClient)
        client.pull=lambda:({'session_id':31,'entities':[entity]},b'hks')
        client.pull_core=lambda version:(decode_frame(self.raw),self.raw)
        frame,_=client.pull_with_core(2)
        self.assertIsNone(frame['entities'][0]['core_effects'][0]['client_displayed'])
        self.assertFalse(frame['combined_observation_atomic'])

    def test_session_mismatch_rejected(self):
        client=GameClient.__new__(GameClient)
        client.pull=lambda:({'session_id':32,'entities':[]},b'hks')
        client.pull_core=lambda version:(decode_frame(self.raw),self.raw)
        with self.assertRaises(ValueError):client.pull_with_core(2)

    def test_bundle_one_request_then_next_request_stays_aligned(self):
        game=bytearray((FIXTURE.parent/'hks5-training-frame.bin').read_bytes())
        struct.pack_into('<QQ',game,16,31,1);struct.pack_into('<I',game,92,0)
        struct.pack_into('<I',game,92,zlib.crc32(game)&0xffffffff)
        core=bytearray(self.raw);core[:6]=b'HKE3\x03\x01';struct.pack_into('<Q',core,24,2)
        core=checked(core)
        vision=bytearray((FIXTURE.parent/'hkv2-synthetic-native-frame.bin').read_bytes());struct.pack_into('<QQ',vision,16,31,3)
        vision=checked(vision)
        next_game=bytearray(game);struct.pack_into('<Q',next_game,24,4);struct.pack_into('<I',next_game,92,0)
        struct.pack_into('<I',next_game,92,zlib.crc32(next_game)&0xffffffff)
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);errors=[]
        def server():
            try:
                with listener.accept()[0] as peer:
                    peer.settimeout(2);self.assertEqual(peer.recv(4),b'BND1')
                    payload=bytes(game)+core+vision
                    for start in range(0,len(payload),127):peer.sendall(payload[start:start+127])
                    self.assertEqual(peer.recv(4),b'PULL');peer.sendall(next_game)
            except BaseException as error:errors.append(error)
            finally:listener.close()
        thread=threading.Thread(target=server);thread.start()
        try:
            with GameClient(port=listener.getsockname()[1]) as client:
                frame,raws=client.pull_with_core(5,True,bundle=True)
                self.assertEqual(frame['transport_mode'],'BND1')
                self.assertEqual([r[:4] for r in raws],[b'HKS5',b'HKE3',b'HKV2'])
                self.assertFalse(frame['combined_observation_atomic'])
                self.assertEqual(client.pull()[0]['sequence'],4)
        finally:thread.join(3)
        if errors:raise errors[0]

    def test_bundle_rejects_incompatible_channels_before_network_io(self):
        client=GameClient.__new__(GameClient)
        with self.assertRaises(ValueError):client.pull_with_core(2,True,bundle=True)

    def test_wrong_auxiliary_protocol_is_rejected(self):
        left,right=socket.socketpair()
        try:
            right.sendall(self.raw)
            with self.assertRaisesRegex(ValueError,'does not match'):
                pull_on_socket(left,version=5,send_request=False)
        finally:left.close();right.close()

    def test_bnd2_includes_mechanics_without_extra_request(self):
        # Transport plumbing is checked independently of identity joining.
        client=GameClient.__new__(GameClient);calls=[]
        client.pull=lambda _bundle=False:(calls.append(('base',_bundle)) or {'session_id':31,'entities':[]},b'hks')
        core=decode_frame(self.raw);core['protocol']='HKE3'
        vision={'session_id':31,'actors':[]};mechanics=decode_frame((FIXTURE.parent/'hkm1-synthetic-native-frame.bin').read_bytes())
        replies={5:(core,b'hke'),4:(vision,b'hkv'),6:(mechanics,b'hkm')}
        def pull(version,_request=True):calls.append((version,_request));return replies[version]
        client.pull_core=pull
        frame,raw=client.pull_with_core(5,True,bundle=True,include_mechanics=True)
        self.assertEqual(calls,[('base',2),(5,False),(4,False),(6,False)])
        self.assertEqual(raw,(b'hks',b'hke',b'hkv',b'hkm'))
        self.assertEqual(frame['transport_mode'],'BND2')
        self.assertEqual(frame['native_mechanics_observation']['protocol'],'HKM1')

    def test_bnd3_includes_extended_mechanics_without_extra_request(self):
        client=GameClient.__new__(GameClient);calls=[]
        client.pull=lambda _bundle=False:(calls.append(('base',_bundle)) or {'session_id':31,'entities':[]},b'hks')
        core=decode_frame(self.raw);core['protocol']='HKE3'
        vision={'session_id':31,'actors':[]}
        mechanics=decode_frame((FIXTURE.parent/'hkm2-synthetic-native-frame.bin').read_bytes())
        replies={5:(core,b'hke'),4:(vision,b'hkv'),7:(mechanics,b'hkm2')}
        def pull(version,_request=True):calls.append((version,_request));return replies[version]
        client.pull_core=pull
        frame,raw=client.pull_with_core(5,True,bundle=True,include_mechanics=True,mechanics_version=7)
        self.assertEqual(calls,[('base',3),(5,False),(4,False),(7,False)])
        self.assertEqual(raw,(b'hks',b'hke',b'hkv',b'hkm2'))
        self.assertEqual(frame['transport_mode'],'BND3')
        self.assertEqual(frame['native_mechanics_observation']['protocol'],'HKM2')

    def test_bnd3_actual_tcp_fragmentation_and_next_request(self):
        self.check_bundle_tcp(7)

    def test_bnd4_actual_tcp_fragmentation_and_next_request(self):
        self.check_bundle_tcp(8)

    def test_bnd5_actual_tcp_fragmentation_and_next_request(self):
        self.check_bundle_tcp(9)

    def test_bnd6_actual_tcp_includes_hkv3_geometry_and_hkm4(self):
        game=bytearray((FIXTURE.parent/'hks5-training-frame.bin').read_bytes())
        struct.pack_into('<QQ',game,16,31,1);struct.pack_into('<I',game,92,0)
        struct.pack_into('<I',game,92,zlib.crc32(game)&0xffffffff)
        core=bytearray(self.raw);core[:6]=b'HKE3\x03\x01';struct.pack_into('<Q',core,24,2);core=checked(core)
        vision=bytearray((FIXTURE.parent/'hkv2-synthetic-native-frame.bin').read_bytes())
        vision[:6]=b'HKV3\x03\x01';struct.pack_into('<Q',vision,24,3);vision=checked(vision)
        mechanics=bytearray((FIXTURE.parent/'hkm4-synthetic-native-frame.bin').read_bytes())
        struct.pack_into('<Q',mechanics,24,4);mechanics=checked(mechanics)
        next_game=bytearray(game);struct.pack_into('<Q',next_game,24,5);struct.pack_into('<I',next_game,92,0)
        struct.pack_into('<I',next_game,92,zlib.crc32(next_game)&0xffffffff)
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);errors=[]
        def server():
            try:
                with listener.accept()[0] as peer:
                    peer.settimeout(2);self.assertEqual(peer.recv(4),b'BND6')
                    payload=bytes(game)+core+vision+mechanics
                    for start in range(0,len(payload),131):peer.sendall(payload[start:start+131])
                    self.assertEqual(peer.recv(4),b'PULL');peer.sendall(next_game)
            except BaseException as error:errors.append(error)
            finally:listener.close()
        thread=threading.Thread(target=server);thread.start()
        try:
            with GameClient(port=listener.getsockname()[1]) as client:
                frame,raws=client.pull_with_core(5,vision_version=5,bundle=True,
                    include_vision=True,include_mechanics=True,mechanics_version=9)
                self.assertEqual([r[:4] for r in raws],[b'HKS5',b'HKE3',b'HKV3',b'HKM4'])
                self.assertEqual(frame['transport_mode'],'BND6')
                self.assertTrue(frame['native_vision_observation']['scene_geometry_in_neutral_helper'])
                self.assertEqual(client.pull()[0]['sequence'],5)
        finally:thread.join(3)
        if errors:raise errors[0]

    def test_bnd5_skill_association_preserves_empty_client_slots_and_generations(self):
        for sequence in (9,10):
            client=GameClient.__new__(GameClient)
            entity={'game_object_id':8,'managed_core_sequence':sequence,'camp':1,'presentation_config_id':537,
                'client_skills':[None,{'core_slot':1,'config_id':53710,'canonical_skill':'skill_1','label':'一技能'}],
                'managed_observed_guest_ns':123}
            client.pull=lambda _bundle=False:({'session_id':31,'entities':[entity]},b'hks')
            empty={'session_id':31,'actors':[]}
            mechanics=decode_frame((FIXTURE.parent/'hkm4-synthetic-native-frame.bin').read_bytes())
            replies={5:(empty,b'hke'),4:(empty,b'hkv'),9:(mechanics,b'hkm4')}
            client.pull_core=lambda version,_request=True:replies[version]
            frame,_=client.pull_with_core(5,True,bundle=True,include_mechanics=True,mechanics_version=9)
            native=frame['entities'][0]['native_mechanics']
            if sequence==10:self.assertIsNone(native);continue
            slots=native['mechanics']['skill_restrictions']['slots']
            self.assertIsNone(slots[0]['client_slot_observation'])
            self.assertEqual(slots[1]['client_slot_observation']['config_id'],53710)
            self.assertEqual(slots[1]['client_slot_observation']['observed_guest_ns'],123)
            self.assertEqual(slots[1]['forbid_count'],2);self.assertIsNone(slots[1]['castable'])

    def check_bundle_tcp(self,mechanics_version):
        game=bytearray((FIXTURE.parent/'hks5-training-frame.bin').read_bytes())
        struct.pack_into('<QQ',game,16,31,1);struct.pack_into('<I',game,92,0)
        struct.pack_into('<I',game,92,zlib.crc32(game)&0xffffffff)
        parts=[bytes(game)]
        for sequence,name in enumerate(('hke2-synthetic-native-frame.bin','hkv2-synthetic-native-frame.bin',f'hkm{mechanics_version-5}-synthetic-native-frame.bin'),2):
            raw=bytearray((FIXTURE.parent/name).read_bytes());struct.pack_into('<QQ',raw,16,31,sequence)
            if sequence==2:raw[:6]=b'HKE3\x03\x01'
            parts.append(checked(raw))
        next_game=bytearray(game);struct.pack_into('<Q',next_game,24,5);struct.pack_into('<I',next_game,92,0)
        struct.pack_into('<I',next_game,92,zlib.crc32(next_game)&0xffffffff)
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);errors=[]
        def server():
            try:
                with listener.accept()[0] as peer:
                    peer.settimeout(2);self.assertEqual(peer.recv(4),f'BND{mechanics_version-4}'.encode());payload=b''.join(parts)
                    for start in range(0,len(payload),137):peer.sendall(payload[start:start+137])
                    self.assertEqual(peer.recv(4),b'PULL');peer.sendall(next_game)
            except BaseException as error:errors.append(error)
            finally:listener.close()
        thread=threading.Thread(target=server);thread.start()
        try:
            with GameClient(port=listener.getsockname()[1]) as client:
                frame,raws=client.pull_with_core(5,True,bundle=True,include_mechanics=True,mechanics_version=mechanics_version)
                self.assertEqual([r[:4] for r in raws],[b'HKS5',b'HKE3',b'HKV2',f'HKM{mechanics_version-5}'.encode()])
                self.assertEqual(frame['transport_mode'],f'BND{mechanics_version-4}');self.assertEqual(client.pull()[0]['sequence'],5)
        finally:thread.join(3)
        if errors:raise errors[0]


if __name__=='__main__':unittest.main()

from copy import deepcopy
from pathlib import Path
import struct
import unittest
import zlib

from hok_ai.game_stream import ActorTimeline, decode_frame, frame_size

FIXTURE = Path(__file__).parent/'fixtures/hks4-training-frame.bin'
ROWS = 384


def checked(data):
    data = bytearray(data)
    struct.pack_into('<I', data, 92, 0)
    struct.pack_into('<I', data, 92, zlib.crc32(data)&0xffffffff)
    return bytes(data)


def observation(sequence, *, visible=True, buffs=(), complete=True):
    return {'session_id':1,'sequence':sequence,'clock_domain':'android_CLOCK_MONOTONIC','entities':[
        {'id':7,'game_object_id':8,'config_id':537,'local_slot_generation':1,'managed_core_sequence':9,
         'managed_observed_guest_ns':sequence*100_000_000,'client_visibility':{'logic_visible':visible},
         'client_buffs_complete':complete,'client_buffs':[{'config_id':b[0],'instance_id':b[1],'layers':b[2]} for b in buffs]}]}


class HKS4Tests(unittest.TestCase):
    def setUp(self):
        self.raw=FIXTURE.read_bytes()
        self.frame=decode_frame(self.raw)

    def test_live_names_subtypes_and_blue_buff(self):
        self.assertEqual(self.frame['protocol'],'HKS4')
        units=self.frame['entities']
        blue=next(b for e in units for b in e['client_buffs'] or [] if b['config_id']==902130)
        self.assertEqual((blue['name'],blue['duration_ms']),('蓝 Buff',70000))
        self.assertIsNone(blue['remaining_ms'])
        self.assertTrue(any(e['runtime_name']=='暴君' for e in units))
        self.assertTrue(any(e['runtime_name']=='主宰' for e in units))
        for ident,subtype in ((21,'生命泉水'),(92,'基地水晶'),(44,'泉水塔'),(1696,'高地塔')):
            entity=next(e for e in units if e['config_id']==ident)
            self.assertEqual(entity['actor_subtype_name'],subtype)

    def test_raw_core_and_presentation_ids_stay_separate(self):
        data=bytearray(self.raw);struct.pack_into('<I',data,ROWS+232,150)
        entity=decode_frame(checked(data))['entities'][0]
        self.assertEqual(entity['config_id'],537)
        self.assertEqual(entity['presentation_config_id'],150)

    def test_buff_skill_slot_cannot_overwrite_entity_vector_slot(self):
        for name, rows_at, width in (('hks4-training-frame.bin',384,512), ('hks5-training-frame.bin',448,1536)):
            source=(FIXTURE.parent/name).read_bytes();count=struct.unpack_from('<I',source,56)[0]
            for entity_index,entity in enumerate(decode_frame(source)['entities']):
                self.assertEqual(entity['slot'],struct.unpack_from('<H',source,rows_at+entity_index*width+10)[0])
            first_buff=next(i for i in range(count) if struct.unpack_from('<H',source,rows_at+i*width+252)[0])
            row=rows_at+first_buff*width;buff_count=struct.unpack_from('<H',source,row+252)[0]
            arena=rows_at+count*width+struct.unpack_from('<I',source,row+256)[0]
            expected=struct.unpack_from('<H',source,row+10)[0]
            for buff_slot in (-1,0,2,16):
                raw=bytearray(source);struct.pack_into('<i',raw,arena+(buff_count-1)*48+40,buff_slot)
                entity=decode_frame(checked(raw))['entities'][first_buff]
                self.assertEqual(entity['slot'],expected)
                self.assertEqual(entity['client_buffs'][-1]['skill_slot_raw'],buff_slot)

    def test_getter_visibility_and_projection_do_not_invent_camp_vision(self):
        for bits,real in ((0,False),(1,False),(17,True),(18,True),(16,False)):
            data=bytearray(self.raw);struct.pack_into('<I',data,ROWS+248,bits)
            entity=decode_frame(checked(data))['entities'][0]
            self.assertEqual(entity['client_visibility']['real_mesh_visible'],real)
            self.assertEqual(entity['visibility'],bool(bits&1))
            self.assertIsNone(entity['gameplay_visibility'])

    def test_invalid_managed_masks_bounds_and_utf8_rejected(self):
        for at,value in ((224,128),(224,2),(224,127),(248,64),(256,1),(260,1),(504,0)):
            with self.subTest(offset=at,value=value):
                data=bytearray(self.raw)
                struct.pack_into('<Q' if at==504 else '<I',data,ROWS+at,value)
                with self.assertRaises(ValueError):decode_frame(checked(data))
        for field in (b'\xff\0',b'A\0B'):
            data=bytearray(self.raw);data[ROWS+264:ROWS+264+len(field)]=field
            with self.assertRaises(ValueError):decode_frame(checked(data))

    def test_detail_arena_length_bounded_before_receive(self):
        header=bytearray(self.raw[:96]);struct.pack_into('<I',header,88,2*1024*1024+1)
        with self.assertRaises(ValueError):frame_size(header)
        for raw in (self.raw[:-1],self.raw+b'\0'):
            with self.assertRaises(ValueError):decode_frame(raw)

    def test_unavailable_backend_masks_stale_buffs_and_names(self):
        for offset,value in ((96+76,2),(ROWS+224,0)):
            data=bytearray(self.raw);struct.pack_into('<I',data,offset,value)
            entity=decode_frame(checked(data))['entities'][0]
            self.assertIsNone(entity['client_buffs'])
            self.assertIsNone(entity['runtime_name'])
            self.assertIsNone(entity['game_object_id'])

    def test_buff_enum_flags_duration_and_reserved_bits(self):
        count=struct.unpack_from('<I',self.raw,56)[0];details=ROWS+count*512
        data=bytearray(self.raw);struct.pack_into('<I',data,details+44,0x01010200)
        buff=decode_frame(checked(data))['entities'][0]['client_buffs'][0]
        self.assertEqual((buff['effect_type_raw'],buff['effect_subtype_raw'],buff['control_type_raw']),(2,1,1))
        self.assertEqual(buff['control_type_name'],'硬控制')
        struct.pack_into('<I',data,details+44,4)
        with self.assertRaises(ValueError):decode_frame(checked(data))

    def test_empty_complete_differs_from_unknown_or_partial(self):
        entity=next(e for e in self.frame['entities'] if e['client_buffs_complete'] and not e['client_buffs'])
        self.assertEqual(entity['client_buffs'],[])
        self.assertEqual(entity['control_effects'],[])
        unknown=next(e for e in self.frame['entities'] if e['client_buffs'] is None)
        self.assertIsNone(unknown['control_effects'])


class ActorTimelineTests(unittest.TestCase):
    def test_buff_add_remove_layers_and_visibility_events(self):
        tracker=ActorTimeline();tracker.apply(observation(1,buffs=[(902130,11,1)]))
        frame=tracker.apply(observation(2,visible=False,buffs=[(902130,11,2),(902100,12,1)]))
        self.assertEqual({e['type'] for e in frame['game_events']},
                         {'client_visibility_changed','client_buff_added','client_buff_layers_changed'})
        frame=tracker.apply(observation(3))
        self.assertEqual(sum(e['type']=='client_buff_removed' for e in frame['game_events']),2)

    def test_session_identity_time_gap_failure_and_partial_fences(self):
        for change in ('session','generation','core_sequence','gap','backwards','unavailable','partial','disappeared'):
            with self.subTest(change=change):
                tracker=ActorTimeline();tracker.apply(observation(1,buffs=[(902130,11,1)]))
                frame=observation(2)
                if change=='session':frame['session_id']=2
                elif change=='generation':frame['entities'][0]['local_slot_generation']=2
                elif change=='core_sequence':frame['entities'][0]['managed_core_sequence']=10
                elif change=='gap':frame['entities'][0]['managed_observed_guest_ns']+=3_000_000_000
                elif change=='backwards':frame['sequence']=1
                else:
                    invalid=observation(2,complete=change!='partial')
                    if change=='unavailable':invalid['entities'][0]['game_object_id']=None
                    if change=='disappeared':invalid['entities']=[]
                    tracker.apply(invalid)
                    frame=observation(3)
                self.assertEqual(tracker.apply(frame)['game_events'],[])

    def test_cross_list_duplicate_does_not_duplicate_events(self):
        tracker=ActorTimeline();first=observation(1);first['entities']*=2;tracker.apply(first)
        second=observation(2,buffs=[(902130,11,1)]);second['entities'].append(deepcopy(second['entities'][0]))
        self.assertEqual(len(tracker.apply(second)['game_events']),1)


if __name__=='__main__':unittest.main()

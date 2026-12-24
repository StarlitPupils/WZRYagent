import copy
import struct
import unittest
from hok_ai.local_commands import capture_local_commands, correlate_local_skill, CHAIN


class LocalCommandTests(unittest.TestCase):
    def setUp(self):
        self.data = bytearray(0x80000)
        self.base = 0x10000
        self.root, self.array = 0x10000, 0x20000
        self.next_class = 0x50000
        self.object(self.root, 'FrameWindow')
        self.pack(self.root+0x214, '<H', 4)
        self.pack(self.root+0x218, '<Q', self.array)
        self.pack(self.root+0x220, '<II', 0, 0)
        self.pack(self.array+0x10, '<Q', 900)
        self.pack(self.array+0x18+899*8, '<Q', 0x30000)
        for i, name in enumerate((*CHAIN, 'CSDT_CMD_USEDIRECTIONALSKILL')):
            at = 0x30000+i*0x100
            self.object(at, name)
            if i < 4:
                self.pack(at+(0x18 if i == 0 else 0x10), '<Q', at+0x100)
        self.pack(0x3000c, '<I', 91)
        self.data[0x3040c-self.base] = 2
        self.data[0x3040d-self.base] = 0x7f  # Padding must not become part of slot.
        self.pack(0x3040e, '<hI3iH', -9000, 36, -1, 2, 3, 3)
        self.data[0x30422-self.base] = 1

    def pack(self, at, fmt, *values):
        struct.pack_into(fmt, self.data, at-self.base, *values)

    def object(self, at, name):
        klass = self.next_class
        self.next_class += 0x200
        self.pack(at, '<Q', klass)
        self.pack(klass+0x10, '<Q', klass+0x80)
        raw = name.encode()+b'\0'
        self.data[klass+0x80-self.base:klass+0x80-self.base+len(raw)] = raw

    def read(self, at, size):
        if not self.base <= at <= self.base+len(self.data)-size:
            raise OSError('Fixture range')
        return bytes(self.data[at-self.base:at-self.base+size])

    def test_wraparound_and_typed_byte_width(self):
        r = capture_local_commands(self.read, self.root, recent=1)
        self.assertTrue(r['success'], r)
        c = r['commands'][0]
        self.assertEqual(c['ring_index'], 899)
        self.assertEqual(c['directional_skill']['slot'], 2)
        self.assertEqual(c['directional_skill']['degree'], -9000)
        self.assertEqual(c['directional_skill']['skill_sequence'], 3)

    def test_other_payload_classes_never_get_directional_fields(self):
        self.object(0x30400, 'CSDT_CMD_LEARNSKILL')
        r = capture_local_commands(self.read, self.root, recent=1)
        self.assertTrue(r['success'])
        self.assertEqual(r['commands'][0]['status'], 'typed')
        self.assertNotIn('directional_skill', r['commands'][0])

    def test_changed_ring_invalidates_whole_observation(self):
        counts = {}
        def changing(at, size):
            counts[at,size] = counts.get((at,size),0)+1
            data = self.read(at,size)
            if at == self.root+0x214 and counts[at,size] > 1:
                return bytes(size)
            return data
        r = capture_local_commands(changing, self.root, recent=1)
        self.assertFalse(r['success'])
        self.assertIsNone(r['commands'])

    def test_one_increment_correlates_but_recycled_or_ambiguous_commands_do_not(self):
        after = capture_local_commands(self.read, self.root, recent=1)
        before = copy.deepcopy(after)
        before['general_skill_sequence'] = 3
        before['commands'] = []
        self.assertTrue(correlate_local_skill(before, after, 2)['verified'])
        before['commands'] = after['commands']
        self.assertFalse(correlate_local_skill(before, after, 2)['verified'])
        before['commands'] = []
        after['commands'] *= 2
        self.assertFalse(correlate_local_skill(before, after, 2)['verified'])

    def test_counter_wrap_and_unknown_inputs(self):
        after = capture_local_commands(self.read, self.root, recent=1)
        after['general_skill_sequence'] = 0
        after['commands'][0]['directional_skill']['skill_sequence'] = 65535
        before = copy.deepcopy(after)
        before['general_skill_sequence'] = 65535
        before['commands'] = []
        self.assertTrue(correlate_local_skill(before, after, 2)['verified'])
        after['general_skill_sequence'] = 1
        self.assertFalse(correlate_local_skill(before, after, 2)['verified'])
        before['success'] = False
        self.assertFalse(correlate_local_skill(before, after, 2)['verified'])

    def test_bad_bounds_wrong_window_and_short_read(self):
        self.pack(self.array+0x10, '<Q', 901)
        self.assertFalse(capture_local_commands(self.read, self.root)['success'])
        self.pack(self.array+0x10, '<Q', 900)
        self.object(self.root, 'OtherWindow')
        self.assertFalse(capture_local_commands(self.read, self.root)['success'])
        self.assertFalse(capture_local_commands(lambda at,n: self.read(at,n)[:-1], self.root)['success'])


if __name__ == '__main__':
    unittest.main()

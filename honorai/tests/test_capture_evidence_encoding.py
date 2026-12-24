import json
import unittest
from hok_ai.bot_recording import encode_frame_evidence,write_frame_evidence
from hok_ai.observation_views import NativeFrame
from hok_ai import strict_json_guard


class CaptureEvidenceEncodingTests(unittest.TestCase):
    def test_direct_compressed_utf8_has_identical_bytes_and_order(self):
        import tempfile
        from pathlib import Path
        from hok_ai.bot_storage import open_text
        frames=[NativeFrame({'seq':i,'text':'二倍速观战','numbers':[2**64-1,1.0000000000000002,None]}) for i in range(5)]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with open_text(root/'reference.zst','xt') as reference,open_text(root/'direct.zst','xt') as direct:
                for frame in frames:
                    # Mixed callers must not reorder pending text or offsets.
                    reference.write('prefix\n');direct.write('prefix\n')
                    reference.write(encode_frame_evidence(frame));write_frame_evidence(direct,frame)
                    reference.flush();direct.flush()
                    self.assertEqual(reference.tell(),direct.tell())
            with open_text(root/'reference.zst') as a,open_text(root/'direct.zst') as b:self.assertEqual(a.read(),b.read())
    @unittest.skipUnless(strict_json_guard.available,'Optional native JSON guard unavailable')
    def test_native_guard_boundaries_cycles_and_unsupported_types(self):
        g=strict_json_guard.is_supported
        self.assertTrue(g({'values':[None,True,False,-2**63,2**64-1,1.0000000000000002,-0.0]}))
        for value in (2**64,-2**63-1,float('nan'),float('inf'),b'bytes',object(),{1:'key'}):
            with self.subTest(value=type(value)):self.assertFalse(g({'nested':value}))
        cycle=[];cycle.append(cycle);self.assertFalse(g(cycle))
        deep=[];root=deep
        for _ in range(140):deep.append([]);deep=deep[0]
        self.assertFalse(g(root));self.assertTrue(g({'after_error':42}))
        shared=[1.,{'known':None}];self.assertTrue(g({'left':shared,'right':shared}))
        shared.append(float('nan'));self.assertFalse(g({'left':shared,'right':shared}))
        shared.pop();shared.append(shared);self.assertFalse(g({'left':shared,'right':shared}))

    def test_native_frame_random_finite_binary64_bits_are_preserved(self):
        import math,random,struct
        rng=random.Random(20261021);numbers=[-0.0,0.0]
        for _ in range(2000):
            value=struct.unpack('<d',rng.randbytes(8))[0]
            if math.isfinite(value):numbers.append(value)
        frame=NativeFrame({'values':numbers,'unsigned_identity':2**64-1})
        decoded=json.loads(encode_frame_evidence(frame))
        self.assertEqual(decoded['unsigned_identity'],2**64-1)
        self.assertEqual([struct.pack('<d',v) for v in decoded['values']],[struct.pack('<d',v) for v in numbers])
        for bad in (float('nan'),float('inf')):
            with self.assertRaises(ValueError):encode_frame_evidence(NativeFrame({'nested':[bad]}))

    def test_unsigned_identity_binary64_and_unknowns_round_trip(self):
        value={'identity':2**64-1,'precise':1.0000000000000002,'unknown':None,'text':'观战二倍速','nested':[False,0,-0.0]}
        self.assertEqual(json.loads(encode_frame_evidence(value)),value)

    def test_nonfinite_is_rejected_instead_of_becoming_unknown(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):encode_frame_evidence({'nested':[value]})

    def test_fallback_preserves_standard_json_supported_values(self):
        value={'large_integer':2**100,'tuple':(1,None),4:'numeric key'}
        self.assertEqual(json.loads(encode_frame_evidence(value)),json.loads(json.dumps(value,allow_nan=False)))


if __name__=='__main__':unittest.main()

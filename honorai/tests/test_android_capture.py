from io import BytesIO
import subprocess
import struct
import unittest
from unittest.mock import Mock
from PIL import Image
from hok_ai.android_capture import AndroidCapture,display_route,encode_raw_rgba_capture,verify_raw_capture_pixels

DUMP="""FocusedDisplayId: 3
Viewport INTERNAL: displayId=3, uniqueId=local:4619826888814064386, port=2, logicalFrame=[0, 0, 1600, 900]
displayId=3, name='game com.tencent.tmgp.sgame/.SGameActivity'
"""


def png(size=(1600,900)):
    output=BytesIO();Image.new('RGB',size).save(output,format='PNG');return output.getvalue()


class AndroidCaptureTests(unittest.TestCase):
    def test_uses_verified_physical_display_and_returns_decodable_png(self):
        runner=Mock(side_effect=[subprocess.CompletedProcess([],0,DUMP.encode()),subprocess.CompletedProcess([],0,png())])
        raw,timing=AndroidCapture('adb','127.0.0.1:16416',(1600,900),runner=runner).capture()
        self.assertTrue(raw.startswith(b'\x89PNG'));self.assertTrue(timing['display_identity_verified'])
        self.assertEqual(runner.call_args_list[-1].args[0][-5:],['exec-out','screencap','-d','4619826888814064386','-p'])
        self.assertLessEqual(timing['host_start_perf_ns'],timing['host_screencap_start_perf_ns'])
        self.assertLessEqual(timing['host_screencap_start_perf_ns'],timing['host_screencap_end_perf_ns'])
        self.assertLessEqual(timing['host_screencap_end_perf_ns'],timing['host_end_perf_ns'])
        self.assertFalse(timing['exact_render_exposure_time_verified'])

    def test_never_strips_warning_and_silently_accepts_wrong_display(self):
        runner=Mock(side_effect=[subprocess.CompletedProcess([],0,DUMP.encode()),
            subprocess.CompletedProcess([],0,b'[Warning] Multiple displays\n'+png())])
        with self.assertRaisesRegex(ValueError,'did not return a PNG'):
            AndroidCapture('adb','127.0.0.1:16416',(1600,900),runner=runner).capture()

    def test_non_game_wrong_size_ambiguous_route_and_invalid_image_rejected(self):
        for text in (DUMP.replace('com.tencent.tmgp.sgame','other.package'),
                     DUMP.replace('1600, 900','900, 1600'),
                     DUMP+'Viewport INTERNAL: displayId=3, uniqueId=local:42, logicalFrame=[0, 0, 1600, 900]\n'):
            with self.assertRaises(ValueError):display_route(text,(1600,900))
        for raw in (png((900,1600)),b'\x89PNG\r\n\x1a\nnot-a-real-image'):
            runner=Mock(side_effect=[subprocess.CompletedProcess([],0,DUMP.encode()),subprocess.CompletedProcess([],0,raw)])
            with self.assertRaises((ValueError,OSError)):
                AndroidCapture('adb','127.0.0.1:16416',(1600,900),runner=runner).capture()

    def test_repeated_identical_viewport_lines_are_not_ambiguous(self):
        text=DUMP+DUMP.splitlines()[1]+'\n';self.assertEqual(display_route(text,(1600,900))['logical_display'],3)

    def test_measured_raw_layout_preserves_all_rgba_pixels_in_png(self):
        pixels=bytes(range(24));raw=struct.pack('<4I',3,2,1,1)+pixels
        output,proof=encode_raw_rgba_capture(raw,(3,2))
        with Image.open(BytesIO(output)) as img:
            self.assertEqual(img.tobytes(),pixels)
            self.assertEqual(img.mode,'RGBA')
        self.assertTrue(proof['lossless_pixel_roundtrip_verified'])
        self.assertEqual(proof['source_header_hex'],raw[:16].hex())

    def test_unknown_raw_format_size_colorspace_and_prefixed_warning_rejected(self):
        raw=struct.pack('<4I',3,2,1,1)+bytes(24)
        bad=[raw[:-1],raw+b'\0',b'warning'+raw,raw[:8],struct.pack('<4I',3,2,2,1)+bytes(24),struct.pack('<4I',3,2,1,2)+bytes(24)]
        for item in bad:
            with self.assertRaises(ValueError):encode_raw_rgba_capture(item,(3,2))
        with self.assertRaises(ValueError):encode_raw_rgba_capture(raw,(2,3))

    def test_saved_png_reconstructs_original_source_digest(self):
        raw=struct.pack('<4I',3,2,1,1)+bytes(range(24))
        output,metadata=encode_raw_rgba_capture(raw,(3,2))
        self.assertTrue(verify_raw_capture_pixels(output,metadata,(3,2))['original_raw_source_reconstructed'])
        for key,value in [('source_sha256','bad'),('rgba_pixels_sha256','bad'),('source_bytes',12),('source_header_hex','00')]:
            with self.assertRaises(ValueError):verify_raw_capture_pixels(output,{**metadata,key:value},(3,2))

    def test_raw_mode_uses_explicit_display_without_png_flag(self):
        raw=struct.pack('<4I',1600,900,1,1)+bytes(1600*900*4)
        runner=Mock(side_effect=[subprocess.CompletedProcess([],0,DUMP.encode()),subprocess.CompletedProcess([],0,raw)])
        output,timing=AndroidCapture('adb','serial',(1600,900),runner=runner,raw_rgba=True).capture()
        self.assertEqual(runner.call_args_list[-1].args[0][-4:],['exec-out','screencap','-d','4619826888814064386'])
        self.assertTrue(output.startswith(b'\x89PNG'))
        self.assertTrue(timing['lossless_pixel_roundtrip_verified'])


if __name__=='__main__':unittest.main()

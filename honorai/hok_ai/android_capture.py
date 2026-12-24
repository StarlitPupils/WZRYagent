"""Read a verified game's physical Android display; no input commands."""
from io import BytesIO
import re
import hashlib
import struct
import subprocess
import time

PNG=b'\x89PNG\r\n\x1a\n'


def encode_raw_rgba_capture(raw,resolution):
    """Strict local screencap layout: four u32 fields and exact RGBA bytes.

    Only the measured 16-byte header / format 1 / color-space 1 is accepted.
    This is lossless screenshot serialization, not image correction or scaling.
    """
    from PIL import Image
    if len(raw)<16:raise ValueError('Raw screenshot header truncated')
    width,height,format_id,color_space=struct.unpack_from('<4I',raw)
    if ((width,height)!=tuple(resolution) or format_id!=1 or color_space!=1 or
            not 0<width<=8192 or not 0<height<=8192 or len(raw)!=16+width*height*4):
        raise ValueError('Unverified raw screenshot dimensions, format or byte count')
    pixels=raw[16:]
    with Image.frombytes('RGBA',(width,height),pixels) as img:
        output=BytesIO();img.save(output,format='PNG',compress_level=1);encoded=output.getvalue()
    with Image.open(BytesIO(encoded)) as again:
        if again.mode!='RGBA' or again.size!=(width,height) or again.tobytes()!=pixels:
            raise ValueError('Raw screenshot pixels changed during PNG serialization')
    return encoded,{'source_transport':'screencap_raw_rgba_measured_16_byte_header',
        'source_header_hex':raw[:16].hex(),'source_bytes':len(raw),
        'source_sha256':hashlib.sha256(raw).hexdigest(),'rgba_pixels_sha256':hashlib.sha256(pixels).hexdigest(),
        'lossless_pixel_roundtrip_verified':True}


def verify_raw_capture_pixels(png,metadata,resolution):
    """Independently reconstruct the original screenshot bytes from PNG+header."""
    from PIL import Image
    if metadata.get('source_transport')!='screencap_raw_rgba_measured_16_byte_header':
        raise ValueError('Raw screenshot transport evidence required')
    try:header=bytes.fromhex(metadata['source_header_hex'])
    except (KeyError,ValueError,TypeError) as error:raise ValueError('Raw screenshot header evidence invalid') from error
    if len(header)!=16:raise ValueError('Raw screenshot header evidence invalid')
    width,height,format_id,color_space=struct.unpack('<4I',header)
    if (width,height)!=tuple(resolution) or format_id!=1 or color_space!=1:
        raise ValueError('Raw screenshot header differs from resolution or measured format')
    with Image.open(BytesIO(png)) as img:
        if img.mode!='RGBA' or img.size!=(width,height):raise ValueError('Saved PNG pixel representation changed')
        pixels=img.tobytes()
    h=hashlib.sha256(header);h.update(pixels)
    if (metadata.get('source_bytes')!=16+len(pixels) or metadata.get('source_sha256')!=h.hexdigest() or
            metadata.get('rgba_pixels_sha256')!=hashlib.sha256(pixels).hexdigest()):
        raise ValueError('Saved PNG pixels/header differ from original screenshot digest')
    return {'original_raw_source_reconstructed':True,'rgba_pixels_unchanged':True,
            'exact_render_exposure_time_verified':False,'world_position_verified':False}


def display_route(text,resolution):
    focus=re.search(r'FocusedDisplayId:\s*(\d+)',text)
    if not focus:raise ValueError('Android focused display unavailable')
    logical=int(focus.group(1))
    if not re.search(r'displayId='+str(logical)+r", name='[^\n]*com\.tencent\.tmgp\.sgame",text):
        raise ValueError('Focused Android display is not the game')
    viewports=re.findall(r'Viewport INTERNAL: displayId='+str(logical)+r', uniqueId=local:(\d+)[^\n]*logicalFrame=\[0, 0, (\d+), (\d+)\]',text)
    values={(int(p),int(w),int(h)) for p,w,h in viewports}
    if len(values)!=1:raise ValueError('Game display viewport is missing or ambiguous')
    physical,width,height=values.pop()
    if (width,height)!=tuple(resolution):raise ValueError('Game display resolution differs from calibration')
    return {'logical_display':logical,'physical_display':str(physical),'resolution':[width,height]}


class AndroidCapture:
    def __init__(self,adb,serial,resolution,runner=subprocess.run,*,raw_rgba=False):
        self.base=[str(adb),'-s',serial];self.resolution=tuple(resolution);self.runner=runner;self.raw_rgba=raw_rgba

    def command(self,*parts):
        return self.runner([*self.base,*parts],capture_output=True,timeout=3,check=True,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)).stdout

    def capture(self):
        from PIL import Image
        began=time.monotonic_ns()
        route=display_route(self.command('shell','dumpsys','input').decode('utf-8',errors='replace'),self.resolution)
        capture_started=time.monotonic_ns()
        parts=['exec-out','screencap','-d',route['physical_display']]
        if not self.raw_rgba:parts.append('-p')
        raw=self.command(*parts)
        capture_finished=time.monotonic_ns()
        transport={'source_transport':'screencap_png'}
        if self.raw_rgba:raw,transport=encode_raw_rgba_capture(raw,self.resolution)
        # No scanning past arbitrary text: explicit display output must be a PNG.
        if not raw.startswith(PNG):raise ValueError('Explicit game-display capture did not return a PNG')
        with Image.open(BytesIO(raw)) as img:
            img.verify()
        with Image.open(BytesIO(raw)) as img:
            if img.size!=self.resolution:raise ValueError('Screenshot resolution differs from verified viewport')
        return raw,{'route':route,'host_start_perf_ns':began,'host_end_perf_ns':time.monotonic_ns(),**transport,
                    'host_screencap_start_perf_ns':capture_started,
                    'host_screencap_end_perf_ns':capture_finished,
                    'exact_render_exposure_time_verified':False,
                    'atomic_with_snapshot':False,'display_identity_verified':True}

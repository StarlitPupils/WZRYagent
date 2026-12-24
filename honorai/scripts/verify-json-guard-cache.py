"""Compare two isolated GIL-held JSON guards on actual archived native frames."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from hok_ai import strict_json_guard
    from hok_ai.wire_capture import ArchiveGameClient
    from hok_ai.atomic_json import save
    if not strict_json_guard.available:raise RuntimeError('Verified CPython 3.13 GIL ABI required')
    binaries=[ROOT/'hok_ai/_json_guard_gil313.dll',ROOT/'hok_ai/_json_guard_gil313_v2.dll']
    libraries=[ctypes.PyDLL(str(path)) for path in binaries];checks=[]
    for lib in libraries:
        fn=lib.honor_json_supported;fn.argtypes=(ctypes.py_object,);fn.restype=ctypes.c_int;checks.append(fn)
    with (a.archive/'index.jsonl').open('rb') as f:
        for _ in range(1000):
            if not f.readline().endswith(b'\n'):raise ValueError('Not enough committed archive rows')
        offset=f.tell()
    with ArchiveGameClient(a.archive,start_index_offset=offset,expected_run_row=1000) as client:
        frames=[client.pull_with_core(5,include_vision=True,vision_version=5,bundle=True,
            include_mechanics=True,mechanics_version=11)[0] for _ in range(64)]
    cases=[None,True,False,2**64-1,2**64,-2**63,-2**63-1,float('nan'),float('inf'),
           {1:'unsupported key'},[1,2.5],{'x':[{'y':None}]}]
    cycle=[];cycle.append(cycle);cases.append(cycle)
    for frame in frames:
        cases.append(frame)
        for bad in (float('nan'),float('inf'),2**70,object()):cases.append({'shared':[frame,frame],'bad':bad})
    for value in cases:
        if bool(checks[0](value))!=bool(checks[1](value)):raise ValueError('Guard decisions differ')
    timings=[[],[]]
    for round in range(6):
        for i in ((0,1) if round%2==0 else (1,0)):
            start=time.perf_counter()
            for frame in frames:
                if not checks[i](frame):raise ValueError('Unexpected unsupported native frame')
            timings[i].append(time.perf_counter()-start)
    medians=[statistics.median(x) for x in timings]
    save(a.output,dict(passed=True,frames=len(frames),cases=len(cases),timing_seconds=timings,
        median_ms_per_frame=[x*1000/len(frames) for x in medians],speedup=medians[0]/medians[1],
        binaries=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in binaries],
        bounded_extra_guard_memory_bytes=(32768-2048)*8,full_pipeline_target_verified=False))

if __name__=='__main__':main()

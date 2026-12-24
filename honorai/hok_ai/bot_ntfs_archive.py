"""Transparent Windows compression of explicitly selected immutable legacy evidence."""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .bot_recording import save


def allocated_bytes(path):
    if os.name!='nt':raise OSError('NTFS allocation query requires Windows')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    query=kernel.GetCompressedFileSizeW
    query.argtypes=(wintypes.LPCWSTR,ctypes.POINTER(wintypes.DWORD));query.restype=wintypes.DWORD
    high=wintypes.DWORD();ctypes.set_last_error(0);low=query(str(Path(path).resolve()),ctypes.byref(high))
    if low==0xFFFFFFFF and ctypes.get_last_error():raise ctypes.WinError(ctypes.get_last_error())
    return low+(high.value<<32)


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):result.update(block)
    return result.hexdigest()


def compact_legacy(root,names,report_path):
    root=Path(root).resolve();report_path=Path(report_path).resolve()
    if os.name!='nt':raise OSError('Transparent compression requires Windows')
    report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {'files':[]}
    previous={row['path']:row for row in report['files']};count=0
    extensions={'.json','.jsonl','.hks','.hks2','.hke','.hkv','.hkm','.bin','.dat','.dump','.log','.txt','.npy'}
    for name in names:
        folder=(root/name).resolve()
        if folder.parent!=root or not folder.is_dir() or folder.is_symlink():raise ValueError('Provide explicit direct legacy directories')
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or path.is_symlink() or path.suffix.lower() not in extensions:continue
            resolved=path.resolve()
            if not resolved.is_relative_to(folder):raise ValueError('Legacy file resolves outside selected directory')
            before=path.stat()
            if before.st_size<1024*1024 or time.time()-before.st_mtime<3600:continue
            old=previous.get(str(resolved))
            if old and (old['bytes'],old['mtime_ns'])==(before.st_size,before.st_mtime_ns):continue
            sha=digest(path);allocated_before=allocated_bytes(path)
            result=subprocess.run(['compact.exe','/C','/EXE:LZX','/I','/Q',str(resolved)],capture_output=True,
                timeout=120,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            after=path.stat();sha_after=digest(path)
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or sha_after!=sha:
                raise ValueError('Legacy file changed during transparent compression; inspect '+str(resolved))
            allocated_after=allocated_bytes(path)
            row={'path':str(resolved),'bytes':before.st_size,'mtime_ns':before.st_mtime_ns,'sha256':sha,
                'sha256_after':sha_after,'allocated_before':allocated_before,'allocated_after':allocated_after,
                'saved_allocated_bytes':allocated_before-allocated_after,'returncode':result.returncode,
                'same_path_and_bytes':True}
            report['files'].append(row);previous[str(resolved)]=row
            report.update(saved_allocated_bytes=sum(r['saved_allocated_bytes'] for r in report['files']),
                logical_bytes=sum(r['bytes'] for r in report['files']),verified_files=len(report['files']))
            save(report_path,report);count+=1
            if count%10==0:print(json.dumps({'verified_files':report['verified_files'],
                'saved_physical_GB':round(report['saved_allocated_bytes']/1e9,3)},ensure_ascii=False),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--directory',action='append',required=True);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();report=compact_legacy(args.runs,args.directory,args.report)
    print(json.dumps({'verified_files':report['verified_files'],'saved_allocated_bytes':report['saved_allocated_bytes']}))


if __name__=='__main__':main()

"""Verify logical-byte equality before replacing immutable exported replay copies."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

from .bot_recording import save
from .bot_storage import BlockWriter,open_binary


def compact_file(source):
    source=Path(source).resolve();logical=source.with_suffix('') if source.suffix=='.gz' else source
    target=logical.with_name(logical.name+'.zst');proof=target.with_name(target.name+'.verified.json')
    if target.exists():
        if proof.exists() and not source.exists():return json.loads(proof.read_text(encoding='utf-8'))
        raise FileExistsError('Existing compressed artifact requires inspection')
    initial=source.stat();pending=target.with_name(target.name+'.pending')
    original_hash=hashlib.sha256();original_bytes=0;started=time.perf_counter()
    opener=gzip.open if source.suffix=='.gz' else open
    try:
        with opener(source,'rb') as reader,BlockWriter(pending) as writer:
            for block in iter(lambda:reader.read(8*1024*1024),b''):
                original_hash.update(block);original_bytes+=len(block);writer.write(block)
    except Exception:
        # These exact temporary paths were created by this invocation; source stays.
        for temporary in (pending,pending.with_name(pending.name+'.index.jsonl')):
            if temporary.exists():temporary.unlink()
        raise
    # Pending files use the same independently verified block format.
    from .bot_storage import BlockReader
    restored_hash=hashlib.sha256();restored_bytes=0
    import io
    with io.BufferedReader(BlockReader(pending)) as reader:
        for block in iter(lambda:reader.read(8*1024*1024),b''):
            restored_hash.update(block);restored_bytes+=len(block)
    if restored_hash.digest()!=original_hash.digest() or restored_bytes!=original_bytes:
        raise ValueError('Lossless migration verification failed; original retained')
    current=source.stat()
    if (initial.st_size,initial.st_mtime_ns)!=(current.st_size,current.st_mtime_ns):
        raise ValueError('Source changed during compression; original retained')
    index_pending=pending.with_name(pending.name+'.index.jsonl');index_target=target.with_name(target.name+'.index.jsonl')
    packed_bytes=pending.stat().st_size+index_pending.stat().st_size
    result={'source':str(source),'target':str(target),'source_disk_bytes':initial.st_size,
        'logical_bytes':original_bytes,'compressed_disk_bytes':packed_bytes,
        'logical_sha256':original_hash.hexdigest(),'restored_sha256':restored_hash.hexdigest(),
        'byte_exact_decompressed_content':True,'outer_gzip_container_preserved':False if source.suffix=='.gz' else None,
        'saved_bytes':initial.st_size-packed_bytes,'elapsed_s':time.perf_counter()-started}
    if packed_bytes>=initial.st_size:
        pending.unlink();index_pending.unlink();result.update(replaced=False,saved_bytes=0);return result
    index_pending.replace(index_target);pending.replace(target)
    result['replaced']=True;save(proof,result)
    # Both original and verified replacement exist before this exact-file removal.
    source.unlink()
    return result


def compact_exports(root):
    root=Path(root).resolve();report=root/'lossless-storage-migration.json'
    previous=json.loads(report.read_text(encoding='utf-8')) if report.exists() else {'files':[]}
    completed={row['source'] for row in previous['files'] if row.get('replaced')}
    for episode in sorted(root.glob('batch-*/episode-*')):
        manifest=episode/'match-source.json'
        if not manifest.exists():continue
        value=json.loads(manifest.read_text(encoding='utf-8'))
        if value.get('status')!='closed':continue
        agent=episode/value['slot']
        for path in sorted(agent.iterdir()):
            allowed=path.name in ('observations.jsonl.gz','observations.jsonl','operations.jsonl','rewards.jsonl',
                'opponent-labels.jsonl','utility-events.jsonl','frames.hks','frames.hke','frames.hkv','frames.hkm')
            if not allowed or not path.is_file() or path.stat().st_size<4096 or str(path.resolve()) in completed:continue
            result=compact_file(path);previous['files'].append(result)
            previous.update(saved_bytes=sum(r['saved_bytes'] for r in previous['files']),
                original_disk_bytes=sum(r['source_disk_bytes'] for r in previous['files']),
                completed_files=len(previous['files']))
            save(report,previous)
            print(json.dumps({'file':str(path),'saved_MB':round(result['saved_bytes']/1e6,2),
                'total_saved_GB':round(previous['saved_bytes']/1e9,3)},ensure_ascii=False),flush=True)
    return previous


def compact_recording(root,owner_pid):
    """Only explicitly stopped native recordings; never compact an active writer."""
    import os
    if os.name!='nt':raise ValueError('This guarded migration requires Windows process verification')
    import ctypes
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=(wintypes.DWORD,wintypes.BOOL,wintypes.DWORD);kernel.OpenProcess.restype=wintypes.HANDLE
    handle=kernel.OpenProcess(0x1000,False,owner_pid)
    if handle:
        try:
            code=wintypes.DWORD()
            if not kernel.GetExitCodeProcess(wintypes.HANDLE(handle),ctypes.byref(code)) or code.value==259:
                raise ValueError('Recording owner is still active; original files preserved')
        finally:kernel.CloseHandle(wintypes.HANDLE(handle))
    elif ctypes.get_last_error()!=87:raise ValueError('Cannot prove recording owner has exited')
    root=Path(root).resolve();config=json.loads((root/'config.json').read_text(encoding='utf-8'))
    manifests=list(root.glob('*/matches/*/manifest.json'))
    if not manifests or any(json.loads(p.read_text(encoding='utf-8')).get('status')!='closed' for p in manifests):
        raise ValueError('Unclosed match recording; original files preserved')
    result={'owner_pid_verified_exited':owner_pid,'files':[]}
    proof=root/'lossless-recording-migration.json'
    if proof.exists():result=json.loads(proof.read_text(encoding='utf-8'))
    for binding in config['agents']:
        if not binding.get('enabled'):continue
        for path in sorted((root/binding['slot_id']).iterdir()):
            allowed=path.name in ('observations.jsonl.gz','observations.jsonl','operations.jsonl','rewards.jsonl',
                'opponent-labels.jsonl','utility-events.jsonl','frames.hks','frames.hke','frames.hkv','frames.hkm')
            if not allowed or path.stat().st_size<4096:continue
            try:row=compact_file(path)
            except (EOFError,OSError,ValueError) as exc:
                result.setdefault('preserved_originals',[]).append({'source':str(path),'reason':f'{type(exc).__name__}: {exc}'})
                save(proof,result)
                print(json.dumps({'original_preserved':str(path),'reason':type(exc).__name__},ensure_ascii=False),flush=True)
                continue
            result['files'].append(row)
            result['saved_bytes']=sum(r['saved_bytes'] for r in result['files']);save(proof,result)
            print(json.dumps({'recording_file':str(path),'total_saved_GB':round(result['saved_bytes']/1e9,3)},ensure_ascii=False),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--training-output',type=Path)
    group.add_argument('--stopped-recording',type=Path);p.add_argument('--owner-pid',type=int)
    args=p.parse_args()
    if args.stopped_recording and (type(args.owner_pid) is not int or args.owner_pid<=0):p.error('Provide the exited recording owner PID')
    result=compact_exports(args.training_output) if args.training_output else compact_recording(args.stopped_recording,args.owner_pid)
    print(json.dumps({'saved_bytes':result.get('saved_bytes',0),'files':len(result['files'])}))


if __name__=='__main__':main()

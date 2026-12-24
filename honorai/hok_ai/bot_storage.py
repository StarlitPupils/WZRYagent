"""Lossless independently checked Zstandard blocks with logical-byte seeking."""
import io
from array import array
import json
import os
from pathlib import Path
import struct
import threading
import zlib

MAGIC=b'HKZST1\r\n'
HEADER=struct.Struct('<III')
BLOCK=8*1024*1024
_compression=threading.local()
try:
    from orjson import loads as _decode_index
except ImportError:
    _decode_index=json.loads


def thread_compressor():
    """Independent frames share one sequential compressor context per writer thread."""
    if not hasattr(_compression,'encoder'):
        import zstandard
        _compression.encoder=zstandard.ZstdCompressor(level=6)
    return _compression.encoder


def _compress_bytes(raw):
    return thread_compressor().compress(raw)


def resolve(path):
    path=Path(path)
    return path if path.exists() else path.with_name(path.name+'.zst')


class _BlockIndex:
    """Packed numeric metadata; expose the former row mapping on demand."""
    def __init__(self,starts):
        self.starts=starts;self.offsets=array('Q');self.raw_sizes=array('I')
        self.packed_sizes=array('I');self.crcs=array('I')

    def __len__(self):return len(self.offsets)

    def append(self,row):
        self.offsets.append(row['offset']);self.raw_sizes.append(row['raw_bytes'])
        self.packed_sizes.append(row['compressed_bytes']);self.crcs.append(row['crc32'])

    def __getitem__(self,n):
        if isinstance(n,slice):return [self[i] for i in range(*n.indices(len(self)))]
        return dict(raw_start=self.starts[n],offset=self.offsets[n],raw_bytes=self.raw_sizes[n],
                    compressed_bytes=self.packed_sizes[n],crc32=self.crcs[n])


class BlockWriter(io.BufferedIOBase):
    def __init__(self,path):
        self.path=Path(path)
        self.stream=self.path.open('xb');self.stream.write(MAGIC)
        self.buffer=bytearray();self.logical=0
        self.pending_compression=None;self._closing=False
        self.index_path=self.path.with_name(self.path.name+'.index.jsonl')
        self.index_stream=self.index_path.open('x',encoding='utf-8',newline='\n')

    def writable(self):return True
    def seekable(self):return True
    def tell(self):return self.logical+len(self.buffer)
    def seek(self,offset,whence=0):
        value=offset+(self.tell() if whence==1 else 0)
        if whence not in (0,1) or value!=self.tell():raise io.UnsupportedOperation('Compressed journal writer is append-only')
        return value
    def write(self,value):
        if self.closed:raise ValueError('Write to closed block journal')
        if self.pending_compression is not None:self._commit()
        data=memoryview(value);count=len(data)
        while data:
            take=min(BLOCK-len(self.buffer),len(data));self.buffer.extend(data[:take]);data=data[take:]
            if len(self.buffer)==BLOCK:self._commit()
        return count

    def begin_compression(self,executor):
        """Prepare one block off-thread; publish only at the normal flush barrier."""
        if self.closed:raise ValueError('Compress closed block journal')
        if not self.buffer or self.pending_compression is not None:return False
        self.pending_compression=executor.submit(_compress_bytes,bytes(self.buffer))
        return True

    def _commit(self):
        if not self.buffer:return
        raw_size=len(self.buffer)
        if self.pending_compression is not None:
            packed=self.pending_compression.result();self.pending_compression=None
        else:packed=thread_compressor().compress(self.buffer)
        offset=self.stream.tell();crc=zlib.crc32(self.buffer)
        self.stream.write(HEADER.pack(raw_size,len(packed),crc));self.stream.write(packed);self.stream.flush()
        record={'raw_start':self.logical,'raw_bytes':raw_size,'offset':offset,'compressed_bytes':len(packed),'crc32':crc}
        self.index_stream.write(json.dumps(record,separators=(',',':'))+'\n');self.index_stream.flush()
        # The authoritative append-only index is already on disk. Retaining a
        # second Python copy grows without bound during a full day of recording.
        self.logical+=raw_size;self.buffer.clear()

    def flush(self):
        if self.closed or self._closing:return
        self._commit();self.stream.flush();self.index_stream.flush()

    def close(self):
        if self.closed:return
        try:self.flush()
        finally:
            # Base close calls flush; keep the underlying streams open until then.
            self._closing=True
            try:super().close()
            finally:
                self.pending_compression=None
                self.stream.close();self.index_stream.close()


class BlockReader(io.RawIOBase):
    def __init__(self,path):
        import zstandard
        self.path=Path(path);self.stream=self.path.open('rb');self.decoder=zstandard.ZstdDecompressor()
        if self.stream.read(len(MAGIC))!=MAGIC:raise ValueError('Invalid compressed journal header')
        self.starts=array('Q');self.index=_BlockIndex(self.starts)
        self.size=0;self.index_cursor=0;self.expected=len(MAGIC)
        self.refresh_index()
        self.cursor=0;self.cached=None;self.cached_number=None

    def refresh_index(self):
        """Extend a reader only from newly committed immutable block entries."""
        data_size=os.fstat(self.stream.fileno()).st_size
        # Index entries are UTF-8 JSON with byte offsets. Binary tell avoids
        # rebuilding TextIOWrapper decoder cookies for every committed block.
        with self.path.with_name(self.path.name+'.index.jsonl').open('rb') as lines:
            lines.seek(self.index_cursor)
            while True:
                line=lines.readline()
                if not line or not line.endswith(b'\n'):break
                row=_decode_index(line)
                if (row['raw_start']!=self.size or row['offset']!=self.expected or not 0<row['raw_bytes']<=BLOCK or
                        not 0<row['compressed_bytes']<=BLOCK+1024*1024 or
                        any(type(row[k]) is not int for k in ('raw_start','offset','raw_bytes','compressed_bytes','crc32')) or
                        not 0<=row['crc32']<=0xffffffff):raise ValueError('Invalid compressed journal index')
                end=self.expected+HEADER.size+row['compressed_bytes']
                if data_size<end:
                    # A writer may commit more data while this index is read.
                    data_size=os.fstat(self.stream.fileno()).st_size
                    if data_size<end:raise ValueError('Truncated compressed journal')
                self.starts.append(row['raw_start']);self.index.append(row)
                self.size+=row['raw_bytes'];self.expected=end;self.index_cursor=lines.tell()
        return self.size

    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.cursor
    def seek(self,offset,whence=0):
        value=offset+(self.cursor if whence==1 else self.size if whence==2 else 0)
        if whence not in (0,1,2) or value<0:raise ValueError('Invalid logical journal seek')
        self.cursor=value;return value

    def _block(self,number):
        if self.cached_number==number:return self.cached
        row=self.index[number];self.stream.seek(row['offset']);header=self.stream.read(HEADER.size)
        if len(header)!=HEADER.size or HEADER.unpack(header)!=(row['raw_bytes'],row['compressed_bytes'],row['crc32']):
            raise ValueError('Compressed journal header differs from index')
        data=self.stream.read(row['compressed_bytes'])
        if len(data)!=row['compressed_bytes']:raise ValueError('Truncated compressed block')
        raw=self.decoder.decompress(data,max_output_size=row['raw_bytes'])
        if len(raw)!=row['raw_bytes'] or zlib.crc32(raw)!=row['crc32']:raise ValueError('Compressed journal integrity failure')
        self.cached_number=number;self.cached=raw;return raw

    def readinto(self,buffer):
        import bisect
        if self.cursor>=self.size:return 0
        target=memoryview(buffer);written=0
        while written<len(target) and self.cursor<self.size:
            number=bisect.bisect_right(self.starts,self.cursor)-1;row=self.index[number];raw=self._block(number)
            begin=self.cursor-row['raw_start'];take=min(len(target)-written,len(raw)-begin)
            target[written:written+take]=raw[begin:begin+take];written+=take;self.cursor+=take
        return written

    def close(self):
        if not self.closed:self.stream.close()
        super().close()


def open_binary(path,mode='rb'):
    path=Path(path)
    if mode=='xb' and path.suffix=='.zst':return BlockWriter(path)
    if mode!='rb':raise ValueError('Only immutable creation or read supported')
    path=resolve(path)
    return io.BufferedReader(BlockReader(path)) if path.suffix=='.zst' else path.open('rb')


def open_text(path,mode='rt'):
    import gzip
    path=Path(path)
    if mode=='xt':
        if path.suffix=='.zst':
            stream=io.TextIOWrapper(BlockWriter(path),encoding='utf-8',newline='')
            stream._honor_raw_utf8_evidence=True
            return stream
        if path.suffix=='.gz':return gzip.open(path,'xt',encoding='utf-8',compresslevel=3)
        return path.open('x',encoding='utf-8')
    path=resolve(path)
    if path.suffix=='.gz':return gzip.open(path,'rt',encoding='utf-8')
    if path.suffix=='.zst':return io.TextIOWrapper(open_binary(path),encoding='utf-8')
    return path.open('r',encoding='utf-8')


def main():
    import argparse
    import hashlib
    parser=argparse.ArgumentParser(description='Restore exact logical journal bytes from a lossless .zst file')
    parser.add_argument('--restore',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();digest=hashlib.sha256();count=0
    with open_binary(args.restore) as reader,args.output.open('xb') as writer:
        for block in iter(lambda:reader.read(BLOCK),b''):
            writer.write(block);digest.update(block);count+=len(block)
    print(json.dumps({'output':str(args.output.resolve()),'bytes':count,'sha256':digest.hexdigest()}))


if __name__=='__main__':main()

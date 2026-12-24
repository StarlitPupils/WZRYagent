"""Source-bound, read-only access to individual static Buff definitions."""
import hashlib,json,mmap,os,struct,tempfile
from pathlib import Path

MAGIC=b'HKBIDX1\n'
HEADER=struct.Struct('<8s32s32sI')
ENTRY=struct.Struct('<IQI')

def file_digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').digest()


class IndexedBuffCatalog:
    def __init__(self,source,path):
        source=Path(source);path=Path(path);self.mapping=None
        with path.open('rb') as stream:
            raw=stream.read(HEADER.size)
            if len(raw)!=HEADER.size:raise ValueError('Truncated indexed catalog header')
            magic,source_sha,body_sha,count=HEADER.unpack(raw)
            if magic!=MAGIC or not 0<count<=200000:raise ValueError('Invalid indexed catalog header')
            if file_digest(source)!=source_sha:raise ValueError('Indexed catalog source hash mismatch')
            if hashlib.file_digest(stream,'sha256').digest()!=body_sha:raise ValueError('Indexed catalog checksum mismatch')
            mapping=mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ)
        try:
            cursor=HEADER.size+count*ENTRY.size;previous=0
            if cursor>len(mapping):raise ValueError('Truncated indexed catalog entries')
            for i in range(count):
                ident,offset,size=ENTRY.unpack_from(mapping,HEADER.size+i*ENTRY.size)
                if not previous<ident<=0xffffffff or offset!=cursor or not 0<size<=16*1024*1024 or offset+size>len(mapping):
                    raise ValueError('Invalid indexed catalog entry bounds/order')
                previous=ident;cursor+=size
            if cursor!=len(mapping):raise ValueError('Indexed catalog trailing/missing payload')
        except BaseException:
            mapping.close();raise
        self.mapping=mapping;self.count=count;self.source_sha256=source_sha.hex();self.path=path

    def get(self,ident):
        if type(ident) is not int or not 0<ident<=0xffffffff:return None
        low=0;high=self.count
        while low<high:
            middle=(low+high)//2;key,offset,size=ENTRY.unpack_from(self.mapping,HEADER.size+middle*ENTRY.size)
            if key<ident:low=middle+1
            elif key>ident:high=middle
            else:
                result=json.loads(self.mapping[offset:offset+size])
                if not isinstance(result,dict):raise ValueError('Invalid indexed catalog definition')
                return result
        return None

    def close(self):
        if self.mapping is not None:self.mapping.close();self.mapping=None

    def __del__(self):self.close()


def build_index(source,destination):
    """Offline preparation only. Verify every definition before publication."""
    source=Path(source);destination=Path(destination)
    if source.resolve()==destination.resolve():raise ValueError('Index must not replace source JSON')
    source_sha=file_digest(source);catalog=json.loads(source.read_text(encoding='utf-8'))
    if catalog.get('schema')!=1 or catalog.get('game_version')!='12.1.1.1' or catalog.get('table_id')!=99:
        raise ValueError('Unsupported native Buff configuration catalog')
    definitions=catalog['definitions'];keys=sorted(map(int,definitions))
    if len(keys)!=len(set(keys)) or any(str(k) not in definitions or not 0<k<=0xffffffff for k in keys):raise ValueError('Invalid catalog identities')
    blobs=[json.dumps(definitions[str(key)],ensure_ascii=False,separators=(',',':'),allow_nan=False).encode() for key in keys]
    offset=HEADER.size+len(keys)*ENTRY.size;entries=[]
    for key,blob in zip(keys,blobs):entries.append(ENTRY.pack(key,offset,len(blob)));offset+=len(blob)
    body=b''.join(entries+blobs);header=HEADER.pack(MAGIC,source_sha,hashlib.sha256(body).digest(),len(keys))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent,prefix='.'+destination.name+'.',suffix='.tmp',delete=False) as stream:
        stream.write(header);stream.write(body);temporary=Path(stream.name)
    try:
        reader=IndexedBuffCatalog(source,temporary)
        try:
            if not all(reader.get(key)==definitions[str(key)] for key in keys):raise ValueError('Indexed catalog definition differs')
        finally:reader.close()
        if file_digest(source)!=source_sha:raise ValueError('Catalog source changed during preparation')
        os.replace(temporary,destination)
    finally:
        if temporary.exists():temporary.unlink()
    return dict(schema='indexed-buff-catalog-preparation-v1',source=str(source.resolve()),index=str(destination.resolve()),
        source_sha256=source_sha.hex(),index_sha256=file_digest(destination).hex(),definitions=len(keys),
        all_definitions_equal=True,source_bytes=source.stat().st_size,index_bytes=destination.stat().st_size)

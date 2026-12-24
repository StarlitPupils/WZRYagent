"""Lossless model-input transport; legacy JSON remains readable."""
from dataclasses import dataclass
from functools import cached_property
import hashlib,json,struct
import numpy as np

ENCODING='observer-f32le-v1'
MAGIC=b'NMF1'
PACKED_SIZE=19632

@dataclass(frozen=True)
class PackedInput:
    data:bytes
    encoding=ENCODING
    def __post_init__(self):
        if len(self.data)!=PACKED_SIZE:raise ValueError('Packed observer input length differs')
        if np.any(np.frombuffer(self.data,dtype=np.uint8,offset=19472)>1):raise ValueError('Packed player mask must be Boolean')
    @classmethod
    def pack(cls,payload):
        fields=(('features','<f4',(16,144)),('roles','<i8',(2,)),('players','<f4',(16,10,16)),('player_mask','?',(16,10)))
        output=[]
        for key,dtype,shape in fields:
            array=np.asarray(payload[key])
            if array.shape!=shape:raise ValueError('Packed observer input shape differs: '+key)
            if key=='player_mask' and array.dtype!=np.bool_:raise ValueError('Player mask must retain Boolean type')
            if key=='roles' and array.dtype.kind not in ('i','u'):raise ValueError('Role identity must remain integer')
            array=np.asarray(array,dtype=dtype)
            if not np.isfinite(array).all():raise ValueError('Nonfinite packed observer inputs')
            output.append(array.tobytes(order='C'))
        return cls(b''.join(output))
    @cached_property
    def digest(self):return hashlib.sha256(self.data).hexdigest()
    def get(self,key,default=None):
        if key=='features':return np.frombuffer(self.data,dtype='<f4',count=2304).reshape(16,144)
        if key=='roles':return np.frombuffer(self.data,dtype='<i8',count=2,offset=9216).tolist()
        if key=='players':return np.frombuffer(self.data,dtype='<f4',count=2560,offset=9232).reshape(16,10,16)
        if key=='player_mask':return np.frombuffer(self.data,dtype=np.bool_,count=160,offset=19472).reshape(16,10)
        return default
    def __getitem__(self,key):
        value=self.get(key)
        if value is None:raise KeyError(key)
        return value

def payload_digest(payload):
    if isinstance(payload,PackedInput):return payload.digest
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def encode_request(request):
    payload=request.get('payload')
    if isinstance(payload,PackedInput):
        metadata={k:v for k,v in request.items() if k!='payload'};metadata['payload_encoding']=ENCODING
        raw=json.dumps(metadata,separators=(',',':'),allow_nan=False).encode()
        if not 0<len(raw)<=8192:raise ValueError('Inference metadata exceeds bound')
        return MAGIC+struct.pack('<I',len(raw))+raw+payload.data
    return json.dumps(request,separators=(',',':'),allow_nan=False).encode()

def decode_request(raw):
    if raw.startswith(MAGIC):
        if len(raw)<8:raise ValueError('Truncated packed observer header')
        size=struct.unpack_from('<I',raw,4)[0]
        if not 0<size<=8192 or len(raw)!=8+size+PACKED_SIZE:raise ValueError('Packed observer packet length differs')
        request=json.loads(raw[8:8+size])
        if not isinstance(request,dict) or 'payload' in request or request.get('payload_encoding')!=ENCODING:raise ValueError('Invalid packed observer metadata')
        request['payload']=PackedInput(raw[8+size:]);return request
    return json.loads(raw)

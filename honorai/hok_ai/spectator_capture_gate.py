"""Cheap acquisition gate; inspect verified bundle headers, never infer game result."""
import struct

def signals(raws):
    h=raws[0];global_size=struct.unpack_from('<H',h,82)[0]
    if global_size!=160:raise ValueError('Expected HKS5 global layout')
    kind,status,count,capacity,first,rows,issues=struct.unpack_from('<HH5I',h,96+global_size)
    if kind!=1 or rows>512:raise ValueError('Unexpected hero group')
    size=struct.unpack_from('<H',h,62)[0];base=96+global_size+6*32
    keys=set();camps={1:0,2:0}
    for i in range(first,first+rows):
        at=base+i*size;ident=struct.unpack_from('<Q',h,at)[0]
        hero,camp,valid=struct.unpack_from('<IiI',h,at+12)
        if valid&3==3 and camp in camps and ident not in keys:
            keys.add(ident);camps[camp]+=1
    clocks=[struct.unpack_from('<II',raw,48) for raw in raws[1:]]
    coherent=all(state==0 for tick,state in clocks) and max(t for t,s in clocks)-min(t for t,s in clocks)<=250
    managed=struct.unpack_from('<I',h,96+96)[0]&1
    native_empty=all(state==5 and struct.unpack_from('<I',raw,56)[0]==0 for raw,(tick,state) in zip(raws[1:],clocks))
    empty=(rows==0 and not managed and (native_empty or status in (0,5) and all(state in (1,5) for tick,state in clocks)))
    return {'session':struct.unpack_from('<Q',h,16)[0],'tick':clocks[-1][0] if coherent else None,
            'ready':status==0 and camps=={1:5,2:5} and coherent,'ended':empty}

class CaptureGate:
    def __init__(self):
        self.recording=False;self.epoch=0;self.last=None;self.advances=0;self.empty_count=0
        self.pending=[]

    def observe(self,signal,item):
        """Return exact bundles to commit. Idle probes never enter the archive."""
        if self.recording:
            self.empty_count=self.empty_count+1 if signal['ended'] else 0
            if self.empty_count>=3:
                self.recording=False;self.last=None;self.advances=0;self.pending=[]
                return []
            return [item]
        if not signal['ready']:
            self.last=None;self.advances=0;self.pending=[];return []
        current=(signal['session'],signal['tick'])
        if self.last and current[0]==self.last[0] and 0<current[1]-self.last[1]<=10000:
            self.advances+=1
        elif self.last!=current:
            self.advances=0;self.pending=[]
        self.last=current;self.pending.append(item)
        self.pending=self.pending[-32:]
        if self.advances<2:return []
        self.recording=True;self.empty_count=0;self.epoch+=1
        pending=self.pending;self.pending=[];return pending

    @property
    def probing_start(self):return bool(self.pending)

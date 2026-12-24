"""Versioned ingress contracts. Missing values are never replaced with zero."""
from dataclasses import dataclass,field
from copy import deepcopy
import hashlib,json,math,re

SCHEMA='winrate.snapshot.v1'
PHASES={'waiting','drafting','playing','paused','ended','unknown'}
ORIGINS={'live','historical_replay','synthetic_test'}
IDENTIFIER=re.compile(r'[a-z][a-z0-9_]{0,63}\Z')

def finite(value):
    try:return type(value) in (int,float) and math.isfinite(value)
    except OverflowError:return False

def validate_observations(value):
    budget=[8192]
    def visit(node,depth):
        budget[0]-=1
        if budget[0]<0 or depth>16:raise ValueError('Observation structure exceeds bounded depth/size')
        if node is None or type(node) is bool:return
        if type(node) in (int,float):
            if not finite(node):raise ValueError('Observation contains nonfinite value')
            return
        if isinstance(node,str):
            if len(node)>2048:raise ValueError('Observation string too large')
            return
        if isinstance(node,dict):
            if len(node)>256 or any(not isinstance(k,str) or len(k)>128 for k in node):raise ValueError('Invalid observation mapping')
            for field in node.values():visit(field,depth+1)
            return
        if isinstance(node,list):
            if len(node)>256:raise ValueError('Observation array too large')
            for field in node:visit(field,depth+1)
            return
        raise ValueError('Observation must contain JSON values')
    if not isinstance(value,dict):raise ValueError('Observations must be an object')
    visit(value,0)

def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate JSON key: '+key)
            result[key]=value
        return result
    def bad(value):raise ValueError('Nonfinite JSON number: '+value)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()).hexdigest()

def text(value,name,maximum=128):
    if not isinstance(value,str) or not value.strip() or len(value)>maximum:raise ValueError('Invalid '+name)
    return value

@dataclass(frozen=True)
class Signal:
    value:float|None
    observed_at_ms:int
    confidence:float|None=None
    evidence:tuple[str,...]=()

    @classmethod
    def parse(cls,value):
        if not isinstance(value,dict):raise ValueError('Signal must be an object')
        score=value.get('value');when=value.get('observed_at_ms');confidence=value.get('confidence')
        if score is not None and not finite(score):raise ValueError('Signal must be finite or unknown')
        if type(when) is not int or when<0:raise ValueError('Signal observation time required')
        if confidence is not None and (not finite(confidence) or not 0<=confidence<=1):raise ValueError('Invalid signal confidence')
        evidence=value.get('evidence',[])
        if not isinstance(evidence,list) or len(evidence)>16:raise ValueError('Bounded signal evidence list required')
        return cls(score,when,confidence,tuple(text(e,'evidence',256) for e in evidence))

@dataclass(frozen=True)
class Snapshot:
    match_id:str
    source_id:str
    sequence:int
    game_time_ms:int|None
    observed_at_ms:int
    phase:str
    patch_version:str
    origin:str
    signals:dict[str,Signal]=field(default_factory=dict)
    quality_issues:tuple[str,...]=()
    outcome:dict|None=None
    observations:dict=field(default_factory=dict)

    @classmethod
    def parse(cls,value):
        if not isinstance(value,dict) or value.get('schema')!=SCHEMA:raise ValueError('Snapshot schema mismatch')
        match=text(value.get('match_id'),'match_id');source=text(value.get('source_id'),'source_id')
        seq=value.get('sequence');when=value.get('observed_at_ms');tick=value.get('game_time_ms');phase=value.get('phase')
        if type(seq) is not int or seq<0 or type(when) is not int or when<0:raise ValueError('Invalid sequence/observation time')
        if tick is not None and (type(tick) is not int or tick<0):raise ValueError('Invalid game clock')
        if phase not in PHASES or phase=='playing' and tick is None:raise ValueError('Playing snapshot needs game clock')
        origin=value.get('origin','live')
        if origin not in ORIGINS:raise ValueError('Invalid origin')
        raw=value.get('signals',{})
        if not isinstance(raw,dict) or len(raw)>64 or any(not isinstance(k,str) or not IDENTIFIER.fullmatch(k) for k in raw):raise ValueError('Invalid/bounded dimension signals')
        issues=value.get('quality_issues',[])
        if not isinstance(issues,list) or len(issues)>32:raise ValueError('Bounded quality issue list required')
        outcome=value.get('outcome')
        if outcome is not None:
            if (not isinstance(outcome,dict) or phase!='ended' or outcome.get('winner') not in ('a','b','draw','unknown') or
                    type(outcome.get('verified')) is not bool):raise ValueError('Invalid terminal outcome')
            if outcome['verified']:text(outcome.get('evidence'),'verified outcome evidence',256)
        observations=value.get('observations',{});validate_observations(observations)
        return cls(match,source,seq,tick,when,phase,text(value.get('patch_version'),'patch_version',64),origin,
            {k:Signal.parse(v) for k,v in raw.items()},tuple(text(e,'quality issue',128) for e in issues),deepcopy(outcome),deepcopy(observations))

    def as_dict(self):
        return dict(schema=SCHEMA,match_id=self.match_id,source_id=self.source_id,sequence=self.sequence,game_time_ms=self.game_time_ms,
            observed_at_ms=self.observed_at_ms,phase=self.phase,patch_version=self.patch_version,origin=self.origin,
            signals={k:dict(value=v.value,observed_at_ms=v.observed_at_ms,confidence=v.confidence,evidence=list(v.evidence)) for k,v in self.signals.items()},
            quality_issues=list(self.quality_issues),outcome=self.outcome,observations=self.observations)


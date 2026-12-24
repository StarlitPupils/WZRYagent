"""Dimension providers are independent of the fusion model and game reader."""
from dataclasses import dataclass,asdict
from typing import Protocol
from .contracts import IDENTIFIER,finite,text

@dataclass(frozen=True)
class DimensionSpec:
    id:str
    label:str
    provider:str='signal'
    version:str='1'
    required:bool=True
    maximum_age_ms:int=1000
    unit:str='normalized_score'

    @classmethod
    def parse(cls,row):
        if not isinstance(row,dict):raise ValueError('Dimension definition must be an object')
        result=cls(**row)
        if not isinstance(result.id,str) or not IDENTIFIER.fullmatch(result.id):raise ValueError('Invalid dimension id')
        text(result.label,'dimension label',64);text(result.provider,'provider',64);text(result.version,'dimension version',64)
        if type(result.required) is not bool or type(result.maximum_age_ms) is not int or not 1<=result.maximum_age_ms<=60000:raise ValueError('Invalid dimension requirement/age')
        if result.unit!='normalized_score':raise ValueError('Fusion boundary expects an explicitly normalized -1..1 score')
        return result

@dataclass(frozen=True)
class DimensionResult:
    value:float|None
    status:str
    confidence:float|None=None
    evidence:tuple[str,...]=()
    reason:str|None=None

    def checked(self):
        if self.status not in ('valid','unknown','stale','unavailable','error'):raise ValueError('Invalid dimension status')
        if self.status=='valid' and (not finite(self.value) or not -1<=self.value<=1):raise ValueError('Valid dimension needs normalized finite score')
        if self.status!='valid' and self.value is not None:raise ValueError('Unavailable dimension must remain unknown')
        if self.confidence is not None and (not finite(self.confidence) or not 0<=self.confidence<=1):raise ValueError('Invalid dimension confidence')
        if len(self.evidence)>16 or any(not isinstance(e,str) or len(e)>256 for e in self.evidence):raise ValueError('Invalid dimension evidence')
        return self

class DimensionProvider(Protocol):
    def compute(self,snapshot,spec:DimensionSpec,now_ms:int)->DimensionResult:...

class SignalProvider:
    def compute(self,snapshot,spec,now_ms):
        signal=snapshot.signals.get(spec.id)
        if signal is None or signal.value is None:return DimensionResult(None,'unknown',reason='signal_missing_or_unknown')
        if not 0<=now_ms-signal.observed_at_ms<=spec.maximum_age_ms:return DimensionResult(None,'stale',reason='signal_outside_observation_window')
        return DimensionResult(signal.value,'valid',signal.confidence,signal.evidence)

class DimensionRegistry:
    def __init__(self):self.providers={'signal':SignalProvider()}
    def register(self,name,provider):
        text(name,'provider',64)
        if name in self.providers:raise ValueError('Provider already registered')
        self.providers[name]=provider
    def evaluate(self,snapshot,spec,now_ms):
        provider=self.providers.get(spec.provider)
        if provider is None:return DimensionResult(None,'unavailable',reason='provider_not_registered')
        try:return provider.compute(snapshot,spec,now_ms).checked()
        except Exception:return DimensionResult(None,'error',reason='provider_failed_validation')


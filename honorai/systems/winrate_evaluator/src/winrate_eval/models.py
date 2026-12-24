"""Pluggable fusion. Demonstration coefficients never claim calibrated win rates."""
from dataclasses import dataclass,field
import math
from typing import Protocol
from .contracts import finite,fingerprint

@dataclass(frozen=True)
class ModelOutput:
    probability_a:float|None
    model_id:str
    calibrated:bool=False
    calibration_reference:str|None=None
    contributions:dict[str,float]=field(default_factory=dict)
    uncertainty:dict|None=None

    def checked(self):
        if self.probability_a is not None and (not finite(self.probability_a) or not 0<=self.probability_a<=1):raise ValueError('Invalid model probability')
        if not isinstance(self.model_id,str) or not 0<len(self.model_id)<=128 or type(self.calibrated) is not bool:raise ValueError('Invalid model identity')
        if self.calibrated and (self.probability_a is None or not isinstance(self.calibration_reference,str) or not 0<len(self.calibration_reference)<=512):raise ValueError('Calibration reference required')
        if any(not isinstance(k,str) or not finite(v) for k,v in self.contributions.items()):raise ValueError('Invalid contribution')
        if self.uncertainty is not None:raise ValueError('Uncertainty intervals require a separately implemented calibrated protocol')
        return self

class InferenceBackend(Protocol):
    version_id:str
    def predict(self,dimensions,snapshot)->ModelOutput:...

class NoModel:
    version_id='none'
    def predict(self,dimensions,snapshot):return ModelOutput(None,'none')

class ExperimentalLinearFusion:
    def __init__(self,coefficients,bias=0.):
        if not isinstance(coefficients,dict) or not coefficients or any(not finite(v) or abs(v)>100 for v in coefficients.values()) or not finite(bias) or abs(bias)>100:
            raise ValueError('Bounded finite experimental fusion coefficients required')
        self.weights=dict(coefficients);self.bias=bias
        self.id='experimental-linear:'+fingerprint(dict(coefficients=coefficients,bias=bias))[:16]
        self.version_id=self.id
    def predict(self,dimensions,snapshot):
        if any(k not in dimensions or dimensions[k].status!='valid' for k in self.weights):return ModelOutput(None,self.id)
        contributions={k:self.weights[k]*dimensions[k].value for k in self.weights}
        logit=max(-40.,min(40.,self.bias+sum(contributions.values())))
        return ModelOutput(1/(1+math.exp(-logit)),self.id,contributions=contributions)

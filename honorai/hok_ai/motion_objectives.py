"""Circular auxiliary costs and past-to-future motion-event supervision.

Hard direction labels and evaluation denominators are unchanged. A one-bin
label change alone is not proof of physical turning or quantization jitter.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .motion_corrector import MotionCorrector,previous_classes,direction_summary

EVENT_SCHEMA='observer-motion-event-residual-v1'
EVENT_NAMES=('remain_stopped','start_moving','straight','small_turn','large_turn','stop_moving')


def motion_events(previous,truth):
    known=(previous>=0)&(truth>=0);moving=(previous<16)&(truth<16)
    steps=torch.minimum((truth-previous).abs(),16-(truth-previous).abs())
    target=torch.full_like(truth,-1)
    target=torch.where(known&(previous==16)&(truth==16),0,target)
    target=torch.where(known&(previous==16)&(truth<16),1,target)
    target=torch.where(known&moving&(steps==0),2,target)
    target=torch.where(known&moving&(steps>0)&(steps<=2),3,target)
    target=torch.where(known&moving&(steps>2),4,target)
    return torch.where(known&(previous<16)&(truth==16),5,target)


def circular_cost(logits,truth):
    """Expected normalized angle cost; stationary errors cost one.

    Unknown supervision contributes exactly zero. Stop has its own class,
    outside the circular ring of sixteen moving directions.
    """
    classes=torch.arange(17,device=logits.device)[None,:];t=truth[:,None]
    distance=(classes-t).abs();steps=torch.minimum(distance,16-distance)
    cost=steps.float()/8
    cost=torch.where((classes==16)|(t==16),torch.ones_like(cost),cost)
    cost=torch.where(classes==t,torch.zeros_like(cost),cost)
    return (logits.softmax(-1)*cost).sum(-1)*(truth>=0)


def event_class_weights(target,weights):
    """Call with train examples only; missing event classes stay untrained."""
    masses=torch.stack([weights[target==i].sum() for i in range(6)])
    available=masses>0;result=torch.zeros_like(masses)
    if available.any():
        result[available]=(masses.sum()/(available.sum()*masses[available])).clamp(.25,4.)
        result*=masses.sum()/(result*masses).sum().clamp_min(1e-8)
    return result


class EventMotionCorrector(MotionCorrector):
    def __init__(self):
        super().__init__();self.events=nn.Linear(64,6)

    def forward_with_events(self,features,roles,teacher_logits):
        base=teacher_logits.detach().float();features=features.detach().float()
        previous=previous_classes(features);prior=F.one_hot(previous.clamp_min(0),17).float()*(previous>=0)[:,None]
        strength=F.softplus(self.prior_strength)[(previous==16).long()]
        x=torch.cat((features,F.log_softmax(base,-1),self.role(roles[:,0]),self.hero(roles[:,1])),-1)
        hidden=self.residual[:-1](x)
        return base+prior*strength[:,None]+self.residual[-1](hidden),self.events(hidden)

    def forward(self,features,roles,teacher_logits):return self.forward_with_events(features,roles,teacher_logits)[0]


def scene_scores(truth,prediction,previous,heroes):
    truth=torch.as_tensor(truth);previous=torch.as_tensor(previous);targets=motion_events(previous,truth).numpy()
    import numpy as np
    truth=truth.numpy();prediction=np.asarray(prediction);previous=previous.numpy();heroes=np.asarray(heroes)
    return {name:direction_summary(truth[targets==i],prediction[targets==i],previous[targets==i],heroes[targets==i])['all']
            for i,name in enumerate(EVENT_NAMES)}

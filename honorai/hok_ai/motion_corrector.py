"""Small offline direction residual; never dispatches or updates its frozen teacher."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA='observer-motion-residual-v1'


def enrich_owned_samples(rows,events,*,chunk_size=8192):
    """Use the canonical effect derivation, bounded copies, and owned dictionaries.

    This does not change the extraction implementation or invalidate historical
    evidence caches. Each chunk sees the complete, unchanged event history.
    """
    from .bot_skill_effects import enrich_samples
    for start in range(0,len(rows),chunk_size):
        chunk=rows[start:start+chunk_size]
        for row,derived in zip(chunk,enrich_samples(chunk,events)):row.update(derived)
    return rows


def previous_classes(features):
    """Last completed transition only; unknown stays -1, not stopped."""
    motion=features[...,136:144]
    angle=torch.round(torch.atan2(motion[...,1],motion[...,0])*16/math.tau).long()%16
    direction=torch.where(motion[...,2]>0.5,16,angle)
    return torch.where(motion[...,3]>0.5,direction,-1)


class MotionCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.hero=nn.Embedding(1024,16);self.role=nn.Embedding(6,8)
        self.residual=nn.Sequential(nn.Linear(185,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,17))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
        self.prior_strength=nn.Parameter(torch.full((2,),math.log(math.expm1(1.5))))

    def forward(self,features,roles,teacher_logits):
        # Detach even if a caller accidentally supplies a trainable teacher.
        base=teacher_logits.detach().float();features=features.detach().float()
        prev=previous_classes(features);known=prev>=0
        prior=F.one_hot(prev.clamp_min(0),17).float()*known[:,None]
        strength=F.softplus(self.prior_strength)[(prev==16).long()]
        x=torch.cat((features,F.log_softmax(base,-1),self.role(roles[:,0]),self.hero(roles[:,1])),-1)
        return base+prior*strength[:,None]+self.residual(x)


def direction_summary(truth,predicted,previous,hero_ids):
    """Keep comparable denominators and report changed-direction recall separately."""
    truth,predicted,previous,hero_ids=map(np.asarray,(truth,predicted,previous,hero_ids))
    def score(mask):
        valid=mask&(truth>=0);paired=valid&(previous>=0);changed=paired&(truth!=previous)
        moving=valid&(truth<16);steps=np.minimum(abs(predicted-truth),16-abs(predicted-truth))
        angles=np.where(predicted==16,180.,steps*22.5)
        return dict(windows=int(mask.sum()),labeled=int(valid.sum()),paired=int(paired.sum()),
            accuracy=float((predicted[valid]==truth[valid]).mean()) if valid.any() else None,
            paired_accuracy=float((predicted[paired]==truth[paired]).mean()) if paired.any() else None,
            baseline_accuracy=float((previous[paired]==truth[paired]).mean()) if paired.any() else None,
            changed=int(changed.sum()),changed_correct=int((predicted[changed]==truth[changed]).sum()),
            change_accuracy=float((predicted[changed]==truth[changed]).mean()) if changed.any() else None,
            moving_angle_error_degrees=float(angles[moving].mean()) if moving.any() else None,
            persistence_mistakes=int((paired&(previous==truth)&(predicted!=truth)).sum()),
            corrected_changes=int((changed&(predicted==truth)).sum()))
    all_rows=np.ones(len(truth),dtype=bool)
    return dict(all=score(all_rows),by_hero={str(int(h)):score(hero_ids==h) for h in np.unique(hero_ids)})


def promotion_check(candidate,teacher):
    """Predeclared offline checks; passing still grants no device control."""
    c,t=candidate['all'],teacher['all'];reasons=[]
    if c['paired_accuracy'] is None or c['paired_accuracy']<=c['baseline_accuracy']:
        reasons.append('does_not_exceed_previous_direction_baseline')
    if c['changed_correct']<0.9*t['changed_correct']:
        reasons.append('retains_less_than_90_percent_teacher_correct_changes')
    if c['moving_angle_error_degrees'] is None or c['moving_angle_error_degrees']>t['moving_angle_error_degrees']:
        reasons.append('moving_angle_error_regressed')
    return dict(passed=not reasons,reasons=reasons,controls_device=False)

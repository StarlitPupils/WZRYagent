"""Guarded, discrete per-role CTDE IQL research update (never dispatches inputs).

Adaptation of https://arxiv.org/abs/2110.06169: twin target Q, expectile V,
Bellman backup and detached advantage-weighted actor extraction. The critic
conditions on team state and one role's action, not an invented joint action.
Other actors' unknown actions remain unknown. This is not on-policy MAPPO.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .bot_reward import ACTIONS


class CentralRoleValues(nn.Module):
    def __init__(self, outputs, width=256):
        super().__init__()
        if width not in (128,256,512):raise ValueError('Bounded critic width required')
        self.encoder=nn.Sequential(nn.Linear(128,width),nn.LayerNorm(width),nn.GELU())
        self.side=nn.Embedding(3,width,padding_idx=0)
        self.attention=nn.MultiheadAttention(width,4,batch_first=True,dropout=0.)
        self.role=nn.Embedding(5,32)
        self.head=nn.Sequential(nn.Linear(width+32,width),nn.GELU(),nn.Linear(width,outputs))

    def forward(self,entities,present,sides):
        shape=entities.shape[:-2];valid=present.reshape(-1,10).bool()
        tokens=self.encoder(entities.masked_fill(~present.bool()[...,None],0.).reshape(-1,10,128))
        tokens=tokens+self.side(sides.reshape(-1,10))
        safe=valid.clone();safe[:,0]|=~safe.any(-1)
        attended,_=self.attention(tokens,tokens,tokens,key_padding_mask=~safe,need_weights=False)
        pooled=((tokens+attended)*valid[...,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        role=self.role(torch.arange(5,device=entities.device)).expand(len(tokens),5,-1)
        joined=torch.cat((pooled[:,None].expand(-1,5,-1),role),-1)
        return self.head(joined).reshape(*shape,5,-1)


def expectile_loss(residual,tau=.7):
    if not .5<tau<1:raise ValueError('Upper expectile must be between .5 and 1')
    return torch.where(residual>=0,tau,1-tau)*residual.square()


def bellman_target(reward,next_value,terminal,bootstrap_known,dt_ms,gamma=.99):
    if not 0<gamma<1 or not torch.isfinite(dt_ms).all() or not ((dt_ms>=80)&(dt_ms<=2000)).all():
        raise ValueError('Verified 80..2000 ms transitions required')
    return reward[...,None]+(gamma**(dt_ms/500))[...,None]*next_value*(~terminal[...,None]) * bootstrap_known


class OfflineIQL:
    def __init__(self,actor,*,width=256,lr=3e-4,tau=.7,beta=3.,polyak=.005):
        if not .5<tau<1 or not 0<beta<=10 or not 0<polyak<=.1 or not 1e-5<=lr<=1e-3:
            raise ValueError('Bounded IQL hyperparameters required')
        self.actor=actor;device=next(actor.parameters()).device
        self.q1=CentralRoleValues(len(ACTIONS),width).to(device)
        self.q2=CentralRoleValues(len(ACTIONS),width).to(device)
        self.value=CentralRoleValues(1,width).to(device)
        self.target1=copy.deepcopy(self.q1).requires_grad_(False)
        self.target2=copy.deepcopy(self.q2).requires_grad_(False)
        self.tau=tau;self.beta=beta;self.polyak=polyak;self.width=width
        self.optimizers=[torch.optim.AdamW(m.parameters(),lr=lr) for m in (self.value,self.q1,self.q2,self.actor)]

    def update(self,data,score,dt_ms,bootstrap_known,verification,*,allow_synthetic=False):
        synthetic=verification.get('origin')=='synthetic_test'
        required=('executed_action_identity_time_verified','reward_alignment_verified','coordinates_verified')
        if not (synthetic and allow_synthetic) and (verification.get('origin')!='verified_offline_executed_actions' or
                not all(verification.get(k) is True for k in required)):
            raise ValueError('IQL requires verified executed actions, rewards and coordinates; transition proxies are insufficient')
        if score.dtype!=torch.bool or bootstrap_known.dtype!=torch.bool or bootstrap_known.shape!=data['present'].shape:
            raise ValueError('Explicit scoring and successor-identity masks required')
        known=data['action_known']&data['present']&score[...,None]
        # An unreadable successor is not a terminal state with zero value.
        known &= bootstrap_known | data['terminal'][...,None]
        if not known.any():raise ValueError('No verified executed actions')
        used=known.any(-1)
        if not torch.isfinite(dt_ms[used]).all() or not ((dt_ms[used]>=80)&(dt_ms[used]<=2000)).all():
            raise ValueError('Verified 80..2000 ms transitions required')
        if not torch.isfinite(data['reward']).all():raise ValueError('Nonfinite reward')
        args=(data['entities'],data['entity_present'],data['entity_side'])
        following=(data['next_entities'],data['next_entity_present'],data['next_entity_side'])
        # Unknown labels are never gathered, even if their stored integer is invalid.
        actions=data['actions'].masked_fill(~known,0)
        if ((actions[known]<0)|(actions[known]>=len(ACTIONS))).any():raise ValueError('Invalid known action')
        with torch.no_grad():
            q=torch.minimum(self.target1(*args),self.target2(*args)).gather(-1,actions[...,None]).squeeze(-1)
        value=self.value(*args).squeeze(-1)
        vl=expectile_loss(q[known]-value[known],self.tau).mean()
        self._step(self.value,self.optimizers[0],vl)
        with torch.no_grad():
            future=self.value(*following).squeeze(-1)
            target=bellman_target(data['reward'],future,data['terminal'],bootstrap_known,
                                  torch.where(used,dt_ms,torch.full_like(dt_ms,500)))
        qloss=[]
        for model,optimizer in zip((self.q1,self.q2),self.optimizers[1:3]):
            selected=model(*args).gather(-1,actions[...,None]).squeeze(-1)
            loss=F.mse_loss(selected[known],target[known]);self._step(model,optimizer,loss);qloss.append(float(loss.detach()))
        with torch.no_grad():
            advantage=q-self.value(*args).squeeze(-1)
            weights=(self.beta*advantage[known]).clamp(-20,math.log(100.)).exp()
        output=self.actor(data['local'],data['present'],*args)
        nll=F.cross_entropy(output['action'][known],actions[known],reduction='none')
        # Preserve absolute bounded IQL weights; no max over unobserved actions.
        actor_loss=(weights*nll).mean()
        self._step(self.actor,self.optimizers[3],actor_loss)
        with torch.no_grad():
            for target_net,current in ((self.target1,self.q1),(self.target2,self.q2)):
                for target_param,current_param in zip(target_net.parameters(),current.parameters()):
                    target_param.lerp_(current_param,self.polyak)
        return dict(algorithm='offline_role_conditioned_CTDE_IQL',known_actions=int(known.sum()),
            value_expectile_loss=float(vl.detach()),q_losses=qloss,actor_loss=float(actor_loss.detach()),
            advantage_weight_mean=float(weights.mean()),advantage_weight_max=float(weights.max()),
            synthetic_test_only=synthetic,controls_device=False,on_policy_MAPPO_performed=False,
            win_rate_improvement_verified=False)

    def checkpoint(self):
        return dict(schema='native-offline-role-iql-v1',width=self.width,tau=self.tau,beta=self.beta,polyak=self.polyak,
            networks={k:getattr(self,k).state_dict() for k in ('actor','q1','q2','value','target1','target2')},
            optimizers=[o.state_dict() for o in self.optimizers],controls_device=False)

    def restore(self,checkpoint):
        if checkpoint.get('schema')!='native-offline-role-iql-v1' or any(checkpoint.get(k)!=getattr(self,k) for k in ('width','tau','beta','polyak')):
            raise ValueError('IQL checkpoint architecture/hyperparameters mismatch')
        if set(checkpoint['networks'])!={'actor','q1','q2','value','target1','target2'}:
            raise ValueError('Incomplete IQL network checkpoint')
        for name,state in checkpoint['networks'].items():
            getattr(self,name).load_state_dict(state)
        for optimizer,state in zip(self.optimizers,checkpoint['optimizers'],strict=True):optimizer.load_state_dict(state)

    @staticmethod
    def _step(model,optimizer,loss):
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite IQL loss')
        optimizer.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()

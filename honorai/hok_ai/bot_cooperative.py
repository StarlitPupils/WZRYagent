"""Shared recurrent actors, a centralized team critic, and guarded MAPPO updates.

Historical rule trajectories use the separate offline training entry. They are
never accepted here as on-policy samples merely because actions were executed.
"""
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical
from .bot_reward import ACTIONS
from .bot_team import MACROS

MODEL_SCHEMA='native-five-role-ctde-gru-v1'


class CooperativeActorCritic(nn.Module):
    def __init__(self,hidden=128):
        super().__init__();self.hidden=hidden
        self.local_encoder=nn.Sequential(nn.Linear(128,96),nn.ReLU())
        self.role=nn.Embedding(5,16);self.memory=nn.GRUCell(112,hidden)
        self.scale=nn.Embedding(5,hidden);self.offset=nn.Embedding(5,hidden)
        nn.init.zeros_(self.scale.weight);nn.init.zeros_(self.offset.weight)
        self.action=nn.Linear(hidden,len(ACTIONS));self.direction=nn.Linear(hidden,16);self.macro=nn.Linear(hidden,len(MACROS))
        self.entity_encoder=nn.Sequential(nn.Linear(128,64),nn.ReLU());self.side=nn.Embedding(3,64,padding_idx=0)
        self.attention=nn.MultiheadAttention(64,4,batch_first=True,dropout=0.)
        self.norm=nn.LayerNorm(64);self.value=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))

    def critic(self,entities,present,sides):
        shape=entities.shape[:-2]
        tokens=self.entity_encoder(entities.reshape(-1,10,128))+self.side(sides.reshape(-1,10))
        valid=present.reshape(-1,10);safe=valid.clone();safe[:,0]|=~safe.any(dim=-1)
        attended,_=self.attention(tokens,tokens,tokens,key_padding_mask=~safe,need_weights=False)
        encoded=self.norm(tokens+attended)
        pooled=(encoded*valid[...,None]).sum(dim=1)/valid.sum(dim=1,keepdim=True).clamp_min(1)
        return self.value(pooled).reshape(shape)

    def actor_sequence(self,local,present,state=None):
        """Shared actor only. Each role slot keeps its own recurrent state."""
        if local.ndim!=4 or local.shape[-2:]!=(5,128) or present.shape!=local.shape[:-1]:raise ValueError('Expected [batch,time,5,128] local observations')
        batch,steps=local.shape[:2];roles=torch.arange(5,device=local.device)
        features=self.local_encoder(local);embedded=self.role(roles).expand(batch,steps,5,-1)
        encoded=torch.cat((features,embedded),dim=-1)
        memory=local.new_zeros((batch,5,self.hidden)) if state is None else state
        output=[]
        for t in range(steps):
            alive=present[:,t,:,None]
            memory=self.memory(encoded[:,t].reshape(-1,112),(memory*alive).reshape(-1,self.hidden)).reshape(batch,5,self.hidden)*alive
            output.append(memory*(1+self.scale(roles).tanh())+self.offset(roles))
        hidden=torch.stack(output,dim=1)
        return {'action':self.action(hidden),'direction':self.direction(hidden),'macro':self.macro(hidden),
            'state':memory}

    def forward(self,local,present,entities,entity_present,entity_side,state=None):
        actors=self.actor_sequence(local,present,state)
        return {**actors,'value':self.critic(entities,entity_present,entity_side)}


def model_hash(model):
    digest=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(str(tensor.dtype).encode());digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def joint_statistics(output,actions,directions,macros,availability,direction_used,macro_used):
    if availability.shape!=output['action'].shape or availability.dtype!=torch.bool or not availability.any(dim=-1).all():raise ValueError('Every policy distribution requires a valid action mask')
    action=Categorical(logits=output['action'].masked_fill(~availability,-1e9))
    direction=Categorical(logits=output['direction']);macro=Categorical(logits=output['macro'])
    logp=action.log_prob(actions)+direction.log_prob(directions)*direction_used+macro.log_prob(macros)*macro_used
    entropy=action.entropy()+direction.entropy()*direction_used+macro.entropy()*macro_used
    return logp,entropy


def generalized_advantage(reward,value,next_value,terminal,continuation,dt_ms,gamma=.99,lam=.95):
    if not 0<gamma<1 or not 0<lam<=1 or any(t.shape!=reward.shape for t in (value,next_value,terminal,continuation,dt_ms)):
        raise ValueError('Consistent team reward/value/clock arrays required')
    if not all(torch.isfinite(t).all() for t in (reward,value,next_value,dt_ms)) or not ((dt_ms>=80)&(dt_ms<=2000)).all():raise ValueError('Invalid GAE clocks/values')
    discount=gamma**(dt_ms/500);result=torch.zeros_like(reward);tail=torch.zeros_like(reward[:,0])
    for t in range(reward.shape[1]-1,-1,-1):
        live=~terminal[:,t]
        delta=reward[:,t]+discount[:,t]*next_value[:,t]*live-value[:,t]
        tail=delta+discount[:,t]*lam*live*continuation[:,t]*tail;result[:,t]=tail
    return result,result+value


def mappo_update(model,behavior,rollout,*,epochs=2,lr=3e-4,clip=.2,allow_synthetic=False):
    """Only policy-versioned, recomputable joint log-probabilities are eligible."""
    origin=rollout.get('origin')
    if origin!='online_policy_controlled' and not (allow_synthetic and origin=='synthetic_test'):
        raise ValueError('Rule/offline replay is not an on-policy MAPPO rollout')
    if rollout.get('joint_match_verified') is not True or rollout.get('behavior_sha256')!=model_hash(behavior):
        raise ValueError('Verified joint match and exact behavior checkpoint required')
    if not 1<=epochs<=20 or not 0<clip<1:raise ValueError('Bounded MAPPO update required')
    if model_hash(model)!=model_hash(behavior):raise ValueError('Start update from the sampled behavior policy')
    x=rollout['data'];mask=rollout['policy_used']&x['present']&~rollout['safety_overridden']
    if not mask.any():raise ValueError('No unchanged policy-controlled actions')
    if (rollout['direction_used']&~mask).any() or (rollout['macro_used']&~mask).any():raise ValueError('Auxiliary log-probabilities refer to unexecuted policy components')
    availability=rollout['availability']
    if not availability.gather(-1,rollout['actions'][...,None]).squeeze(-1)[mask].all():raise ValueError('Executed action violates behavior mask')
    behavior.eval();model.train()
    with torch.no_grad():
        old=behavior(x['local'],x['present'],x['entities'],x['entity_present'],x['entity_side'])
        logp,_=joint_statistics(old,rollout['actions'],rollout['directions'],rollout['macros'],availability,rollout['direction_used'],rollout['macro_used'])
        if not torch.allclose(logp[mask],rollout['old_logp'][mask],atol=1e-5,rtol=1e-5):raise ValueError('Behavior joint log-probability mismatch')
        if not torch.allclose(old['value'],rollout['old_value'],atol=1e-5,rtol=1e-5):raise ValueError('Behavior centralized value mismatch')
        next_value=behavior.critic(x['next_entities'],x['next_entity_present'],x['next_entity_side'])
        advantage,returns=generalized_advantage(x['reward'],old['value'],next_value,x['terminal'],rollout['continuation'],rollout['dt_ms'])
        shared=advantage[...,None].expand_as(logp);known=shared[mask]
        shared=(shared-known.mean())/known.std(unbiased=False).clamp_min(1e-6)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr);history=[]
    for _ in range(epochs):
        output=model(x['local'],x['present'],x['entities'],x['entity_present'],x['entity_side'])
        current,entropy=joint_statistics(output,rollout['actions'],rollout['directions'],rollout['macros'],availability,rollout['direction_used'],rollout['macro_used'])
        ratio=(current-rollout['old_logp']).clamp(-20,20).exp()
        actor=-torch.minimum(ratio*shared,ratio.clamp(1-clip,1+clip)*shared)[mask].mean()
        clipped=rollout['old_value']+(output['value']-rollout['old_value']).clamp(-clip,clip)
        critic=torch.maximum(F.smooth_l1_loss(output['value'],returns,reduction='none'),F.smooth_l1_loss(clipped,returns,reduction='none')).mean()
        loss=actor+.5*critic-.01*entropy[mask].mean()
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite cooperative PPO loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
        history.append(float(loss.detach()))
    return {'algorithm':'masked_joint_component_MAPPO','updates':len(history),'loss':history,
        'synthetic_test_only':origin=='synthetic_test','deployment':'shadow_only','controls_device':False,
        'behavior_sha256':rollout['behavior_sha256'],'after_sha256':model_hash(model)}

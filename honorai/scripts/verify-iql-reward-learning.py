"""Synthetic terminal bandit proof, NOT Honor of Kings training/evaluation."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import torch
from hok_ai.bot_cooperative import CooperativeActorCritic
from hok_ai.offline_iql import OfflineIQL
from hok_ai.atomic_json import save


def main():
    torch.set_num_threads(2);torch.manual_seed(23)
    learner=OfflineIQL(CooperativeActorCritic(),width=128,lr=1e-3)
    n=32;data=dict(local=torch.zeros(n,1,5,128),present=torch.ones(n,1,5,dtype=torch.bool),
        entities=torch.zeros(n,1,10,128),entity_present=torch.ones(n,1,10,dtype=torch.bool),
        entity_side=torch.ones(n,1,10,dtype=torch.long),next_entities=torch.zeros(n,1,10,128),
        next_entity_present=torch.ones(n,1,10,dtype=torch.bool),next_entity_side=torch.ones(n,1,10,dtype=torch.long),
        actions=torch.zeros(n,1,5,dtype=torch.long),action_known=torch.zeros(n,1,5,dtype=torch.bool),
        reward=torch.zeros(n,1),terminal=torch.ones(n,1,dtype=torch.bool))
    data['action_known'][:,:,0]=True;data['actions'][n//2:,:,0]=1;data['reward'][:n//2]=-1.;data['reward'][n//2:]=1.
    def probability():
        with torch.no_grad():
            return float(learner.actor(data['local'][:1],data['present'][:1],data['entities'][:1],
                data['entity_present'][:1],data['entity_side'][:1])['action'].softmax(-1)[0,0,0,1])
    before=probability();started=time.perf_counter();history=[]
    for i in range(80):
        r=learner.update(data,torch.ones(n,1,dtype=torch.bool),torch.full((n,1),500.),
            torch.zeros(n,1,5,dtype=torch.bool),{'origin':'synthetic_test'},allow_synthetic=True)
        if i%10==9:history.append(dict(update=i+1,positive_action_probability=probability(),**r))
    after=probability();passed=after>.8 and after>before+.5
    output=ROOT/'runs/observer-scaling-20261023/iql-synthetic-verification.json'
    save(output,dict(schema='synthetic-iql-bandit-verification-v1',passed=passed,
        synthetic_only=True,game_data_used=False,professional_strength_verified=False,
        demonstration_action_frequencies=[.5,.5],rewards=[-1.,1.],updates=80,
        positive_action_probability_before=before,positive_action_probability_after=after,
        elapsed_seconds=time.perf_counter()-started,history=history,controls_device=False))
    print(dict(passed=passed,before=before,after=after,output=str(output)))
    if not passed:raise RuntimeError('Reward preference learning failed')


if __name__=='__main__':main()

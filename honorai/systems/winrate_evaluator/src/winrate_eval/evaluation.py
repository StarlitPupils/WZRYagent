"""Offline calibration metrics; one sample per match in a given evaluation slice."""
import math,random
from .contracts import finite

def match_splits(match_ids,seed=19):
    ids=sorted(set(match_ids))
    if len(ids)<6:raise ValueError('At least six matches for disjoint train/calibration/test groups')
    random.Random(seed).shuffle(ids);n=max(1,len(ids)//5)
    return dict(train=ids[2*n:],calibration=ids[:n],test=ids[n:2*n])

def probability_metrics(records,bins=10):
    if type(bins) is not int or not 2<=bins<=100:raise ValueError('Calibration bins must be 2..100')
    seen=set();pairs=[]
    for row in records:
        match=row.get('match_id');p=row.get('probability_a');outcome=row.get('winner')
        if not isinstance(match,str) or not match or match in seen:raise ValueError('One sample per unique match required for this evaluation slice')
        if not finite(p) or not 0<=p<=1 or outcome not in ('a','b') or row.get('outcome_verified') is not True:
            raise ValueError('Finite probabilities and verified binary outcomes required')
        seen.add(match);pairs.append((float(p),float(outcome=='a')))
    if not pairs:return dict(samples=0,matches=0,brier=None,log_loss=None,ece=None,reliability=[])
    n=len(pairs);brier=sum((p-y)**2 for p,y in pairs)/n
    loss=-sum(y*math.log(max(1e-12,p))+(1-y)*math.log(max(1e-12,1-p)) for p,y in pairs)/n
    groups=[[] for _ in range(bins)]
    for p,y in pairs:groups[min(bins-1,int(p*bins))].append((p,y))
    reliability=[];ece=0.
    for index,group in enumerate(groups):
        if not group:continue
        mean=sum(p for p,y in group)/len(group);rate=sum(y for p,y in group)/len(group);ece+=len(group)/n*abs(mean-rate)
        reliability.append(dict(bin=index,samples=len(group),mean_probability=mean,observed_rate=rate))
    return dict(samples=n,matches=n,brier=brier,log_loss=loss,ece=ece,reliability=reliability,model_validated=False)


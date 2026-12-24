"""Compare a native 128-feature feed-forward baseline and causal GRU, offline only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from hok_ai.bot_candidate_eval import combined_caches,fit,validation_score
from hok_ai.bot_recurrent_candidate import fit_recurrent,rich_rows
from hok_ai.training_resources import lower_training_priority,training_budget
from hok_ai.torch_device import training_device
from hok_ai.bot_recording import save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-list',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--epochs',type=int,default=60);parser.add_argument('--seed',type=int,default=20261020)
    args=parser.parse_args();device=training_device(args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'resource-policy.json',{'priority':lower_training_priority(),'budget':training_budget(args.source,device)})
    raw=args.cache_list.read_bytes();cache_list=json.loads(raw)
    if not isinstance(cache_list,list) or not cache_list or not all(isinstance(p,str) for p in cache_list):
        raise ValueError('Cache list must contain distinct verified cache directories')
    streams,provenance=combined_caches(cache_list);streams,excluded=rich_rows(streams)
    save(args.output/'cache-provenance.json',{'cache_list_sha256':hashlib.sha256(raw).hexdigest(),
        'caches':provenance,'excluded_without_rich_features':excluded})
    reports={}
    for name,trainer in (('feed_forward_128',fit),('causal_gru_256',fit_recurrent)):
        budget=training_budget(args.source,device)
        if not budget['ready']:
            save(args.output/'status.json',{'status':'deferred_for_resources','next_model':name,**budget});return
        save(args.output/'status.json',{'status':'training','model':name,'unix_s':time.time()})
        kwargs={'feature_mode':'rich'} if name=='feed_forward_128' else {}
        reports[name]=trainer(streams,args.output/name,device=args.device,epochs=args.epochs,seed=args.seed,**kwargs)
    if reports['feed_forward_128']['split']!=reports['causal_gru_256']['split']:
        raise ValueError('Comparison split differs')
    summary={'schema':'native-causal-gru-comparison-v1','same_rows_and_purged_time_splits':True,
        'seed':args.seed,'epochs_requested':args.epochs,'models':{name:{'parameters':r['model_parameters'],
            'training_s':r['training_s'],'best_epoch':r['best_epoch'],'samples':r['samples'],
            'validation_score':validation_score(r['after']['validation']),
            'test':r['after']['test'],'rejection_reasons':r['rejection_reasons']} for name,r in reports.items()},
        'preferred_by_validation':min(reports,key=lambda name:validation_score(reports[name]['after']['validation'])),
        'deployment':'shadow_only','native_mappo_verified':False,'independent_match_evaluation':False}
    save(args.output/'comparison.json',summary)
    save(args.output/'status.json',{'status':'completed','unix_s':time.time(),'deployment':'shadow_only'})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

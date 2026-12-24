"""Compare legacy and expanded inputs on identical rows and multiple random seeds."""
import argparse
import json
from pathlib import Path
import statistics

from .bot_candidate_eval import combined_caches,fit,validation_score
from .bot_reward import ACTIONS


def mean_known(values):
    known=[value for value in values if value is not None]
    return statistics.mean(known) if known else None


def compare(caches,output,*,device='cuda',epochs=80,seeds=(20261019,20261020,20261021)):
    streams,provenance=combined_caches(caches)
    return compare_streams(streams,output,device=device,epochs=epochs,seeds=seeds,provenance=provenance)


def compare_streams(streams,output,*,device='cuda',epochs=80,seeds=(20261019,20261020,20261021),provenance=()):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    reports={}
    for mode in ('legacy','rich'):
        reports[mode]=[]
        for seed in seeds:
            report=fit(streams,output/f'{mode}-{seed}',device=device,epochs=epochs,feature_mode=mode,seed=seed)
            reports[mode].append(report)
    summary={}
    for mode,rows in reports.items():
        summary[mode]={'mean_validation_score':statistics.mean(validation_score(r['after']['validation']) for r in rows),
            'parameters':rows[0]['model_parameters'],'feature_dimensions':rows[0]['feature_dimensions'],
            'test':{key:mean_known(r['after']['test'][key] for r in rows)
                    for key in ('action_accuracy','macro_recall','direction_nll','direction_mean_angle_error_deg','value_huber')},
            'test_action_recall':{action:statistics.mean(values) if values else None for action in ACTIONS
                for values in [[r['after']['test']['per_action'][action]['recall'] for r in rows
                                if r['after']['test']['per_action'][action]['recall'] is not None]]}}
    first=reports['legacy'][0]
    for rows in reports.values():
        for report in rows:
            if report['split']!=first['split'] or report['samples']!=first['samples']:
                raise ValueError('Feature comparison must use identical shared-time partitions')
    result={'schema':'native-feature-comparison-v1','seeds':list(seeds),'samples':first['samples'],
            'same_transitions_and_split':True,'cache_provenance':provenance,'summary':summary,
            'preferred_features_by_mean_validation':min(summary,key=lambda k:summary[k]['mean_validation_score']),
            'selection_uses_test':False,'deployment_approved':False,'deployment':'shadow_only',
            'independent_match_evaluation':False,'win_rate_improvement_verified':False}
    (output/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-cache',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--epochs',type=int,default=80)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda');args=parser.parse_args()
    report=compare(args.data_cache,args.output,device=args.device,epochs=args.epochs)
    print(json.dumps({key:report[key] for key in ('samples','summary','preferred_features_by_mean_validation','deployment')},indent=2))


if __name__=='__main__':main()

"""Learn both-camp heal/recall/summoner event proxies from native archives."""
import argparse
from collections import Counter
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.bot_utility import UtilityLearner


def learn(sources,output,verify=False):
    output.mkdir(parents=True,exist_ok=False);models={};reports=[]
    for i,source in enumerate(sources):
        cfg=json.loads((source/'config.json').read_text(encoding='utf-8'))
        for binding in cfg['agents']:
            if not binding.get('enabled'):continue
            name=binding['slot_id'];directory=source/name
            initial=directory/'initial-utility-model.npz'
            if verify and not initial.exists():raise ValueError('Archive predates live utility learning')
            model=UtilityLearner.load(initial) if verify else models.setdefault(name,UtilityLearner())
            model.reset();counts=Counter();bycamp=Counter();config_counts=Counter();frames=0;events=[]
            compressed=directory/'observations.jsonl.gz';journal=compressed if compressed.exists() else directory/'observations.jsonl'
            opener=gzip.open if journal.suffix=='.gz' else open
            with opener(journal,'rt',encoding='utf-8') as observations,(directory/'operations.jsonl').open(encoding='utf-8') as actions,\
                    (output/f'{i}-{name}-events.jsonl').open('x',encoding='utf-8') as labels:
                for a,b in zip_longest(observations,actions):
                    if a is None or b is None:raise ValueError('Observation/operation count mismatch')
                    frame=json.loads(a);action=json.loads(b);frames+=1
                    if action['label']['source_sequence']!=frame['sequence']:raise ValueError('Action source mismatch')
                    if not action.get('learning_active',True):model.reset();continue
                    if action.get('capture_reset'):model.reset()
                    for event in model.observe(frame):
                        events.append(event);counts[event['action']]+=1
                        bycamp[str(event['camp'])+':'+event['action']]+=1
                        config_counts[str(event['config_id'])]+=1
                        labels.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n')
            if verify:
                actual=[json.loads(s) for s in (directory/'utility-events.jsonl').read_text(encoding='utf-8').splitlines()]
                if actual!=events:raise ValueError('Live utility events differ on replay')
                saved=UtilityLearner.load(directory/'utility-model.npz')
                for key in ('weights','bias','samples','positives','opponent_positives'):np.testing.assert_array_equal(getattr(saved,key),getattr(model,key))
            reports.append({'source':str(source),'agent':name,'frames':frames,'events':dict(counts),
                            'events_by_camp':dict(bycamp),'events_by_skill_config':dict(config_counts),
                            'exact_live_replay_verified':verify,'model':model.report()})
            if verify:model.save(output/f'{i}-{name}-utility-model.npz')
    if not verify:
        for name,model in models.items():model.save(output/(name+'-utility-model.npz'))
    (output/'report.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(reports,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--verify',action='store_true')
    args=p.parse_args();learn(args.source,args.output,args.verify)

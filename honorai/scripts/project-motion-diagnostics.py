"""Publish a small local-dashboard view of a fully verified diagnostic report."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    r=json.loads((a.source/'summary.json').read_text(encoding='utf-8'))
    if r.get('validation_matches_existing_evaluation') is not True or r.get('optimizer_updates')!=0:
        raise ValueError('Verified read-only diagnostic required')
    groups=r['groups']['validation']
    def stats(g):
        c=g['counts']
        return dict(samples=c.get('paired',0),observations=c.get('observations',0),model_accuracy=g['paired_model_accuracy'],
            baseline_accuracy=g['baseline_accuracy'],model_minus_baseline=g['model_minus_baseline'],
            persistence_mistakes=c.get('baseline_correct_model_wrong',0),corrected_changes=c.get('baseline_wrong_model_correct',0))
    scenes=[dict(scene=k.split(':',1)[1],stats=stats(v)) for k,v in groups.items() if k.startswith('scene:')]
    pairs=[];pair_scenes={}
    for key,value in groups.items():
        if key.startswith('hero_role:'):
            _,hero,role=key.split(':');pair=hero+':'+role
            pairs.append(dict(key=pair,hero_id=int(hero),role_id=int(role),stats=stats(value)))
            prefix='hero_role_scene:'+pair+':'
            pair_scenes[pair]=[dict(scene=k[len(prefix):],stats=stats(v)) for k,v in groups.items() if k.startswith(prefix)]
    training_report=json.loads((Path(r['training'])/'latest-training.json').read_text(encoding='utf-8'))
    pair_index={p['key']:p for p in pairs}
    coverage=[dict(hero_id=hero,role_id=role,samples=pair_index.get(f'{hero}:{role}',{}).get('stats',{}).get('samples',0))
        for role,hero in enumerate(training_report.get('student_hero_ids',[]))]
    result=dict(schema='observer-motion-dashboard-v1',checkpoint_sha256=r['checkpoint_sha256'],
        checked_unix_s=r['checked_unix_s'],source_report=str((a.source/'summary.json').resolve()),
        professional_training_probe_windows=r['professional_training_probe_windows'],
        validation=dict(all=stats(groups['all']),hero_roles=sorted(pairs,key=lambda x:(x['hero_id'],x['role_id'])),scenes=scenes,hero_role_scenes=pair_scenes,fixed_roster_coverage=coverage),
        training_enabled=False,test_set_used_for_tuning=False)
    save(a.source/'dashboard-summary.json',result)
    print(json.dumps(dict(pairs=len(pairs),bytes=(a.source/'dashboard-summary.json').stat().st_size)))


if __name__=='__main__':main()

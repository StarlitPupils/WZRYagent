"""Audit frozen objective candidates by hero and scene on historical validation only."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
import numpy as np
import torch
from hok_ai.atomic_json import save
from hok_ai.motion_corrector import MotionCorrector,previous_classes,direction_summary
from hok_ai.motion_objectives import EventMotionCorrector,EVENT_SCHEMA,scene_scores
from hok_ai.bot_observer_training import checkpoint_digest

def read(path):return json.loads(Path(path).read_text('utf-8'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,required=True);p.add_argument('--experiments',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);device=torch.device('cuda');cache=a.cache/'frozen-direction-cache.npz';comparison=read(a.experiments/'comparison.json')
    if checkpoint_digest(cache)!=comparison['cache_sha256'] or comparison['test_inference_windows']!=0:raise ValueError('Frozen validation cache mismatch')
    with np.load(cache,allow_pickle=False) as data:
        ix=data['partition']==1;x=data['features'][ix];roles=data['roles'][ix];logits=data['teacher_logits'][ix];truth=data['labels'][ix]
    previous=previous_classes(torch.from_numpy(x)).numpy();heroes=roles[:,1];teacher_prediction=logits.argmax(-1)
    tensors=[torch.as_tensor(v,device=device) for v in (x,roles,logits)]
    reports=[]
    for entry in comparison['variants']:
        path=Path(entry['report']);r=read(path);checkpoint=path.parent/'candidate.pt'
        if checkpoint_digest(checkpoint)!=r['candidate_sha256']:raise ValueError('Candidate checkpoint changed')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model=(EventMotionCorrector() if state['schema']==EVENT_SCHEMA else MotionCorrector()).to(device)
        model.load_state_dict(state['model']);model.eval();predictions=[]
        with torch.no_grad():
            for start in range(0,len(x),2048):predictions.append(model(*(v[start:start+2048] for v in tensors)).argmax(-1).cpu().numpy())
        prediction=np.concatenate(predictions);actual=direction_summary(truth,prediction,previous,heroes)
        if actual['all']!=r['selected_validation']['all']:raise ValueError('Frozen candidate results did not reproduce exactly')
        reports.append(dict(name=entry['name'],parameters=r['parameters'],candidate_sha256=r['candidate_sha256'],
            base_checkpoint_sha256=r['base_checkpoint_sha256'],score=actual,scenes=scene_scores(truth,prediction,previous,heroes),
            by_hero_scenes={str(int(h)):scene_scores(truth[heroes==h],prediction[heroes==h],previous[heroes==h],heroes[heroes==h]) for h in np.unique(heroes)},
            promotion=r['promotion'],selected_epoch=r['selected_epoch']))
    baseline=direction_summary(truth,teacher_prediction,previous,heroes)
    result=dict(schema='motion-objective-audit-v1',base_checkpoint_sha256=reports[0]['base_checkpoint_sha256'],teacher=baseline,
        teacher_scenes=scene_scores(truth,teacher_prediction,previous,heroes),
        teacher_by_hero_scenes={str(int(h)):scene_scores(truth[heroes==h],teacher_prediction[heroes==h],previous[heroes==h],heroes[heroes==h]) for h in np.unique(heroes)},
        training_counts=read(a.experiments/'training-scene-counts.json'),models=reports,historical_validation_only=True,
        test_inference_windows=0,new_professional_validation_used=False,hard_direction_labels_changed=False,
        motion_bin_change_is_actual_turn_verified=False,controls_device=False,frozen_metrics_exactly_reproduced=True,checked_unix_s=time.time())
    if checkpoint_digest(cache)!=comparison['cache_sha256']:raise ValueError('Cache changed during audit')
    save(a.experiments/'dashboard-summary.json',result);print(json.dumps(dict(models=len(reports),heroes=len(np.unique(heroes)),windows=len(x),exact_reproduction=True)))

if __name__=='__main__':main()

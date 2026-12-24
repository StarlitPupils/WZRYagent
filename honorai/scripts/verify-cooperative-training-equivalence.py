"""CPU regression: unchanged default optimizer updates on an identical fixture."""
import importlib.util,json,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import torch
from hok_ai.bot_team_training import fit_team
from hok_ai.atomic_json import save
import test_cooperative_framework as fixture
OUT=ROOT/'runs/offline-cooperative-training-20261024'

def main():
    spec=importlib.util.spec_from_file_location('hok_ai.old_cooperative_training',OUT/'baseline-source/bot_team_training.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);fixture.write(root/'data',100)
        before=old.fit_team([root/'data'],root/'before',device='cpu',epochs=1,batch_size=8)
        after=fit_team([root/'data'],root/'after',device='cpu',epochs=1,batch_size=8)
        a=torch.load(root/'before/candidate.pt',map_location='cpu',weights_only=True)['model']
        b=torch.load(root/'after/candidate.pt',map_location='cpu',weights_only=True)['model']
        equal=all(torch.equal(a[key],b[key]) for key in a)
        report=dict(schema='cooperative-default-update-equivalence-v1',synthetic_fixture_only=True,default_weights_bit_identical=equal,
            samples_equal=before['samples']==after['samples'],default_selected_epoch_equal=before['best_epoch']==after['best_epoch'],game_inputs=0)
        report['passed']=all(report[k] for k in ('default_weights_bit_identical','samples_equal','default_selected_epoch_equal'))
        save(OUT/'default-update-equivalence.json',report);print(json.dumps(report))
        if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()

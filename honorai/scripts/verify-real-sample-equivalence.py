"""Lossless training-layout check on real, archived observations; no live input."""
import argparse,copy,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_text
from hok_ai.compact_samples import compact_row
from hok_ai.bot_observer_training import add_motion_history,make_windows,tensor_batch,ObserverPolicy,losses
from hok_ai.bot_skill_effects import enrich_samples


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rows',type=int,default=4096);a=p.parse_args()
    rows=[]
    with open_text(a.source) as stream:
        for line in stream:
            if not line.endswith('\n'):break
            rows.append(json.loads(line))
            if len(rows)>=a.rows:break
    compact=[compact_row(r) for r in rows]
    for old,new in zip(rows,compact):
        assert old=={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in new.items()}
    original=add_motion_history(enrich_samples(rows,[]));packed=add_motion_history(enrich_samples(compact,[]))
    windows=make_windows(original);assert windows==make_windows(packed)
    chosen=list(range(min(128,len(windows))));assert chosen
    x=tensor_batch(original,windows,chosen,torch.device('cpu'));y=tensor_batch(packed,windows,chosen,torch.device('cpu'))
    for old,new in zip(x,y):assert torch.equal(old,new)
    torch.manual_seed(20261021);first=ObserverPolicy();second=copy.deepcopy(first);first.eval();second.eval()
    before=first(*x[:4]);after=second(*y[:4])
    for old,new in zip(before,after):assert torch.equal(old,new)
    l=losses(before,x,torch.ones(7));r=losses(after,y,torch.ones(7));assert torch.equal(l,r);l.backward();r.backward()
    for old,new in zip(first.parameters(),second.parameters()):
        assert old.grad is None and new.grad is None or torch.equal(old.grad,new.grad)
    torch.optim.AdamW(first.parameters(),lr=3e-4).step();torch.optim.AdamW(second.parameters(),lr=3e-4).step()
    for old,new in zip(first.parameters(),second.parameters()):assert torch.equal(old,new)
    report={'source':str(a.source),'rows':len(rows),'hero_ids':sorted({r['hero_id'] for r in rows}),
        'windows':len(windows),'compared_batch_windows':len(chosen),'all_row_values_and_metadata_equal':True,
        'all_nine_tensor_fields_bit_exact':True,'network_predictions_loss_gradients_and_adamw_update_bit_exact':True,
        'raw_recordings_changed':False,'real_input_executed':False,'model_precision_changed':False,
        'full_training_run_equivalence_verified':False}
    a.output.parent.mkdir(parents=True,exist_ok=True);save(a.output,report);print(json.dumps(report))


if __name__=='__main__':main()

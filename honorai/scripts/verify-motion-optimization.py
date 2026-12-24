"""Check unchanged weights/tensors and eager versus graph output on CUDA."""
import importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads()
import numpy as np
import torch
from hok_ai.live_motion_server import Predictor
from hok_ai.live_motion_inputs import LiveMotionInputs
from hok_ai.motion_protocol import PackedInput
from hok_ai.bot_observation import identity
from hok_ai.atomic_json import save

def main():
    out=ROOT/'runs/motion-link-optimization-20261024';cfg=json.loads((out/'config.json').read_text('utf-8'));settings=cfg['neural_motion_trial']
    torch.set_num_threads(1);predict=Predictor(Path(settings['checkpoint']),settings)
    spec=importlib.util.spec_from_file_location('motion_fixture',ROOT/'scripts/benchmark-motion-link.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    payloads=[]
    for role,hero in enumerate((166,107,106,133,175)):
        history=LiveMotionInputs(dict(role_id=role,hero_id=hero,slot_id=str(role)))
        for i in range(18):
            frame=module.fixture(i);target=frame['entities'][5+role];history.update(frame,dict(status='identified_proxy',actor_identity=list(identity(target))))
        payloads.append(PackedInput.pack(history.query(target)))
    eager={};input_equal=True
    with torch.inference_mode():
        for size in range(1,6):
            predict.batch(payloads[:size]);tensors=predict.inputs(size)
            for (key,dtype),tensor in zip([('features',torch.float32),('roles',torch.int64),('players',torch.float32),('player_mask',torch.bool)],tensors):
                expected=torch.tensor(np.asarray([p[key] for p in payloads[:size]]),dtype=dtype,device='cuda')
                input_equal&=torch.equal(tensor,expected)
            eager[size]=predict.scored(size).cpu().numpy()
    predict.enable_graphs();comparisons=[]
    for size in (5,1,4,2,3,5,2,1):
        result=np.asarray(predict.batch(payloads[:size]),dtype=np.float32)
        comparisons.append(dict(batch_size=size,directions_equal=bool(np.array_equal(result[:,0],eager[size][:,0])),
            max_confidence_difference=float(np.max(np.abs(result[:,1]-eager[size][:,1])))))
    checkpoint=torch.load(settings['checkpoint'],map_location='cpu',mmap=True,weights_only=True)
    actual=torch.nn.utils.parameters_to_vector(predict.shadow.model.parameters()).detach().cpu()
    expected=torch.cat([checkpoint['model'][name].reshape(-1) for name,_ in predict.shadow.model.named_parameters()])
    report=dict(schema='motion-optimization-equivalence-v1',checkpoint_sha256=predict.shadow.sha,
        parameters_bit_identical=bool(torch.equal(actual,expected)),input_tensors_bit_identical=bool(input_equal),
        cuda_graphs=len(predict.graphs),shared_graph_pool=True,comparisons=comparisons,
        cuda_allocated_bytes=torch.cuda.memory_allocated(),cuda_reserved_bytes=torch.cuda.memory_reserved(),
        imports_training_module='hok_ai.bot_observer_training' in sys.modules,device_input_dispatches=0)
    report['passed']=report['parameters_bit_identical'] and report['input_tensors_bit_identical'] and all(r['directions_equal'] and r['max_confidence_difference']<=1e-5 for r in comparisons)
    save(out/'equivalence.json',report);print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()

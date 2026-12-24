"""Isolate transfer, layout and model time with identical weights and inputs."""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import torch
from hok_ai.live_motion_server import Predictor
from hok_ai.motion_protocol import PackedInput
from test_live_motion_trial import history,settings
torch.set_num_threads(1)
h,f=history();payload=PackedInput.pack(h.inputs.query(f['entities'][1]));s=settings()
s['checkpoint_sha256']='ab00aba6a7190edddbf270a8cd6a946819c70f988168061104e5822ffbd69c00'
predict=Predictor(ROOT/'runs/professional-shadow-gpu-20261024-175245/latest-candidate.pt',s)
standard=[torch.tensor([payload[k].tolist() if hasattr(payload[k],'tolist') else payload[k]]*5,dtype=d,device='cuda')
    for k,d in [('features',torch.float32),('roles',torch.int64),('players',torch.float32),('player_mask',torch.bool)]]
with torch.inference_mode():
    for i in range(5):
        start=time.perf_counter();out=predict.shadow.model(*standard);out[0].max().item()
        print('cached',i,(time.perf_counter()-start)*1000,flush=True)
        start=time.perf_counter();predict.batch([payload]*5)
        print('prepared',i,(time.perf_counter()-start)*1000,flush=True)

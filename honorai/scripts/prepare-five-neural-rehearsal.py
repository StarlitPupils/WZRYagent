"""Create a concrete, non-deploying five-account preparation report."""
import argparse,json,sys
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.five_neural_preparation import prepare,read
from hok_ai.mumu import MuMuClient
from hok_ai.atomic_json import save

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('New evidence output required')
    config=read(ROOT/'configs/bot_five_role_latency_ready_20261021.json')
    instances=[asdict(i) for i in MuMuClient(Path(config['adb']).resolve().parents[1],timeout=4).instances()]
    result=prepare(ROOT,config,a.checkpoint,instances);a.output.mkdir(parents=True);save(a.output/'preparation.json',result)
    print(json.dumps(dict(checkpoint_sha256=result['checkpoint_sha256'],all_instances_ready=result['all_instances_ready'],
        observation_pairs_trained=result['all_five_observation_embeddings_trained'],full_neural_control_enabled=False,
        missing_instances=[s['vm_index'] for s in result['slots'] if not s['instance_started'] or not s['endpoint_matches']])))

if __name__=='__main__':main()

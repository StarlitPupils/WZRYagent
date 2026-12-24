"""Train a shadow CTDE candidate from verified compact cooperative replay."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads(training=True)
from hok_ai.bot_team_training import fit_team

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,action='append',required=True,help='A native cooperative dataset directory; repeat for multiple views/batches')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--action-exclusions',type=Path,help='Verified action-label quarantine overlay; original replay bytes remain intact')
    args=parser.parse_args()
    report=fit_team(args.data,args.output,device=args.device,epochs=args.epochs,batch_size=args.batch_size,action_exclusions=args.action_exclusions)
    source=args.output/'source';source.mkdir()
    for name in ('bot_team_training.py','bot_cooperative.py','bot_team_data.py','bot_team.py','bot_rich_features.py',
                 'bot_observation.py','cooldown_quality.py','observation_views.py','torch_device.py','runtime_threads.py'):
        (source/name).write_bytes((ROOT/'hok_ai'/name).read_bytes())
    print(json.dumps({k:report[k] for k in ('samples','parameters','hardware','missing_controlled_role_ids','rejection_reasons','deployment')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

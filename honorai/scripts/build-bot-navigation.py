"""Build a bounded movement graph from archived native JSONL observations."""
import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hok_ai.bot_navigation import MovementGraph

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,nargs='+',required=True)
    p.add_argument('--map-key',required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a new navigation output')
    graph=MovementGraph(args.map_key)
    count=0
    for path in args.source:
        graph.previous.clear();graph.scope=None
        with (gzip.open(path,'rt',encoding='utf-8') if path.suffix=='.gz' else path.open(encoding='utf-8')) as stream:
            for line in stream:
                graph.observe(json.loads(line));count+=1
    args.output.parent.mkdir(parents=True,exist_ok=True);graph.save(args.output)
    print(json.dumps({'frames_read':count,'nodes':len(graph.points),'edges':sum(map(len,graph.edges.values()))//2,
                      'accepted_step_observations':graph.accepted_steps,'collision_map_verified':False}))

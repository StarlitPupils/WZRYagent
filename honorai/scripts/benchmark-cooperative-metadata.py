"""Compare metadata memory and every fetched tensor without launching CUDA."""
import gc,importlib.util,json,sys,tracemalloc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from hok_ai.bot_team_data import TeamDataset
from hok_ai.atomic_json import save
OUT=ROOT/'runs/offline-cooperative-training-20261024'

def main():
    cfg=json.loads((ROOT/'configs/bot_five_role_latency_ready_20261021.json').read_text(encoding='utf-8'))['team_training']
    spec=importlib.util.spec_from_file_location('hok_ai.team_data_baseline',OUT/'baseline-source/bot_team_data.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    datasets={};memory={}
    for name,cls in [('baseline',old.TeamDataset),('optimized',TeamDataset)]:
        gc.collect();tracemalloc.start();dataset=cls(cfg['history_datasets'],action_exclusions=cfg['action_exclusions'])
        used,peak=tracemalloc.get_traced_memory();tracemalloc.stop();datasets[name]=dataset;memory[name]=dict(retained_bytes=used,peak_bytes=peak)
    a=datasets['baseline'];b=datasets['optimized'];assert a.metadata==b.metadata and a.credits==b.credits and list(a.locations)==list(b.locations)
    rng=np.random.default_rng(24);batches=0
    for _ in range(8):
        indices=rng.integers(-1,len(a.metadata),(16,10));indices[0,0]=-1
        av=a.fetch(indices);bv=b.fetch(indices)
        for key in av:np.testing.assert_array_equal(av[key],bv[key])
        assert len(a.cache)<=2 and len(b.cache)<=2;batches+=1
    report=dict(schema='cooperative-metadata-optimization-v1',rows=len(a.metadata),memory=memory,metadata_equal=True,
        random_batches_bit_identical=batches,all_array_fields=len(av),maximum_cached_chunks=2,source_files_changed=False,game_inputs=0,passed=True)
    save(OUT/'metadata-comparison.json',report);print(json.dumps(report))

if __name__=='__main__':main()

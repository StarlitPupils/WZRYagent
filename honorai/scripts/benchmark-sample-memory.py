"""Independent processes compare the same real rows; raw archives stay untouched."""
import argparse,gc,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save


def worker(path,count,compact):
    import psutil
    from hok_ai.compact_samples import compact_row
    from hok_ai.bot_storage import open_text
    process=psutil.Process();gc.collect();before=process.memory_info();rows=[];started=time.perf_counter()
    with open_text(path) as stream:
        for line in stream:
            if not line.endswith('\n'):break
            row=json.loads(line);rows.append(compact_row(row) if compact else row)
            if len(rows)==count:break
    gc.collect();after=process.memory_info()
    result={'rows':len(rows),'rss_mib':after.rss/1048576,'private_mib':getattr(after,'private',after.vms)/1048576,
        'rss_increment_mib':(after.rss-before.rss)/1048576,
        'private_increment_mib':(getattr(after,'private',after.vms)-getattr(before,'private',before.vms))/1048576,
        'load_seconds':time.perf_counter()-started,'mode':'compact' if compact else 'baseline',
        'raw_file':str(path),'precision':'binary64','sampling_reduced':False}
    print(json.dumps(result))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--rows',type=int,default=20000)
    p.add_argument('--worker',choices=('baseline','compact'));a=p.parse_args()
    if a.worker:return worker(a.source,a.rows,a.worker=='compact')
    results={}
    for mode in ('baseline','compact'):
        value=subprocess.run([sys.executable,__file__,'--source',str(a.source),'--output',str(a.output),'--rows',str(a.rows),'--worker',mode],
            capture_output=True,check=True,text=True,timeout=90,env={**os.environ,'OPENBLAS_NUM_THREADS':'1'},
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        results[mode]=json.loads(value.stdout)
    assert results['baseline']['rows']==results['compact']['rows']
    results['private_increment_reduction_fraction']=1-results['compact']['private_increment_mib']/results['baseline']['private_increment_mib']
    results['training_outcome_equivalence_test']='tests/test_compact_samples.py'
    results['all_emulator_memory_reduction_verified']=False;a.output.parent.mkdir(parents=True,exist_ok=True)
    save(a.output,results);print(json.dumps(results))


if __name__=='__main__':main()

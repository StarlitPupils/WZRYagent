"""Compare archived audit code and optimized audit on the exact same wire bytes."""
import argparse,importlib.util,json,statistics,sys,time
from copy import deepcopy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai import bot_consistency_audit as current
from hok_ai.atomic_json import save


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('hok_ai._audit_before_start_optimization',a.source/'source/bot_consistency_audit.py')
    before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
    old=json.loads((a.evidence/'report.json').read_text(encoding='utf-8'))
    snapshot=next(f for f in a.evidence.glob('*snapshot.json') if json.loads(f.read_text(encoding='utf-8'))['sequence']==old['sequence'])
    frame=json.loads(snapshot.read_text(encoding='utf-8'));prefix=snapshot.name.removesuffix('snapshot.json')
    raws=tuple((a.evidence/(prefix+'frame.'+ext)).read_bytes() for ext in ('hks','hke','hkv','hkm'))
    expected=before.verify_bundle(frame,raws);assert expected['status']=='passed'
    checks=1
    assert current.verify_bundle(frame,raws)==expected
    for kind in ('position_raw','client_skills','managed_core_sequence','native_mechanics','core_effects'):
        changed=deepcopy(frame);actor=next(e for e in changed['entities'] if e['kind']=='heroes')
        actor[kind]=None
        assert current.verify_bundle(changed,raws)==before.verify_bundle(changed,raws),kind
        checks+=1
    rows=[];a.output.mkdir(parents=True,exist_ok=True)
    for iteration in range(5):
        for mode,module in (('before',before),('after',current)):
            directory=a.output/(mode+'-'+str(iteration));audit=module.ConsistencyAuditor(directory,'observer',{'enabled':True,'desktop_notifications':False})
            start=time.perf_counter_ns();report=module.verify_bundle(frame,raws)
            assert report==expected
            if mode=='before':audit._store(directory,frame,raws,report);point=time.perf_counter_ns()
            else:
                with audit.defer_passed_evidence():
                    audit._store(directory,frame,raws,report);point=time.perf_counter_ns()
            end=time.perf_counter_ns();assert report['raw_sha256']==old['raw_sha256']
            rows.append({'mode':mode,'before_input_ms':(point-start)/1e6,'including_full_evidence_ms':(end-start)/1e6})
    report={'real_input_executed':False,'verification_report_comparisons':checks,'verification_reports_equal':True,
        'raw_sha256_equal':True,'rows':rows,'median_before_input_ms':{
            mode:statistics.median(r['before_input_ms'] for r in rows if r['mode']==mode) for mode in ('before','after')},
        'actual_game_latency_measured':False,'source':str(a.source),'original_evidence':str(snapshot)}
    save(a.output/'comparison.json',report);print(json.dumps(report))


if __name__=='__main__':main()

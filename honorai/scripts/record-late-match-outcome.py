"""Read two end screens for the latest unknown closed match; never sends input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.background_touch import AdbTouch
from hok_ai.bot_episode import EndScreenDetector
from hok_ai.bot_end_supplement import write_supplement
from hok_ai.bot_recording import save


def waiting(source,slot):
    path=source/slot/'live-status.json';status=json.loads(path.read_text(encoding='utf-8'))
    if (time.time()-path.stat().st_mtime>10 or status['status']!='waiting_for_manual_restart' or
            status.get('game_time_s') is not None):raise RuntimeError('Not a fresh between-match status: '+slot)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text(encoding='utf-8'));end=cfg['end_screen']
    detector=EndScreenDetector(ROOT/end['defeat_reference'],end['sha256'],
        variants=[(ROOT/v['path'],v['sha256']) for v in end.get('variants',[])],
        victory_variants=[(ROOT/v['path'],v['sha256']) for v in end.get('victory_variants',[])])
    targets={};bindings=[b for b in cfg['agents'] if b.get('enabled')]
    for b in bindings:
        slot=b['slot_id'];waiting(args.source,slot)
        path=sorted((args.source/slot/'matches').glob('*/manifest.json'))[-1]
        raw=path.read_bytes();manifest=json.loads(raw)
        if manifest['status']!='closed' or manifest.get('winner_verified'):raise RuntimeError('Latest match is not unknown and closed')
        targets[slot]={'manifest':path,'manifest_sha256':hashlib.sha256(raw).hexdigest(),'evidence':[]}
    args.output.mkdir(parents=True,exist_ok=False)
    for repeat in range(2):
        if repeat:time.sleep(1)
        for b in bindings:
            slot=b['slot_id'];waiting(args.source,slot)
            touch=AdbTouch(cfg['adb'],b['serial'],cfg['touch_profiles'][b['touch_profile']]);route=touch.route()
            blob=touch.command('exec-out','screencap','-d',route['physical_display'],'-p');captured=time.time()
            result=detector.classify(blob)
            if result['result'] not in ('victory','defeat'):raise RuntimeError('Result screen is unknown: '+slot)
            if targets[slot].get('result',result['result'])!=result['result']:raise RuntimeError('Result screen changed')
            path=args.output/f'{slot}-{repeat+1}.png'
            with path.open('xb') as stream:stream.write(blob)
            targets[slot]['result']=result['result']
            targets[slot]['evidence'].append({'path':str(path.resolve()),'sha256':hashlib.sha256(blob).hexdigest(),
                'captured_unix_s':captured,'classification':result,'serial':b['serial'],'read_only':True})
    reports=[]
    for slot,target in targets.items():
        waiting(args.source,slot)
        current=sorted((args.source/slot/'matches').glob('*/manifest.json'))[-1]
        if current!=target['manifest'] or hashlib.sha256(current.read_bytes()).hexdigest()!=target['manifest_sha256']:
            raise RuntimeError('A different match appeared during evidence capture')
    for slot,target in targets.items():
        projected=write_supplement(target['manifest'],target['result'],target['evidence'],end)
        reports.append({'slot':slot,'manifest':str(target['manifest'].resolve()),'result':target['result'],
            'winner':projected['episode']['winner'],'reward':projected['outcome']['reward'],
            'supplement':projected['late_outcome_supplement'],'original_manifest_rewritten':False,
            'complete_start_to_end':projected['complete_start_to_end']})
    save(args.output/'verification.json',{'agents':reports,'input_sent':False,'collector_connection_opened':False,
        'independent_matches_assumed':False,'schema':'native-late-end-capture-v1'})
    print(json.dumps(reports,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

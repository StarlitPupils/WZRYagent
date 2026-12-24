"""Append verified late visual outcomes without rewriting authoritative match data."""
import copy
import hashlib
import json
import math
from pathlib import Path

from .bot_episode import EndScreenDetector
from .bot_reward import NativeReward


def supplement_version(manifest_path):
    path=Path(manifest_path).parent/'end-outcome-supplement.json'
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def effective_manifest(manifest_path,*,supplement_path=None):
    path=Path(manifest_path);raw=path.read_bytes();manifest=json.loads(raw)
    supplement=Path(supplement_path) if supplement_path is not None else path.parent/'end-outcome-supplement.json'
    if not supplement.is_file():return manifest
    data=json.loads(supplement.read_text(encoding='utf-8'))
    if (data.get('schema')!='native-late-end-evidence-v1' or manifest['status']!='closed' or
            data.get('manifest_sha256')!=hashlib.sha256(raw).hexdigest() or
            data.get('slot')!=manifest['slot'] or data.get('match_index')!=manifest['match_index']):
        raise ValueError('Late outcome does not match the immutable closed manifest')
    original=manifest.get('episode') or {};episode=data['outcome']['episode'];result=episode.get('visual_result')
    if result not in ('victory','defeat') or original.get('self_camp') not in (1,2):raise ValueError('Unknown late result or camp')
    for key in ('scope','first_tick_ms','last_tick_ms','self_camp'):
        if original.get(key)!=episode.get(key):raise ValueError('Late outcome episode identity differs')
    expected=original['self_camp'] if result=='victory' else 3-original['self_camp']
    if episode.get('winner')!=expected or episode.get('outcome_source')!='repeated_'+result+'_screen_template':
        raise ValueError('Late visual result and winner differ')
    if episode.get('complete_start_to_end') is not False:raise ValueError('Late evidence cannot repair unknown coverage')
    end=data['detector_config'];root=Path(__file__).resolve().parents[1]
    detector=EndScreenDetector(root/end['defeat_reference'],end['sha256'],
        variants=[(root/v['path'],v['sha256']) for v in end.get('variants',[])],
        victory_variants=[(root/v['path'],v['sha256']) for v in end.get('victory_variants',[])])
    evidence=data.get('evidence',[])
    if len(evidence)!=2 or len({r['path'] for r in evidence})!=2:raise ValueError('Two distinct captures required')
    ticks=[r['captured_unix_s'] for r in evidence]
    if any(type(t) not in (int,float) or not math.isfinite(t) for t in ticks) or not .5<=ticks[1]-ticks[0]<=120:
        raise ValueError('Late captures must be independently timed')
    for record in evidence:
        blob=Path(record['path']).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=record['sha256'] or detector.classify(blob)['result']!=result:
            raise ValueError('Late result screenshot differs or is unknown')
    agent=Path(manifest['authoritative_agent_directory'])
    reward=NativeReward(json.loads((agent/'reward-config.json').read_text(encoding='utf-8')))
    expected_outcome={'type':'outcome',**reward.terminal(episode)}
    if expected_outcome!=data['outcome']:raise ValueError('Late outcome reward differs from recorded configuration')
    if manifest.get('outcome') and manifest['outcome']!=expected_outcome:raise ValueError('Conflicting previously verified outcome')
    return {**manifest,'episode':episode,'outcome':expected_outcome,'winner_verified':True,
        'complete_start_to_end':False,'late_outcome_supplement':{'path':str(supplement.resolve()),
            'sha256':hashlib.sha256(supplement.read_bytes()).hexdigest()},'end_screen_evidence':manifest.get('end_screen_evidence',[])+evidence}


def write_supplement(manifest_path,result,evidence,detector_config):
    path=Path(manifest_path);raw=path.read_bytes();manifest=json.loads(raw)
    if manifest['status']!='closed' or manifest.get('winner_verified'):raise ValueError('Only unknown closed results can be supplemented')
    if result not in ('victory','defeat'):raise ValueError('Unsupported late outcome')
    episode=copy.deepcopy(manifest['episode']);camp=episode['self_camp']
    if camp not in (1,2):raise ValueError('Recorded own camp is unknown')
    episode.update(visual_result=result,winner=camp if result=='victory' else 3-camp,
        reason='late_verified_visual_result',outcome_source='repeated_'+result+'_screen_template',complete_start_to_end=False)
    reward=NativeReward(json.loads((Path(manifest['authoritative_agent_directory'])/'reward-config.json').read_text(encoding='utf-8')))
    data={'schema':'native-late-end-evidence-v1','manifest_sha256':hashlib.sha256(raw).hexdigest(),
        'slot':manifest['slot'],'match_index':manifest['match_index'],'evidence':evidence,
        'detector_config':detector_config,'outcome':{'type':'outcome',**reward.terminal(episode)},
        'original_manifest_rewritten':False,'policy_action_fabricated':False}
    target=path.parent/'end-outcome-supplement.json'
    # Validate from a temporary sibling, so malformed supplements never become published.
    if target.exists():raise FileExistsError(target)
    temporary=path.parent/'end-outcome-supplement.pending.json'
    with temporary.open('x',encoding='utf-8') as stream:stream.write(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    # effective_manifest reads only the final name; validate through an explicit override.
    effective_manifest(path,supplement_path=temporary)
    temporary.rename(target)
    return effective_manifest(path)

"""Offline validate four wire channels, journals and deterministic opponent learning."""
import argparse
import gzip
from collections import Counter
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hok_ai import game_stream,core_stream
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_navigation import MovementGraph


def packets(path,module):
    with path.open('rb') as stream:
        while True:
            header=stream.read(96)
            if not header:return
            size=module.frame_size(header)
            yield module.decode_frame(header+stream.read(size-96))


def verify(source):
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    report={}
    for binding in config['agents']:
        if not binding.get('enabled'):continue
        directory=source/binding['slot_id']
        initial=directory/'initial-opponent-model.npz'
        learner=OpponentLearner.load(initial) if initial.exists() else OpponentLearner.load(ROOT/binding['model']) if binding.get('model') else OpponentLearner()
        learner.confirmed_bot_camp=config.get('confirmed_bot_camp') if config.get('bot_match_confirmed') else None
        nav_path=directory/'initial-navigation.json'
        navigation=MovementGraph.load(nav_path,config['navigation']['map_key']) if nav_path.exists() else None
        actions,feedback=Counter(),0
        first,last=None,None
        count=0
        first_stats=last_stats=None
        previous_snapshot=previous_action=None
        hp_drop_windows=0
        sequence_by_session={}
        compressed=(directory/'observations.jsonl.gz').exists()
        journal_file=gzip.open(directory/'observations.jsonl.gz','rt',encoding='utf-8') if compressed else (directory/'observations.jsonl').open(encoding='utf-8')
        with journal_file as journal, (directory/'operations.jsonl').open(encoding='utf-8') as operations:
            streams=[packets(directory/('frames.'+ext),module) for ext,module in
                     (('hks',game_stream),('hke',core_stream),('hkv',core_stream),('hkm',core_stream))]
            for row in zip_longest(*streams,journal,operations):
                if any(item is None for item in row):raise ValueError('Wire/journal/operation frame counts differ')
                hks,hke,hkv,hkm,line,operation=row
                snapshot=json.loads(line);action=json.loads(operation)
                channels=[hks,hke,hkv,hkm]
                if [c['protocol'] for c in channels]!=['HKS5','HKE3','HKV3','HKM4']:
                    raise ValueError('Wrong four-channel protocols')
                if any(c['session_id']!=snapshot['session_id'] for c in channels):raise ValueError('Channel sessions differ')
                seq=[c['sequence'] for c in channels]
                if seq!=sorted(set(seq)) or seq[0]<=sequence_by_session.get(snapshot['session_id'],-1):raise ValueError('Sequences not ordered')
                sequence_by_session[snapshot['session_id']]=seq[-1]
                for key in ('sequence','self_id','self_camp','match_clock','camera_matrix_raw'):
                    if hks[key]!=snapshot[key]:raise ValueError('HKS journal mismatch: '+key)
                if len(hks['entities'])!=len(snapshot['entities']):raise ValueError('Raw entities discarded')
                for original,stored in zip(hks['entities'],snapshot['entities']):
                    for key in ('id','game_object_id','managed_core_sequence','presentation_config_id','position_raw','hp','client_control','client_skills'):
                        if original.get(key)!=stored.get(key):raise ValueError('Entity journal mismatch: '+key)
                for channel,key in zip(channels[1:],('native_core_observation','native_vision_observation','native_mechanics_observation')):
                    if channel['sequence']!=snapshot[key]['sequence']:raise ValueError('Enriched channel sequence mismatch')
                if action['label']['source_sequence']!=snapshot['sequence']:raise ValueError('Action/frame sequence mismatch')
                if action.get('learning_active',True):
                    if action.get('capture_reset'):
                        learner.previous.clear()
                        if navigation:navigation.previous.clear()
                    learner.observe(snapshot)
                    if navigation:navigation.observe(snapshot)
                else:
                    if action['label']['operation']!='NOOP':raise ValueError('Input while waiting for a manual restart')
                    learner.previous.clear()
                    if navigation:navigation.previous.clear()
                own=next((e for e in snapshot['entities'] if e.get('relation_to_self')=='self'),None)
                if own and own.get('position_raw'):
                    if first is None:first=own['position_raw']
                    last=own['position_raw']
                if own and own.get('client_values'):
                    values={k:own['client_values'][k] for k in ('level','incoming_gold','experience')}
                    if first_stats is None:first_stats=values
                    last_stats=values
                if previous_snapshot:
                    target=previous_action['label'].get('target_identity')
                    if target:
                        def find(f):
                            return next((e for e in f['entities'] if [e.get(k) for k in ('game_object_id','managed_core_sequence','presentation_config_id','camp')]==target),None)
                        old_target,new_target=find(previous_snapshot),find(snapshot)
                        if old_target and new_target and old_target.get('hp') is not None and new_target.get('hp') is not None:
                            hp_drop_windows+=int(new_target['hp']<old_target['hp'])
                previous_snapshot,previous_action=snapshot,action
                actions[action['label']['action']]+=1
                if (action.get('prior_action_feedback') or {}).get('cooldown_start_observations'):feedback+=1
                count+=1
        saved=OpponentLearner.load(directory/'opponent-model.npz')
        for key in ('weights','bias','macro_weights','macro_bias'):
            np.testing.assert_array_equal(getattr(saved,key),getattr(learner,key))
        if learner.updates!=saved.updates or learner.counts!=saved.counts or learner.macro_counts!=saved.macro_counts:
            raise ValueError('Learning replay counters differ')
        if navigation:
            saved_nav=MovementGraph.load(directory/'navigation.json',config['navigation']['map_key'])
            if navigation.points!=saved_nav.points or navigation.edges!=saved_nav.edges or navigation.accepted_steps!=saved_nav.accepted_steps:
                raise ValueError('Observed navigation graph replay differs')
        report[binding['slot_id']]={'frames_per_channel':count,'wire_crc_and_journal_fields_verified':True,
                                   'learning_updates_replayed':learner.updates,'model_parameters_exact_match':True,
                                   'action_counts':dict(actions),'cooldown_feedback_windows':feedback,
                                   'navigation_graph_exact_match':navigation is not None,
                                   'observed_target_hp_decrease_windows':hp_drop_windows,'causal_damage_attribution_verified':False,
                                   'first_client_values':first_stats,'last_client_values':last_stats,
                                   'first_to_last_position_distance_raw':math.dist(first,last) if first and last else None}
    hashes={}
    for path in source.rglob('*'):
        if not path.is_file():continue
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(2*1024*1024),b''):digest.update(block)
        hashes[str(path.relative_to(source))]=digest.hexdigest()
    return {'verified':True,'agents':report,'files_sha256':hashes,
            'scope':'wire integrity, journal alignment and deterministic proxy-label learning replay',
            'server_acceptance_verified':False,'full_opponent_decision_semantics_verified':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a new verification output')
    result=verify(args.source)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='files_sha256'},ensure_ascii=False,indent=2))

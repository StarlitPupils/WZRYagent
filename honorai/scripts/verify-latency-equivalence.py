"""Read-only replay: compare reordered observer labels/learning and five hero vectors."""
import importlib.util,io,json,math,sys,textwrap,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.runtime_threads import configure_cpu_threads
configure_cpu_threads()
import numpy as np
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.bot_observation import actors,identity
from hok_ai.observation_views import NativeFrame
from hok_ai.bot_rich_features import rich_features
from hok_ai.bot_observer import DemonstrationTracker,player_context,ROLES
from hok_ai.bot_learning import OpponentLearner
from hok_ai.bot_utility import UtilityLearner
from hok_ai.observer_control import ZhongKuiControl
from hok_ai.bot_recording import FrameEvidence


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


class NoInput:
    def close(self):return []
    def dispatch(self,label,execute=False):
        return {'executed':execute and label['operation']!='NOOP','status':'replay_no_input',
            'pointer_events':[],'game_acceptance_verified':False}


def main():
    source=ROOT/'runs/nine-hero-display-fix-20261021-001016';out=ROOT/'runs/latency-equivalence-20261021'
    baseline=module('hok_ai._latency_baseline_observer',source/'source/bot_observer.py')
    old_rich=module('hok_ai._latency_baseline_rich',source/'source/bot_rich_features.py')
    baseline.rich_features=old_rich.rich_features
    text=(source/'source/bot_observer.py').read_text(encoding='utf-8')
    start=text.rfind('\n',0,text.index('roles={};role_bindings={};labels=[]'))+1
    end=text.index('                dispatch=controller.step',start)
    code='def derive(frame,learners,tracker,utility,config,teacher_heroes,roster,roster_ok,reading_ok):\n'
    code+=textwrap.indent(textwrap.dedent(text[start:end]),'    ')
    code+='    return roles,role_bindings,labels,events,samples,utility_events,tracker.player_transitions\n'
    exec(compile(code,'<unchanged-observer-derived-phase>','exec'),baseline.__dict__);derive=baseline.derive
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    model=ROOT/config['observer_binding']['model']
    seed=out/'controller-seed.npz';seed.write_bytes(model.read_bytes());config['observer_binding']['model']=str(seed)
    teacher=tuple(config['teacher_hero_ids']);groups=[]
    with patch('hok_ai.observer_control.AdbTouch',return_value=NoInput()):
        for mode in ('baseline','optimized'):
            learners={r:OpponentLearner(focus_role=r) for r in ROLES}
            for learner in learners.values():learner.focus.settings=dict(config.get('opponent_role_identification') or {})
            tracker=baseline.DemonstrationTracker() if mode=='baseline' else DemonstrationTracker()
            groups.append((ZhongKuiControl(config),learners,tracker,UtilityLearner()))
    folder=source/'observer';match=folder/'matches/000002';indices=[json.loads(line) for line in (match/'index.jsonl').read_text(encoding='utf-8').splitlines()][200:296]
    vector_checks=0;context_checks=0;outputs=0;timings={'baseline':[],'optimized':[]};actions={}
    with open_binary(folder/'observations.jsonl.zst') as stream:
        for index in indices:
            begin,end=index['offsets']['observations'];stream.seek(begin);raw=stream.read(end-begin);frame=decode_frame(raw)
            old_plain=decode_frame(raw);new=NativeFrame(decode_frame(raw))
            for actor in [a for a in actors(new) if a['kind']=='heroes' and a['presentation_config_id'] in (166,107,106,133,175,108)]:
                original=next(a for a in actors(old_plain) if identity(a)==identity(actor))
                if not np.array_equal(old_rich.rich_features(old_plain,original),rich_features(new,actor)):raise AssertionError('Feature values or masks changed')
                if baseline.player_context(old_plain,original)!=player_context(new,actor):raise AssertionError('Player context changed')
                vector_checks+=1;context_checks+=1
            expected=None;expected_derived=None
            for mode,(controller,learners,tracker,utility) in zip(('baseline','optimized'),groups):
                f=NativeFrame(decode_frame(raw));roster=[a for a in actors(f) if a['kind']=='heroes' and a['camp']==3-f['self_camp']]
                ok=sorted(a['presentation_config_id'] for a in roster)==sorted(teacher)
                recording=io.StringIO();wires=[io.BytesIO() for _ in range(4)];raws=(b'hks',b'hke',b'hkv',b'hkm')
                start_ns=time.perf_counter_ns()
                with patch('hok_ai.bot_policy.time.monotonic_ns',return_value=f['host_receive_perf_ns']+1_000_000):
                    if mode=='baseline':
                        with FrameEvidence(recording,wires,f,raws):pass
                        derived=derive(f,learners,tracker,utility,config,teacher,roster,ok,True)
                        operation=controller.step(f,True);input_done=time.perf_counter_ns()
                    else:
                        with FrameEvidence(recording,wires,f,raws):
                            operation=controller.step(f,True);input_done=time.perf_counter_ns()
                            derived=derive(f,learners,tracker,utility,config,teacher,roster,ok,True)
                timings[mode].append((input_done-start_ns)/1e6)
                if mode=='baseline':expected=operation;expected_derived=derived;serialized=recording.getvalue()
                elif expected!=operation or expected_derived!=derived or serialized!=recording.getvalue():raise AssertionError('Action, learning labels or complete observation bytes changed')
                if [s.getvalue() for s in wires]!=list(raws):raise AssertionError('Wire bytes changed')
            outputs+=1;op=expected.get('label') or {};actions[op.get('operation','NONE')]=actions.get(op.get('operation','NONE'),0)+1
    for left,right in zip(groups[0][1].values(),groups[1][1].values()):
        for name in ('weights','bias','macro_weights','macro_bias'):
            if not np.array_equal(getattr(left,name),getattr(right,name)):raise AssertionError('NPC learner weights changed')
    for name in ('weights','bias','macro_weights','macro_bias'):
        if not np.array_equal(getattr(groups[0][0].learner,name),getattr(groups[1][0].learner,name)):raise AssertionError('Controller learner changed')
    quant=lambda values:{'p50_ms':sorted(values)[math.ceil(.5*len(values))-1],'p95_ms':sorted(values)[math.ceil(.95*len(values))-1],'max_ms':max(values)}
    result={'source':str(match),'frames':outputs,'all_hero_feature_vectors_bit_equal':vector_checks,
        'all_player_contexts_equal':context_checks,'full_observation_json_bytes_equal':True,'four_wire_bytes_equal':True,
        'action_labels_and_demonstrations_equal':True,'learning_weights_bit_equal':True,'operations':actions,
        'cpu_bundle_to_mock_dispatch':{mode:quant(v) for mode,v in timings.items()},
        'mock_dispatch_only':True,'real_input_latency_measured':False,'all_instances_under_150ms_verified':False}
    save(out/'equivalence-replay.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

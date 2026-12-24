"""Compare both decoders and evidence encoders using archived four-channel bytes."""
import argparse,hashlib,itertools,json,sys,tempfile,time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary,open_text
from hok_ai.bot_recording import encode_frame_evidence,write_frame_evidence
from hok_ai.game_stream import GameClient
from hok_ai import strict_json_guard
from hok_ai.bot_observer import DemonstrationTracker
from hok_ai.spectator_observation import SpectatorObservation,analysis_view
from hok_ai.bot_observation import actors,identity
from hok_ai.bot_utility import UtilityLearner
from hok_ai.bot_rich_features import rich_features

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path);args=parser.parse_args()
    runtime=json.loads((ROOT/'.runtime/current-bot-training.json').read_text(encoding='utf-8'))
    source=args.source or Path(runtime['control']['source']);config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    manifests=sorted((source/'observer/matches').glob('*/manifest.json'))
    path=next(p for p in reversed(manifests) if json.loads(p.read_text())['records']>=1000)
    rows=[json.loads(x) for x in (path.parent/'index.jsonl').read_text().splitlines()][936:1000]
    bundles=[];sizes=dict.fromkeys(('hks','hke','hkv','hkm'),0)
    with ExitStack() as stack:
        streams={n:stack.enter_context(open_binary(source/'observer'/('frames.'+n+'.zst'))) for n in sizes}
        for row in rows:
            parts=[]
            for n,stream in streams.items():
                a,b=row['offsets'][n];stream.seek(a);part=stream.read(b-a)
                assert len(part)==b-a;sizes[n]+=len(part);parts.append(part)
            bundles.append(b''.join(parts))
    class RecordedSocket:
        def __init__(self):self.bundles=iter(bundles);self.at=0;self.data=b''
        def setsockopt(self,*args):pass
        def close(self):pass
        def sendall(self,request):
            assert request==b'BND7';self.data=next(self.bundles);self.at=0
        def recv(self,n):
            part=self.data[self.at:self.at+n];self.at+=len(part);return part
    def decode(readonly):
        clock=itertools.count(1_000_000,1000);frames=[]
        with patch('hok_ai.game_stream.socket.create_connection',return_value=RecordedSocket()),patch('time.perf_counter_ns',side_effect=lambda:next(clock)):
            with GameClient(viewport=config['touch_profiles'][config['observer_binding']['touch_profile']]['resolution'],readonly_configurations=readonly) as client:
                for raw in bundles:
                    frame,parts=client.pull_with_core(5,include_vision=True,vision_version=5,bundle=True,include_mechanics=True,mechanics_version=11)
                    assert b''.join(parts)==raw;frames.append(frame)
        return frames
    before=decode(False);after=decode(True)
    equal=all(a==b for a,b in zip(before,after));assert equal,'Decoded field values changed'
    # Strict standard JSON is the reference, including unknown fields and aliases.
    encoded_equal=all(json.loads(json.dumps(a,ensure_ascii=False,allow_nan=False))==json.loads(encode_frame_evidence(b)) for a,b in zip(before,after))
    assert encoded_equal,'Evidence encoding changed values'
    with tempfile.TemporaryDirectory(prefix='capture-equivalence-') as folder:
        temporary=Path(folder);expected=temporary/'expected.zst';actual=temporary/'actual.zst'
        with open_text(expected,'xt') as a,open_text(actual,'xt') as b:
            for old,new in zip(before,after):
                a.write(encode_frame_evidence(old));write_frame_evidence(b,new);a.flush();b.flush()
                assert a.tell()==b.tell(),'Evidence logical offsets changed'
        expected_bytes=expected.read_bytes();actual_bytes=actual.read_bytes()
        assert expected_bytes==actual_bytes,'Compressed evidence bytes changed'
        evidence_sha=hashlib.sha256(actual_bytes).hexdigest()
    # Load the original feature implementations captured before this optimization.
    original=ROOT/'runs/nine-hero-latency-20261021-175408/source'
    reference_observation={'__name__':'hok_ai._reference_observation','__package__':'hok_ai'}
    exec(compile((original/'bot_observation.py').read_text(encoding='utf-8'),str(original/'bot_observation.py'),'exec'),reference_observation)
    reference_rich={'__name__':'hok_ai._reference_rich','__package__':'hok_ai'}
    exec(compile((original/'bot_rich_features.py').read_text(encoding='utf-8'),str(original/'bot_rich_features.py'),'exec'),reference_rich)
    reference_rich.update(identity=reference_observation['identity'],features=reference_observation['features'])
    import numpy as np
    feature_vectors=0
    for wire in after:
        spectator=SpectatorObservation('feature-equivalence');spectator.annotate(wire);frame=analysis_view(wire)
        for actor in actors(frame):
            if actor['kind']!='heroes':continue
            assert np.array_equal(reference_rich['rich_features'](dict(frame),actor),rich_features(frame,actor))
            feature_vectors+=1
    def learn(frames):
        spectator=SpectatorObservation('recorded-equivalence');tracker=DemonstrationTracker();utility=UtilityLearner();outputs=[]
        for wire in frames:
            spectator.annotate(wire);frame=analysis_view(wire)
            if not frame['spectator_observation']['learning_ready']:
                tracker.reset();utility.reset();spectator.reset_transitions();continue
            roles,reports,labels=spectator.roles_and_labels(frame)
            samples,events=tracker.observe(frame,roles)
            utility.learning_identities={identity(a) for a in actors(frame) if a['kind']=='heroes'}
            outputs.append({'roles':roles,'reports':reports,'labels':labels,'samples':samples,'events':events,
                'transitions':tracker.player_transitions,'utility_events':utility.observe(frame)})
        return outputs,spectator,utility
    old_learning,old_spectator,old_utility=learn(before);new_learning,new_spectator,new_utility=learn(after)
    assert old_learning==new_learning,'Training inputs or labels changed'
    assert np.array_equal(old_utility.weights,new_utility.weights)
    for key,old in old_spectator.learners.items():
        for name,value in vars(old).items():
            if isinstance(value,np.ndarray):assert np.array_equal(value,getattr(new_spectator.learners[key],name))
    report={'source':str(source),'match':path.parent.name,'index_rows':[936,1000],
        'frames':len(bundles),'all_decoded_fields_equal':equal,'all_evidence_fields_equal':encoded_equal,
        'wire_channels_bytes':sizes,'all_four_original_wire_channels_equal':True,
        'host_clocks_deterministic_for_comparison':True,'native_json_guard_available':strict_json_guard.available,
        'training_frames':len(old_learning),'player_transitions':sum(len(r['transitions']) for r in old_learning),
        'all_training_features_and_labels_equal':True,'online_learning_weight_arrays_equal':True,
        'direct_utf8_compressed_bytes_and_offsets_equal':True,'compressed_evidence_sha256':evidence_sha,
        'reference_feature_vectors_equal':feature_vectors,'reference_source_snapshot':str(original),
        'no_device_connection':True,'actual_live_performance_verified':False,'checked_unix_s':time.time()}
    output=ROOT/'runs/spectator-rate-achievement-20261021/equivalence.json';save(output,report);print(json.dumps(report))

if __name__=='__main__':main()

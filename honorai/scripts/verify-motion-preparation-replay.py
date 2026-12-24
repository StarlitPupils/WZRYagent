"""Compare original committed match data; read-only, no inputs or relabeling."""
import hashlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from hok_ai.atomic_json import save
from hok_ai.bot_storage import open_binary
from hok_ai.learning_metrics import decode_frame
from hok_ai.bot_observation import actors,active,identity
from hok_ai.motion_protocol import PackedInput
from hok_ai.live_motion_inputs import LiveMotionInputs
from hok_ai.bot_skill_effects import SkillEffectTracker
OUT=ROOT/'runs/motion-link-optimization-v2-20261024'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    source=ROOT/'runs/web-five_bot-20261024-185936/capture/clash'
    index=source/'matches/000001/index.jsonl';manifest=json.loads((index.parent/'manifest.json').read_text(encoding='utf-8'))
    with index.open(encoding='utf-8') as stream:rows=[json.loads(next(stream)) for _ in range(min(96,manifest['records']))]
    old_observer=load('hok_ai.replay_baseline_observer',OUT/'baseline-source/bot_observer.py')
    old_effects=load('hok_ai.replay_baseline_effects',OUT/'baseline-source/bot_skill_effects.py')
    old=load('hok_ai.replay_baseline_inputs',OUT/'baseline-source/live_motion_inputs.py')
    old.DemonstrationTracker=old_observer.DemonstrationTracker;old.player_context=old_observer.player_context;old.SkillEffectTracker=old_effects.SkillEffectTracker
    binding=dict(role_id=0,hero_id=166,slot_id='clash');a=old.LiveMotionInputs(binding);b=LiveMotionInputs(binding)
    effects=[old_effects.SkillEffectTracker(),SkillEffectTracker()];windows=0;events=0;missing=0;digest=hashlib.sha256()
    with open_binary(source/'observations.jsonl.zst') as stream:
        for row in rows:
            start,end=row['offsets']['observations'];stream.seek(start);raw=stream.read(end-start)
            if len(raw)!=end-start:raise ValueError('Incomplete original archive record')
            digest.update(raw);frame=decode_frame(raw)
            if frame['sequence']!=row['source_sequence']:raise ValueError('Archive sequence mismatch')
            enemies=[x for x in actors(frame) if x['kind']=='heroes' and x['camp']==3-frame.get('self_camp',0) and active(x)]
            focus=dict(status='identified_proxy',actor_identity=list(identity(enemies[0]))) if enemies else {}
            a.update(frame,focus);b.update(frame,focus)
            for target in enemies:
                pa=a.query(target);pb=b.query(target,packed=True)
                if (pa is None)!=(pb is None):raise AssertionError('History availability differs')
                if pa is None:missing+=1;continue
                if PackedInput.pack(pa).data!=pb.data:raise AssertionError('Model input bytes differ')
                windows+=1
            ea=effects[0].observe(frame,'real-archive');eb=effects[1].observe(frame,'real-archive')
            if ea!=eb or effects[0].state()!=effects[1].state():raise AssertionError('Effect events/state differ')
            events+=len(ea)
    report=dict(schema='motion-preparation-real-replay-v1',source=str(source),frames=len(rows),source_bytes_sha256=digest.hexdigest(),
        model_windows_bit_identical=windows,unavailable_windows_equal=missing,effect_events_identical=events,
        effect_states_identical_frames=len(rows),raw_archive_changed=False,game_input_dispatches=0,
        passed=windows>0)
    save(OUT/'real-replay-equivalence.json',report);print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()

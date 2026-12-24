"""Three bounded in-match audits of the existing bundle, without another collector client."""
from copy import deepcopy
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import time

from . import game_stream, core_stream
from .atomic_json import save as atomic_json_save

SCHEMA = 'native-global-consistency-audit-v1'
_popup_lock = threading.Lock()


def _save(path, value):
    atomic_json_save(path, value)


def windows_notice(message):
    """An expiring desktop warning; never block capture or interact with the game."""
    if sys.platform != 'win32':
        return
    def show():
        if not _popup_lock.acquire(blocking=False):
            return
        try:
            import ctypes
            user = ctypes.windll.user32
            user.MessageBeep(0x30)
            popup = getattr(user, 'MessageBoxTimeoutW', None)
            if popup:
                popup.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p,
                                  ctypes.c_uint, ctypes.c_ushort, ctypes.c_uint]
                popup.restype = ctypes.c_int
                popup(None, str(message), 'honorAI 局内核验报警', 0x30 | 0x1000, 0, 10000)
        finally:
            _popup_lock.release()
    threading.Thread(target=show, daemon=True, name='audit-desktop-notice').start()


def _actor_key(entity, core=False):
    return tuple(entity.get(k) for k in (('game_object_id', 'core_sequence', 'config_id', 'camp')
                                        if core else ('game_object_id', 'managed_core_sequence', 'presentation_config_id', 'camp')))


def _subset_errors(expected, actual, path, errors):
    """Host timing/enrichment may add fields; every original wire value must survive."""
    if expected == actual:return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                errors.append(path+'.'+key+': missing')
            else:
                _subset_errors(value, actual[key], path+'.'+key, errors)
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            errors.append(path+': list length differs')
        else:
            for index, (before, after) in enumerate(zip(expected, actual)):
                _subset_errors(before, after, f'{path}[{index}]', errors)
    elif expected != actual:
        errors.append(path+': wire/decoded value differs')


def verify_bundle(frame, raws, *, max_bundle_ms=750):
    """Raw-vs-decoded + identity joins + independent cooldown samples, NOT screen ground truth."""
    errors, unknown, players = [], [], []
    report = {'schema': SCHEMA, 'session_id': frame.get('session_id'), 'sequence': frame.get('sequence'),
              'match_clock': frame.get('match_clock'), 'errors': errors, 'unknown': unknown, 'players': players,
              'atomic_snapshot': False, 'screen_ground_truth_verified': False,
              'complete_castability_verified': False, 'independent_disagreements': [],'unreadable_actor_sources':[]}
    spectator=frame.get('spectator_observation')
    if not frame.get('match_clock') or frame['match_clock'].get('paused'):
        unknown.append('Active advancing match clock unavailable')
    try:
        if len(raws) != 4:
            raise ValueError('Expected four wire channels')
        configuration_cache={}
        channels = [game_stream.decode_frame(raws[0],configuration_cache=configuration_cache),
                    *[core_stream.decode_frame(r,configuration_cache=configuration_cache) for r in raws[1:]]]
        if channels[0]['protocol']!='HKS5' or channels[1]['protocol'] not in ('HKE3','HKE4') or channels[2]['protocol']!='HKV3' or channels[3]['protocol'] not in ('HKM4','HKM5'):
            errors.append('Unexpected channel protocol combination')
        if any(c['session_id'] != frame.get('session_id') for c in channels):
            errors.append('Channel session mismatch')
        sequences = [c['sequence'] for c in channels]
        if sequences != sorted(set(sequences)):
            errors.append('Channel sequences not strictly ordered')
        hks = channels[0]
        wire_frame=frame
        if spectator:
            from .spectator_observation import SCHEMA as SPECTATOR_SCHEMA,native_clock,WIRE_KEYS
            if spectator.get('schema')!=SPECTATOR_SCHEMA or spectator.get('mode')!='spectator' or spectator.get('game_input_enabled') is not False:
                errors.append('Invalid read-only spectator context')
            wire=spectator.get('wire_state') or {}
            for key in WIRE_KEYS:_subset_errors(hks.get(key),wire.get(key),'spectator.wire_state.'+key,errors)
            expected_clock=hks.get('match_clock') or native_clock({**hks,
                **dict(zip(('native_core_observation','native_vision_observation','native_mechanics_observation'),channels[1:]))})
            _subset_errors(expected_clock,spectator.get('analysis_clock'),'spectator.analysis_clock',errors)
            _subset_errors(expected_clock,frame.get('match_clock'),'spectator.analysis_view_clock',errors)
            wire_frame={**frame,**wire}
            report.update(observer_is_player=False,clock_is_received_spectator_timeline=True,
                          live_server_delay_verified=False)
        report['capture_health']={'managed_backend_status':hks.get('managed_backend_status'),
                                  'capture_retry':hks.get('capture_retry')}
        if hks.get('managed_backend_status') not in (None,'read'):
            unknown.append('Managed actor registry not stable/readable: '+str(hks['managed_backend_status']))
        for key in ('sequence', 'self_id', 'self_camp', 'match_clock', 'camera_matrix_raw', 'groups'):
            _subset_errors(hks.get(key), wire_frame.get(key), 'hks.'+key, errors)
        originals, stored = hks['entities'], frame.get('entities', [])
        if 'cooldown_source_quality_schema' in frame:
            from .cooldown_quality import annotate,SCHEMA as QUALITY_SCHEMA,NATIVE_SCHEMA
            expected_schema=NATIVE_SCHEMA if channels[3]['protocol']=='HKM5' else QUALITY_SCHEMA
            if frame['cooldown_source_quality_schema']!=expected_schema:errors.append('Unexpected cooldown source quality schema')
            # annotate adds only per-actor/frame quality fields; nested raw values
            # are read-only, so copying the entire native configuration is wasteful.
            mechanics={_actor_key(a,True):a for a in channels[3]['actors']}
            quality=annotate({**hks,'native_mechanics_observation':channels[3],
                'entities':[{**actor,'native_mechanics':mechanics.get(_actor_key(actor))} for actor in hks['entities']]})
            for index,(before,after) in enumerate(zip(quality['entities'],stored)):
                if before['cooldown_source_quality']!=after.get('cooldown_source_quality'):
                    errors.append(f'entity[{index}].cooldown_source_quality differs from raw sources')
        if len(originals) != len(stored):
            errors.append('Entity rows missing or added')
        # Full client skill arrays include recover, recall and summoner slots when exported.
        for index, (before, after) in enumerate(zip(originals, stored)):
            for key in ('id', 'kind', 'game_object_id', 'managed_core_sequence', 'presentation_config_id', 'camp',
                        'position_raw', 'position_backend', 'hp', 'max_hp', 'cooldowns', 'client_control',
                        'client_values', 'client_skills', 'client_skill_array_read'):
                _subset_errors(before.get(key), after.get(key), f'entity[{index}].'+key, errors)
        # Rebuild the two documented enrichments from the original bytes before comparing.
        for channel, key, attachment in zip(channels[1:],
                ('native_core_observation', 'native_vision_observation', 'native_mechanics_observation'),
                ('core_effects', 'native_camp_visibility', 'native_mechanics')):
            expected = deepcopy(channel)
            by_key = {_actor_key(a, True): a for a in expected['actors']}
            if len(by_key) != len(expected['actors']):
                errors.append(key+': duplicate native identities')
            for before, after in zip(originals, stored):
                native = by_key.get(_actor_key(before))
                if native is None:
                    if before.get('kind') == 'heroes':
                        unknown.append(f"hero {before.get('presentation_config_id')}: {key} identity unavailable")
                    if after.get(attachment) is not None:
                        errors.append(key+': joined an unmatched identity')
                    continue
                if before.get('kind') == 'heroes' and native.get('status') != 'read':
                    unknown.append(f"hero {before.get('presentation_config_id')}: {key} actor state unreadable")
                    report['unreadable_actor_sources'].append({'identity':list(_actor_key(before)),
                        'channel':channel['protocol'],'status':native.get('status'),
                        'native_lists_read_mask':native.get('native_lists_read_mask'),
                        'scope':'channel_actor_payload_not_entire_position_or_skill_state'})
                if attachment == 'core_effects':
                    shown = {(b['config_id'], b['instance_id']) for b in before.get('client_buffs') or []}
                    for effect in native.get('effects') or []:
                        effect['client_displayed'] = ((effect['config_id'], effect['instance_id']) in shown
                                                     if before.get('client_buffs_complete') else None)
                    _subset_errors(native.get('effects'), after.get('core_effects'), 'joined.core_effects', errors)
                    _subset_errors(native.get('native_controller'), after.get('native_controller'), 'joined.native_controller', errors)
                elif attachment == 'native_mechanics':
                    skills = (native.get('mechanics') or {}).get('skill_restrictions') or {}
                    if before.get('kind') == 'heroes' and skills.get('status') != 'read':
                        unknown.append(f"hero {before.get('presentation_config_id')}: native skill restrictions unavailable")
                    clients = {s['core_slot']: s for s in before.get('client_skills') or [] if s is not None}
                    for slot in skills.get('slots') or []:
                        game_stream.attach_client_slot_observation(slot, clients.get(slot['core_slot']), before.get('managed_observed_guest_ns'))
                    _subset_errors(native, after.get(attachment), 'joined.'+attachment, errors)
                else:
                    _subset_errors(native, after.get(attachment), 'joined.'+attachment, errors)
            _subset_errors(expected, frame.get(key), key, errors)
        matrix = frame.get('camera_matrix_raw')
        if (not isinstance(matrix, list) or len(matrix) != 16 or
                not all(isinstance(v, (int, float)) and math.isfinite(v) for v in matrix) or
                sum(abs(v) for v in matrix[:12]) < 1e-8):
            errors.append('Camera matrix invalid or degenerate')
        heroes = [a for a in originals if a.get('kind') == 'heroes']
        identities = [_actor_key(a) for a in heroes]
        group = next((g for g in hks['groups'] if g['kind'] == 'heroes'), {})
        if (len(heroes) != 10 or len(set(identities)) != 10 or group.get('status') != 'read' or
                group.get('rows') != 10 or group.get('issues') != 0 or
                sum(a.get('camp') == 1 for a in heroes) != 5 or sum(a.get('camp') == 2 for a in heroes) != 5):
            unknown.append('Expected ten distinct heroes, five per camp, in a successful complete group')
        if not spectator and sum(a.get('id') == frame.get('self_id') for a in heroes) != 1:
            errors.append('Self identity is missing or ambiguous in hero group')
        span_ms = (max(c['collector_end_guest_ns'] for c in channels)-
                   min(c['collector_start_guest_ns'] for c in channels))/1e6
        report['bundle_span_ms'] = span_ms
        if not 0 <= span_ms <= max_bundle_ms:
            unknown.append('Bundle capture interval exceeds freshness budget')
        for a in heroes:
            key = list(_actor_key(a)); pos = a.get('position_raw'); skills = a.get('client_skills')
            if not (isinstance(pos, list) and len(pos) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos)):
                unknown.append(f'hero {key}: position unavailable')
            if a.get('client_skill_array_read') is not True or not isinstance(skills, list) or a.get('client_control') is None:
                unknown.append(f'hero {key}: skill/control state unavailable')
            clients = {s['core_slot']: s for s in skills or [] if s is not None}
            if not {0,1,2,3}.issubset(clients):
                unknown.append(f'hero {key}: primary skill slots unavailable')
            if len(clients) != len([s for s in skills or [] if s is not None]):
                errors.append(f'hero {key}: duplicate skill slots')
            cooldown_checks = []
            if channels[3]['protocol']=='HKM5':
                from .cooldown_quality import native_quality
                native=next((n for n in channels[3]['actors'] if _actor_key(n,True)==tuple(key)),None)
                resolved=native_quality({**a,'native_mechanics':native},frame_speed=(hks.get('match_clock') or {}).get('frame_speed',1))
                for slot in (1,2,3,5,6,7):
                    q=resolved.get(str(slot))
                    if q is None:
                        unknown.append(f'hero {key} slot {slot}: native/client skill identity unavailable');continue
                    cooldown_checks.append({'slot':slot,**q,'client_replica_is_live_clock':False})
                    if q['status']=='native_samples_consistent':continue
                    unknown.append(f'hero {key} slot {slot}: {q["status"]}')
                    if q['status']=='independent_native_sample_conflict':
                        report['independent_disagreements'].append({'identity':key,'core_slot':slot,
                            'original_ms':q['original_ms'],'client_ms':q['second_native_ms'],
                            'comparison_source':'HKM5_native_fixed','tolerance_ms':q['tolerance_ms']})
                players.append({'identity':key,'hero_id':a.get('presentation_config_id'),'camp':a.get('camp'),
                    'position_raw':pos,'client_control':a.get('client_control'),'client_skills':skills,
                    'cooldown_comparisons':cooldown_checks})
                continue
            # These are independently sampled paths. Allow read-time skew, and treat a
            # cast crossing the read interval as unverified, not a fabricated conflict.
            sample_skew = abs((a.get('managed_observed_guest_ns') or 0)-(a.get('observed_guest_ns') or 0))/1e6
            for cd in a.get('cooldowns') or []:
                client = clients.get(cd.get('core_slot')); old = cd.get('remaining_ms')
                if not cd.get('confirmed') or old is None or client is None:
                    continue
                new = client.get('cooldown_ms')
                if new is None:
                    continue
                tolerance = max(150, sample_skew+100)
                state = 'consistent' if abs(old-new) <= tolerance else 'sample_boundary_or_semantics_unverified'
                cooldown_checks.append({'slot': cd['core_slot'], 'original_ms': old, 'client_ms': new,
                                        'tolerance_ms': tolerance, 'status': state})
                if state != 'consistent':
                    unknown.append(f'hero {key} slot {cd["core_slot"]}: independent cooldown samples differ')
                    report['independent_disagreements'].append({'identity': key, 'core_slot': cd['core_slot'],
                        'original_ms': old, 'client_ms': new, 'tolerance_ms': tolerance})
            players.append({'identity': key, 'hero_id': a.get('presentation_config_id'), 'camp': a.get('camp'),
                            'position_raw': pos, 'client_control': a.get('client_control'),
                            'client_skills': skills, 'cooldown_comparisons': cooldown_checks})
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        errors.append(f'Bundle decode/validation failed: {type(exc).__name__}: {exc}')
    report['status'] = 'error' if errors else 'incomplete' if unknown else 'passed'
    return report


def confirm_reports(first, report, elapsed_ms):
    before = {(tuple(d['identity']), d['core_slot']) for d in first.get('independent_disagreements', [])}
    repeated = [d for d in report.get('independent_disagreements', []) if (tuple(d['identity']),d['core_slot']) in before]
    report.update(confirmation_pending=False, confirmation_first_sequence=first['sequence'],
                  confirmation_elapsed_game_ms=elapsed_ms, persistent_disagreements=repeated,
                  source_disagreement_is_game_cast_proof=False)
    earlier={(tuple(d['identity']),d['core_slot']):d for d in first.get('independent_disagreements',[])}
    report['cooldown_temporal_diagnostics']=[]
    for item in repeated:
        old=earlier[(tuple(item['identity']),item['core_slot'])]
        report['cooldown_temporal_diagnostics'].append({'identity':item['identity'],'core_slot':item['core_slot'],
            'elapsed_game_ms':elapsed_ms,'first_client_ms':old.get('client_ms'),'next_client_ms':item.get('client_ms'),
            'positive_client_value_unchanged':bool(old.get('client_ms',0)>0 and old.get('client_ms')==item.get('client_ms')),
            'first_original_ms':old.get('original_ms'),'next_original_ms':item.get('original_ms'),
            'stale_replica_is_hypothesis_only':True,'authoritative_source_resolved':False})
    if elapsed_ms <= 2000 and elapsed_ms > 0 and repeated:
        native=any(d.get('comparison_source')=='HKM5_native_fixed' for d in repeated)
        report['errors'].append('Independent native cooldown samples disagree across two advancing observations' if native else
                               'Independent cooldown paths disagree across two advancing observations')
        report['status']='error'
    elif not 0 < elapsed_ms <= 2000:
        report['unknown'].append('Confirmation interval exceeded advancing 0..2000 ms window')
        if report['status']!='error':report['status']='incomplete'
    return report


class ConsistencyAuditor:
    def __init__(self, output, slot, config=None, notifier=windows_notice):
        config = config or {}
        self.enabled = config.get('enabled', False)
        self.checkpoints = config.get('checkpoints_game_seconds', [30, 180, 420])
        if (len(self.checkpoints) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in self.checkpoints)
                or self.checkpoints != sorted(set(self.checkpoints))):
            raise ValueError('Audit requires three finite increasing checkpoints')
        self.output, self.slot = Path(output), slot
        self.notify = notifier if config.get('desktop_notifications', True) else lambda message: None
        self.scope = None; self.last_tick = None; self.completed = 0; self.match_number = 0
        self.anchor = 0; self.last_checked = None; self.latest = None; self.error_count = 0
        self.pending = None
        self._deferred_evidence=None
        self.maximum_attempts=config.get('maximum_attempts',4)
        self.retry_window_ms=config.get('retry_window_ms',5000)
        if type(self.maximum_attempts) is not int or not 2<=self.maximum_attempts<=8:
            raise ValueError('Audit attempts must be bounded to 2..8')
        if type(self.retry_window_ms) is not int or not 500<=self.retry_window_ms<=10000:
            raise ValueError('Audit retry window must be bounded to 500..10000 ms')
        self.attempts=0;self.pending_started_tick=None;self.recent_reports=[]
        self.resume=(config.get('resume_by_slot') or {}).get(slot)
        if self.resume is not None:
            if (not isinstance(self.resume,dict) or not isinstance(self.resume.get('scope'),list) or len(self.resume['scope'])!=2 or
                    any(type(x) is not int or x<0 for x in self.resume['scope']) or
                    type(self.resume.get('completed')) is not int or not 0<=self.resume['completed']<=3 or
                    type(self.resume.get('match_number')) is not int or self.resume['match_number']<1):
                raise ValueError('Invalid scoped audit resume')

    @contextmanager
    def defer_passed_evidence(self):
        """Keep all validation before input; write passed snapshots after dispatch.

        Failed/unverified reports retain their synchronous alert path. Every
        deferred snapshot is persisted even when the input/decision body fails.
        """
        if self._deferred_evidence is not None:raise RuntimeError('Nested audit evidence deferral')
        self._deferred_evidence=[]
        try:yield
        finally:
            pending=self._deferred_evidence;self._deferred_evidence=None
            for args,kwargs in pending:self._store(*args,**kwargs)

    def _store(self, root, frame, raws, report, *, notify=True, sample=''):
        root.mkdir(parents=True, exist_ok=True)
        report.update(agent=self.slot, match_number=self.match_number, checkpoint=self.completed,
                      checked_unix_s=time.time(), evidence_directory=str(root.resolve()))
        if self._deferred_evidence is not None and report['status']=='passed':
            self.latest=report
            self._deferred_evidence.append(((root,frame,raws,report),{'notify':notify,'sample':sample}))
            return report
        if frame is not None:
            report['raw_sha256'] = {}
            for ext, raw in zip(('hks', 'hke', 'hkv', 'hkm'), raws):
                (root/(sample+'frame.'+ext)).write_bytes(raw)
                report['raw_sha256'][ext] = hashlib.sha256(raw).hexdigest()
            _save(root/(sample+'snapshot.json'), frame)
        _save(root/'report.json', report)
        self.latest = report
        if notify and report['status'] != 'passed':
            self.error_count += 1
            _save(self.output/'consistency-audit-alert.json', report)
            print(json.dumps({'event': 'CONSISTENCY_AUDIT_'+report['status'].upper(), 'agent': self.slot,
                              'evidence': str(root), 'errors': report['errors'], 'unknown': report['unknown']}, ensure_ascii=False), file=sys.stderr, flush=True)
            self.notify(f'{self.slot} 第 {self.match_number} 局第 {self.completed} 次核验：{report["status"]}\n'
                        f'冲突 {len(report["errors"])} 项，未核实 {len(report["unknown"])} 项。\n详情：{root}')
        _save(self.output/'consistency-audit-status.json', self.status())
        return report

    def finish(self):
        if self.pending:
            root, report, unused = self.pending
            report.update(status='incomplete', confirmation_pending=False,
                          confirmation_unavailable='Match/control ended before the next advancing observation')
            self._store(root, None, (), report)
            self.pending = None
            self.recent_reports=[]

    def check(self, frame, raws, *, active):
        clock = frame.get('match_clock')
        if self.pending and (not active or not clock):
            self.finish()
        if not self.enabled or not active or not clock or clock.get('paused'):
            return None
        scope = (frame['session_id'], clock['source_identity']); tick = clock['logic_tick_ms']
        if self.scope != scope or self.last_tick is not None and tick < self.last_tick:
            self.finish()
            self.scope = scope; self.completed = 0; self.match_number += 1; self.last_checked = None
            self.anchor = tick if tick > 30000 else 0
            if self.resume and self.resume['scope']==list(scope):
                self.completed=self.resume['completed'];self.match_number=self.resume['match_number']
                self.anchor=self.resume.get('anchor',0);self.last_checked=self.resume.get('last_checked')
            self.resume=None
        self.last_tick = tick
        if self.pending:
            root, first, old_tick = self.pending
            if tick <= old_tick:
                return None
            report = verify_bundle(frame, raws)
            self.attempts+=1
            # An unreadable registry is not a comparable cooldown observation.
            # Keep a bounded history of valid discrepancies; never reuse old fields.
            if report['status']!='passed':
                for prior_tick,prior in self.recent_reports:
                    if 0<tick-prior_tick<=2000 and prior.get('independent_disagreements') and report.get('independent_disagreements'):
                        confirm_reports(prior,report,tick-prior_tick)
                        if report['status']=='error':break
            self.recent_reports=[(t,r) for t,r in self.recent_reports if tick-t<=2000]
            self.recent_reports.append((tick,deepcopy(report)))
            report.update(attempts=self.attempts,first_sequence=first['sequence'],
                          retry_elapsed_game_ms=tick-self.pending_started_tick)
            pending=report['status'] not in ('passed','error') and self.attempts<self.maximum_attempts and tick-self.pending_started_tick<self.retry_window_ms
            if pending:
                report.update(status='pending_confirmation' if report.get('independent_disagreements') else 'pending_retry',confirmation_pending=True)
                self.pending=(root,first,tick)
            else:
                report['confirmation_pending']=False
                self.pending=None;self.recent_reports=[]
            sample='confirmation-' if self.attempts==2 else f'retry-{self.attempts}-'
            return self._store(root,frame,raws,report,sample=sample,notify=not pending)
        if self.completed == 3 or tick < self.anchor+1000*self.checkpoints[self.completed]:
            return None
        if self.last_checked is not None and tick-self.last_checked < 30000:
            return None
        self.completed += 1; self.last_checked = tick
        root = self.output/'consistency-audits'/f'match-{self.match_number:06d}-check-{self.completed}'
        root.mkdir(parents=True, exist_ok=False)
        report = verify_bundle(frame, raws)
        if report['status']=='incomplete' and not report['errors']:
            self.attempts=1;self.pending_started_tick=tick;self.recent_reports=[(tick,deepcopy(report))]
            report.update(status='pending_confirmation' if report.get('independent_disagreements') else 'pending_retry', confirmation_pending=True,attempts=1)
            self.pending=(root,report,tick)
            self._store(root,frame,raws,report,notify=False)
            _save(root/'sample-1-report.json',report)
            return report
        return self._store(root,frame,raws,report)

    def status(self):
        return {'enabled': self.enabled, 'checkpoints_game_seconds': self.checkpoints,
                'match_number': self.match_number, 'checks_this_match': self.completed,
                'alerts': self.error_count, 'latest': ({k:self.latest[k] for k in
                    ('status','sequence','checkpoint','checked_unix_s','evidence_directory')} if self.latest else None),
                'maximum_attempts':self.maximum_attempts,'retry_window_ms':self.retry_window_ms,
                'screen_ground_truth_verified': False}

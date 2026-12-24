"""Match lifecycle, quality gating, dimensions and model orchestration."""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
import threading,time
from .contracts import Snapshot,fingerprint,finite
from .dimensions import DimensionSpec,DimensionRegistry
from .models import NoModel,ExperimentalLinearFusion

class StreamConflict(ValueError):pass

class EvaluationEngine:
    def __init__(self,config,*,registry=None,backend=None,store=None):
        if config.get('schema')!='winrate.config.v1':raise ValueError('Configuration schema mismatch')
        rows=config.get('dimensions',[])
        if not isinstance(rows,list) or len(rows)>64:raise ValueError('At most 64 dimensions')
        self.specs=[DimensionSpec.parse(r) for r in rows]
        if len({r.id for r in self.specs})!=len(self.specs):raise ValueError('Duplicate dimension id')
        self.registry=registry or DimensionRegistry();self.store=store;self.config=deepcopy(config);self.config_id=fingerprint(config)
        self.maximum_age=config.get('maximum_snapshot_age_ms',1500);self.future_skew=config.get('future_skew_ms',250);self.maximum_matches=config.get('maximum_active_matches',8)
        if (type(self.maximum_age) is not int or not 1<=self.maximum_age<=60000 or type(self.future_skew) is not int or
                not 0<=self.future_skew<=1000 or type(self.maximum_matches) is not int or not 1<=self.maximum_matches<=128):raise ValueError('Invalid snapshot/memory budgets')
        fusion=config.get('fusion',{'kind':'none'})
        if backend is not None:self.backend=backend
        elif fusion.get('kind')=='none':self.backend=NoModel()
        elif fusion.get('kind')=='experimental_linear':
            if set(fusion.get('coefficients',{}))-{s.id for s in self.specs}:raise ValueError('Fusion references unconfigured dimensions')
            self.backend=ExperimentalLinearFusion(fusion['coefficients'],fusion.get('bias',0.))
        else:raise ValueError('Unknown fusion backend')
        self.backend_version=getattr(self.backend,'version_id',None)
        if not isinstance(self.backend_version,str) or not 0<len(self.backend_version)<=128:raise ValueError('Versioned model backend required')
        self.engine_id=fingerprint(dict(config=self.config_id,backend=self.backend_version))
        self.states=OrderedDict();self.lock=threading.RLock();self.count=0

    def process(self,value,*,now_ms=None,replay=False):
        started=time.perf_counter_ns();snapshot=Snapshot.parse(value);identity=fingerprint(snapshot.as_dict())
        now=snapshot.observed_at_ms if replay and now_ms is None else int(time.time()*1000) if now_ms is None else now_ms
        with self.lock:
            previous=self.states.get(snapshot.match_id)
            if previous is None and self.store:previous=self.store.latest(snapshot.match_id)
            if previous:
                if previous.get('engine_fingerprint')!=self.engine_id:raise StreamConflict('Stored engine version differs; use a separate versioned data directory')
                if previous['source_id']!=snapshot.source_id:raise StreamConflict('Match source changed: aggregate sources upstream or use a new match id')
                if snapshot.sequence==previous['sequence'] and identity==previous['snapshot_fingerprint']:
                    return self._present(previous,now)
                if snapshot.sequence<=previous['sequence']:raise StreamConflict('Out-of-order or conflicting duplicate sequence')
                if previous['phase']=='ended':raise StreamConflict('Ended match cannot resume; use a new match id')
                if (snapshot.game_time_ms is not None and previous.get('last_game_time_ms') is not None and
                        snapshot.game_time_ms<previous['last_game_time_ms']):raise StreamConflict('Match clock rewound; use a new match id')
                if snapshot.patch_version!=previous['patch_version']:raise StreamConflict('Game patch changed inside a match')
            report=dict(schema='winrate.report.v1',match_id=snapshot.match_id,source_id=snapshot.source_id,sequence=snapshot.sequence,
                game_time_ms=snapshot.game_time_ms,last_game_time_ms=snapshot.game_time_ms if snapshot.game_time_ms is not None else (previous or {}).get('last_game_time_ms'),
                patch_version=snapshot.patch_version,phase=snapshot.phase,origin=snapshot.origin,
                evaluation_mode='historical_replay' if replay else 'live',observed_at_ms=snapshot.observed_at_ms,evaluated_at_ms=now,
                snapshot_age_ms=now-snapshot.observed_at_ms,snapshot_fingerprint=identity,config_fingerprint=self.config_id,
                engine_fingerprint=self.engine_id,backend_version=self.backend_version,
                win_probability_a=None,win_probability_b=None,experimental_probability_a=None,uncertainty_interval=None,
                dimensions={},dimension_coverage=None,missing_required_dimensions=[],model_id='none',calibrated=False,
                calibration_reference=None,contributions={},quality_issues=list(snapshot.quality_issues),controls_device=False)
            age=now-snapshot.observed_at_ms
            if not -self.future_skew<=age<=self.maximum_age:
                report.update(status='stale',reason='snapshot_outside_observation_window')
                report['last_game_time_ms']=(previous or {}).get('last_game_time_ms')
            elif snapshot.phase=='ended':
                outcome=snapshot.outcome or {}
                if outcome.get('verified') is True and outcome.get('winner') in ('a','b'):
                    pa=float(outcome['winner']=='a');report.update(status='confirmed_result',win_probability_a=pa,win_probability_b=1-pa,outcome=outcome,probability_kind='verified_terminal_result')
                else:report.update(status='ended_unverified',reason='no_verified_binary_outcome',outcome=outcome)
            elif snapshot.phase!='playing':report.update(status=snapshot.phase,reason='active_match_required')
            elif snapshot.quality_issues:report.update(status='quality_blocked',reason='upstream_quality_issues')
            elif not self.specs:report.update(status='awaiting_dimensions',reason='dimension_definitions_pending')
            else:
                results={s.id:self.registry.evaluate(snapshot,s,now) for s in self.specs}
                report['dimensions']={s.id:dict(label=s.label,version=s.version,unit=s.unit,required=s.required,**asdict(results[s.id])) for s in self.specs}
                for row in report['dimensions'].values():row['evidence']=list(row['evidence'])
                report['dimension_coverage']=sum(r.status=='valid' for r in results.values())/len(results)
                report['missing_required_dimensions']=[s.id for s in self.specs if s.required and results[s.id].status!='valid']
                if report['missing_required_dimensions']:report.update(status='insufficient_data',reason='required_dimensions_unknown')
                else:
                    try:
                        output=self.backend.predict(results,snapshot).checked()
                        if output.model_id!=self.backend_version:raise ValueError('Backend version changed during inference')
                        report.update(model_id=output.model_id,calibrated=output.calibrated,calibration_reference=output.calibration_reference,contributions=output.contributions)
                        if output.probability_a is None:report.update(status='awaiting_model',reason='no_usable_fusion_output')
                        elif output.calibrated:
                            report.update(status='evaluated',win_probability_a=output.probability_a,win_probability_b=1-output.probability_a,probability_kind='calibrated_model_estimate')
                        else:report.update(status='uncalibrated',experimental_probability_a=output.probability_a,reason='experimental_output_is_not_validated_win_probability')
                    except Exception:report.update(status='model_error',reason='model_output_failed_validation')
            report['processing_ms']=(time.perf_counter_ns()-started)/1e6
            if self.store:self.store.append(report,snapshot=snapshot.as_dict())
            self.states[snapshot.match_id]=deepcopy(report);self.states.move_to_end(snapshot.match_id)
            while len(self.states)>self.maximum_matches:self.states.popitem(last=False)
            self.count+=1
            return deepcopy(report)

    def _present(self,report,now_ms):
        result=deepcopy(report)
        if (result['evaluation_mode']=='live' and result['phase']=='playing' and
                not -self.future_skew<=now_ms-result['observed_at_ms']<=self.maximum_age):
            result.update(status='stale',reason='latest_snapshot_expired',win_probability_a=None,win_probability_b=None,experimental_probability_a=None)
        result['snapshot_age_ms']=now_ms-result['observed_at_ms']
        return result

    def latest(self,match_id,now_ms=None):
        with self.lock:
            report=self.states.get(match_id)
            if report is None and self.store:report=self.store.latest(match_id)
            return self._present(report,int(time.time()*1000) if now_ms is None else now_ms) if report else None

    def health(self):
        with self.lock:return dict(schema='winrate.health.v1',status='ready',dimensions=len(self.specs),active_matches=len(self.states),
            business_state='awaiting_dimensions' if not self.specs else 'awaiting_model' if isinstance(self.backend,NoModel) else 'backend_configured',
            reports_processed=self.count,config_fingerprint=self.config_id,dimension_details_pending=not self.specs,
            engine_fingerprint=self.engine_id,backend_version=self.backend_version,
            model_backend=type(self.backend).__name__,controls_device=False)

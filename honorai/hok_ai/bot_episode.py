"""Episode coverage and evidence-based end-screen detection for native runs."""
from __future__ import annotations

import hashlib
from io import BytesIO
import math
from pathlib import Path

import numpy as np


class EndEvidenceWindow:
    """Allow the result animation to arrive before closing an unknown outcome."""
    def __init__(self,timeout_s=30,probe_interval_s=1):
        if (not math.isfinite(timeout_s) or not 5<=timeout_s<=120 or
                not math.isfinite(probe_interval_s) or not .5<=probe_interval_s<=5):
            raise ValueError('Bounded result-screen timing required')
        self.timeout=timeout_s;self.interval=probe_interval_s;self.reset()

    def reset(self):
        self.started=None;self.frames=0;self.last_probe=None;self.hits=0;self.result=None

    def observe(self,missing,now):
        if not missing:self.reset();return
        if self.started is None:self.started=now
        self.frames+=1

    def probe_due(self,now):
        return self.started is not None and self.frames>=3 and (
            self.last_probe is None or now-self.last_probe>=self.interval)

    def detected(self,result,now):
        self.last_probe=now
        self.hits=self.hits+1 if result in ('defeat','victory') and result==self.result else int(result in ('defeat','victory'))
        self.result=result if result in ('defeat','victory') else None
        return self.hits>=2

    def expired(self,now):
        return self.started is not None and now-self.started>=self.timeout

    def report(self,now):
        return {'missing_clock_frames':self.frames,'elapsed_s':0 if self.started is None else max(0,now-self.started),
            'timeout_s':self.timeout,'probe_interval_s':self.interval,'consecutive_result_screens':self.hits,
            'candidate_result':self.result,
            'missing_clock_is_outcome_evidence':False}


class EndScreenDetector:
    def __init__(self,template,sha256,roi=(680,375,925,465),variants=(),victory_variants=()):
        from PIL import Image
        raw=Path(template).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=sha256:raise ValueError('End-screen reference changed')
        image=Image.open(BytesIO(raw)).convert('RGB')
        self.size=image.size;self.roi=tuple(roi)
        self.mask=self._mask(image)
        if int(self.mask.sum())<300:raise ValueError('Insufficient end-screen text reference')
        self.masks=[self.mask]
        for path,digest in variants:
            raw=Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('End-screen variant changed')
            extra=Image.open(BytesIO(raw)).convert('RGB')
            if extra.size!=self.size:raise ValueError('End-screen reference sizes differ')
            self.masks.append(self._mask(extra))
        self.victory_masks=[]
        for path,digest in victory_variants:
            raw=Path(path).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Victory reference changed')
            extra=Image.open(BytesIO(raw)).convert('RGB')
            if extra.size!=self.size:raise ValueError('Victory reference sizes differ')
            mask=self._victory_mask(extra,(550,60,1045,350))
            if int(mask.sum())<1000:raise ValueError('Insufficient victory text reference')
            self.victory_masks.append(mask)

    def _mask(self,image,roi=None):
        rgb=np.asarray(image.crop(roi or self.roi),dtype=np.int16)
        return (rgb.mean(axis=2)>180)&((rgb.max(axis=2)-rgb.min(axis=2))<45)

    def _victory_mask(self,image,roi):
        rgb=np.asarray(image.crop(roi),dtype=np.float32)
        r,g,b=rgb[...,0],rgb[...,1],rgb[...,2]
        return (r>80)&(r>1.15*g)&(g>1.15*b)

    def classify(self,raw):
        from PIL import Image
        import cv2
        image=Image.open(BytesIO(raw)).convert('RGB')
        if image.size!=self.size:return {'result':None,'reason':'resolution_mismatch','score':0}
        search=self._mask(image,(580,315,1020,535)).astype(np.float32)
        score=0.0
        for reference in self.masks:
            for factor in (.8,.85,.9,.95,1.,1.05,1.1,1.15,1.2):
                template=cv2.resize(reference.astype(np.float32),None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
                value=cv2.matchTemplate(search,template,cv2.TM_CCORR_NORMED)
                score=max(score,float(value.max()))
        victory_score=0.
        if self.victory_masks:
            search=self._victory_mask(image,(490,20,1110,400)).astype(np.float32)
            for reference in self.victory_masks:
                for factor in (.9,.95,1.,1.05,1.1):
                    template=cv2.resize(reference.astype(np.float32),None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
                    value=cv2.matchTemplate(search,template,cv2.TM_CCORR_NORMED)
                    victory_score=max(victory_score,float(value.max()))
        defeat=score>=.90;victory=victory_score>=.94
        result=None if defeat==victory else 'defeat' if defeat else 'victory'
        return {'result':result,'score':victory_score if result=='victory' else score,'defeat_score':score,
                'victory_score':victory_score,'source':'calibrated_result_text_template',
                'ambiguous':defeat and victory,'victory_detection_supported':bool(self.victory_masks)}


class EpisodeTracker:
    def __init__(self):
        self.current=None;self.finished=[];self.missing=0;self.unassigned_missing=0

    def observe(self,frame):
        clock=frame.get('match_clock')
        if not clock:
            self.missing+=1
            if self.current:self.current['unknown_clock_frames']+=1
            else:self.unassigned_missing+=1
            return
        tick=clock['logic_tick_ms'];scope=(frame['session_id'],clock['source_identity'])
        if self.current and (scope!=tuple(self.current['scope']) or tick<self.current['last_tick_ms']):
            self.finish('clock_domain_or_match_changed')
        if self.current is None:
            self.current={'scope':list(scope),'first_tick_ms':tick,'last_tick_ms':tick,'frames':0,
                          'max_gap_ms':0,'unknown_clock_frames':0,'self_camp':frame.get('self_camp'),
                          'started_mid_match':tick>2000,'last_source_sequence':frame['sequence']}
        episode=self.current
        episode['max_gap_ms']=max(episode['max_gap_ms'],tick-episode['last_tick_ms'])
        episode['last_tick_ms']=tick;episode['frames']+=1;episode['last_source_sequence']=frame['sequence']
        if frame.get('self_camp') in (1,2):episode['self_camp']=frame['self_camp']

    def finish(self,reason,result=None):
        if result not in (None,'victory','defeat'):raise ValueError('Unknown visual outcome')
        if self.current is None:return None
        value=self.current.copy()
        camp=value['self_camp']
        winner=(3-camp if result=='defeat' else camp) if result is not None and camp in (1,2) else None
        value.update(reason=reason,visual_result=result,winner=winner,
                     outcome_source='repeated_'+result+'_screen_template' if result else None,
                     complete_start_to_end=(result is not None and not value['started_mid_match'] and
                                            value['max_gap_ms']<=2000 and value['unknown_clock_frames']<=4 and
                                            value.get('capture_gap_count',0)==0),
                     all_game_fields_complete=False)
        self.finished.append(value);self.current=None
        return value

    def report(self):
        return {'episodes':self.finished,'active_episode':self.current,'unknown_clock_frames_total':self.missing,
                'unassigned_unknown_clock_frames':self.unassigned_missing}


class ManualRestartGate:
    """Pause between matches; only fresh advancing native clocks can propose resume."""
    def __init__(self):
        self.waiting=False;self.candidate=None

    def hold(self):
        self.waiting=True;self.candidate=None

    def consider(self,frame):
        if not self.waiting:return False
        clock=frame.get('match_clock')
        if not clock or clock['paused']:
            self.candidate=None;return False
        current=(frame['session_id'],clock['source_identity'],clock['logic_tick_ms'])
        previous=self.candidate;self.candidate=current
        return bool(previous and current[:2]==previous[:2] and 0<current[2]-previous[2]<=2000)

    def resume(self):
        self.waiting=False;self.candidate=None

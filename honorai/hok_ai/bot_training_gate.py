"""Arm only on two fresh advancing early-match observations; never touch the lobby."""
class FreshMatchGate:
    def __init__(self,enabled=False,maximum_start_ms=15000,*,resume_scope=None):
        self.armed=not enabled;self.last=None;self.maximum_start_ms=maximum_start_ms
        if resume_scope is not None and (not isinstance(resume_scope,list) or len(resume_scope)!=2 or
                any(type(v) is not int or v<0 for v in resume_scope)):
            raise ValueError('Resume scope requires an explicit verified session and match clock identity')
        self.resume_scope=resume_scope

    def consider(self,frame):
        if self.armed:return True
        clock=frame.get('match_clock')
        scoped_resume=bool(clock and self.resume_scope==[frame['session_id'],clock['source_identity']])
        if not clock or clock['paused'] or clock['logic_tick_ms']<0 or (not scoped_resume and clock['logic_tick_ms']>self.maximum_start_ms):
            self.last=None;return False
        value=(frame['session_id'],clock['source_identity'],clock['logic_tick_ms'])
        previous=self.last;self.last=value
        self.armed=bool(previous and value[:2]==previous[:2] and 0<value[2]-previous[2]<=2000)
        return self.armed

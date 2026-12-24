"""Conservative structure exclusion; no claim to know tower targeting or attack range."""
import math

from .bot_observation import position


class TowerGuard:
    def __init__(self, config=None):
        config=config or {}
        self.radius=float(config.get('exclusion_radius_raw',11000))
        self.margin=float(config.get('exit_margin_raw',1500))
        self.lookahead=float(config.get('lookahead_raw',5000))
        if not (6000<=self.radius<=20000 and 0<=self.margin<=5000 and 2000<=self.lookahead<=10000):
            raise ValueError('Invalid conservative tower exclusion geometry')
        self.scope=None;self.last_tick=None;self.structures={}

    def observe(self,frame,own):
        clock=frame['match_clock'];tick=clock['logic_tick_ms']
        scope=(frame['session_id'],clock['source_identity'],own['camp'])
        if scope!=self.scope or self.last_tick is not None and tick<self.last_tick:
            self.structures.clear()
        self.scope=scope;self.last_tick=tick
        grouped={}
        # actors() deliberately requires managed identities; raw buildings often lack them.
        for e in frame['entities']:
            p=position(e)
            if e.get('actor_type_raw')!=2 or e.get('camp') not in (1,2) or e['camp']==own['camp'] or p is None:
                continue
            key=(e['camp'],e.get('config_id'),p[0],p[2])
            grouped.setdefault(key,[]).append(e)
        for key,rows in grouped.items():
            health=[e['hp'] for e in rows if isinstance(e.get('hp'),(int,float)) and math.isfinite(e['hp'])]
            if health and max(health)<=0:
                self.structures.pop(key,None)
            else:
                self.structures[key]={'position':[key[2],key[3]],'config_id':key[1],'camp':key[0],
                                      'last_seen_tick_ms':tick,'health_known':bool(health)}

    def clearance(self,point):
        return min((math.hypot(point[0]-s['position'][0],point[2]-s['position'][1])-self.radius-self.margin
                    for s in self.structures.values()),default=math.inf)

    def contains(self,point):
        return self.clearance(point)<0

    def segment_safe(self,start,end,*,covered_structure=None):
        dx,dz=end[0]-start[0],end[2]-start[2];square=dx*dx+dz*dz
        for key,s in self.structures.items():
            if key==covered_structure:continue
            x,z=s['position'];t=max(0,min(1,((x-start[0])*dx+(z-start[2])*dz)/square)) if square else 0
            if math.hypot(start[0]+t*dx-x,start[2]+t*dz-z)<self.radius+self.margin:return False
        return True

    def direction(self,point,desired=None):
        """Escape first, otherwise choose a safe segment closest to the desired heading."""
        if not self.structures:return desired
        escaping=self.contains(point)
        if not escaping and desired is None:return None
        size=math.hypot(*desired) if desired else 0
        wanted=(desired[0]/size,desired[1]/size) if size else None
        if wanted:
            end=[point[0]+self.lookahead*wanted[0],point[1],point[2]+self.lookahead*wanted[1]]
            if not escaping and self.segment_safe(point,end):return desired
        candidates=[(math.cos(i*math.tau/32),math.sin(i*math.tau/32)) for i in range(32)]
        scored=[]
        for dx,dz in candidates:
            end=[point[0]+self.lookahead*dx,point[1],point[2]+self.lookahead*dz]
            if escaping:
                score=self.clearance(end)
                if score<=self.clearance(point)+1:continue
            else:
                if not self.segment_safe(point,end):continue
                score=dx*wanted[0]+dz*wanted[1]
            scored.append((score,dx,dz))
        if not scored:return None
        _,dx,dz=max(scored)
        return dx,dz

    def evidence(self,point):
        return {'source':'raw_enemy_organ_positions','remembered_enemy_structures':len(self.structures),
                'exclusion_radius_raw':self.radius,'exit_margin_raw':self.margin,
                'clearance_raw':self.clearance(point) if self.structures else None,
                'actual_attack_range_calibrated':False,'tower_target_or_aggro_known':False}

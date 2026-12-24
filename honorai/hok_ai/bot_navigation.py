"""Routing over observed hero movement, not an extracted collision/navmesh map."""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

from .bot_observation import active, actors, identity


def flat(point):
    return (float(point[0]),float(point[2]))


class MovementGraph:
    def __init__(self, map_key, cell_size=1500):
        if not map_key or not 250<=cell_size<=4000:
            raise ValueError('Explicit map key and bounded graph cell size required')
        self.map_key,self.cell_size=map_key,cell_size
        self.points={};self.edges={};self.previous={};self.scope=None
        self.accepted_steps=0
        self.blocked={};self.queries=0

    def cell(self,point):
        x,z=flat(point)
        return (math.floor(x/self.cell_size),math.floor(z/self.cell_size))

    def observe(self,frame):
        clock=frame.get('match_clock')
        scope=(frame['session_id'],clock['source_identity']) if clock else None
        if scope!=self.scope:
            self.previous.clear();self.scope=scope
        if not clock or clock['paused']:
            self.previous.clear();return
        tick=clock['logic_tick_ms'];following={}
        for entity in actors(frame):
            control=entity.get('client_control') or {}
            if entity['kind']!='heroes' or not active(entity) or control.get('frozen') or control.get('no_move'):
                continue
            key=identity(entity);point=list(entity['position_raw'])
            skill_cd={s['core_slot']:s['cooldown_ms'] for s in entity.get('client_skills') or [] if s}
            before=self.previous.get(key)
            following[key]=(tick,point,skill_cd)
            if not before:continue
            dt=tick-before[0]
            if dt==0:
                following[key]=before;continue
            if not 80<=dt<=1200 or abs(point[1]-before[1][1])>300:continue
            length=math.dist(flat(point),flat(before[1]))
            if length<80 or length>6000 or length/dt>9:continue
            if any(cd>0>=before[2].get(slot,1) for slot,cd in skill_cd.items()):continue
            first,second=self.cell(before[1]),self.cell(point)
            if len(self.points)>=50000 and (first not in self.points or second not in self.points):continue
            self.points.setdefault(first,flat(before[1]));self.points.setdefault(second,flat(point))
            if first!=second:
                distance=max(1,math.dist(self.points[first],self.points[second]))
                self.edges.setdefault(first,{})[second]=distance
                self.edges.setdefault(second,{})[first]=distance
            self.accepted_steps+=1
        self.previous=following

    def penalize(self,edge):
        if edge:
            first,second=map(tuple,edge)
            self.blocked[frozenset((first,second))]=self.queries+40

    def route(self,start,goal):
        self.queries+=1
        if self.blocked:self.blocked={edge:until for edge,until in self.blocked.items() if until>=self.queries}
        if len(self.points)<3:return None
        start,goal=flat(start),flat(goal)
        anchor=min(self.points,key=lambda k:math.dist(start,self.points[k]))
        anchor_gap=math.dist(start,self.points[anchor])
        if anchor_gap>5000:return None
        targets=heapq.nsmallest(12,self.points,key=lambda k:math.dist(goal,self.points[k]))
        # A graph frontier is useful only if it gets reasonably close to this objective.
        if math.dist(goal,self.points[targets[0]])>18000:return None
        # Dijkstra distances are final once popped. Stop when all eligible
        # destinations are finalized; unreachable targets still exhaust the
        # reachable component. The destination scoring and path stay identical.
        remaining={t for t in targets if math.dist(start,self.points[t])>2200}
        if not remaining:return None
        distances={anchor:0.0};parents={};heap=[(0.0,anchor)];settled=set()
        while heap:
            cost,node=heapq.heappop(heap)
            if cost!=distances[node]:continue
            if node in remaining:
                settled.add(node);remaining.remove(node)
                if not remaining:break
            for other,length in self.edges.get(node,{}).items():
                if self.blocked and self.blocked.get(frozenset((node,other)),0)>=self.queries:continue
                candidate=cost+length
                if candidate<distances.get(other,math.inf):
                    distances[other]=candidate;parents[other]=node;heapq.heappush(heap,(candidate,other))
        reachable=[t for t in targets if t in settled]
        if not reachable:return None
        destination=min(reachable,key=lambda t:4*math.dist(goal,self.points[t])+.25*distances[t])
        chain=[destination]
        while chain[-1]!=anchor:chain.append(parents[chain[-1]])
        chain.reverse()
        if len(chain)<2:return None
        # Follow actual graph vertices; do not smooth paths across unobserved wall corners.
        index=0 if anchor_gap>2000 else 1
        point=self.points[chain[index]]
        edge=[list(chain[0]),list(chain[1])]
        return {'waypoint':[point[0],0,point[1]],'first_edge':edge,
                'vertices':len(chain),'path_length_raw':distances[destination],
                'start_anchor_gap_raw':anchor_gap,'goal_frontier_gap_raw':math.dist(goal,self.points[destination]),
                'source':'observed_hero_movement_graph','collision_map_verified':False}

    def save(self,path):
        value={'schema':'observed-movement-graph-v1','map_key':self.map_key,'cell_size':self.cell_size,
               'accepted_steps':self.accepted_steps,'points':[[*k,*v] for k,v in self.points.items()],
               'edges':[[*a,*b,cost] for a,others in self.edges.items() for b,cost in others.items() if a<b],
               'collision_map_verified':False}
        Path(path).write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8')

    @classmethod
    def load(cls,path,map_key):
        value=json.loads(Path(path).read_text(encoding='utf-8'))
        if value.get('schema')!='observed-movement-graph-v1' or value['map_key']!=map_key:
            raise ValueError('Navigation graph map/schema mismatch')
        model=cls(map_key,value['cell_size'])
        for x,z,px,pz in value['points']:
            if not all(math.isfinite(v) for v in (x,z,px,pz)):raise ValueError('Nonfinite graph point')
            model.points[(x,z)]=(px,pz)
        if len(model.points)>50000:raise ValueError('Graph node bound exceeded')
        for x,z,xx,zz,length in value['edges']:
            a,b=(x,z),(xx,zz)
            if a not in model.points or b not in model.points or not math.isfinite(length) or length<=0:
                raise ValueError('Invalid observed movement edge')
            model.edges.setdefault(a,{})[b]=length;model.edges.setdefault(b,{})[a]=length
        model.accepted_steps=value['accepted_steps']
        return model

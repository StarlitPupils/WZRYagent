"""Bounded compressed cooperative replay, preserving one-client provenance per row."""
from collections import OrderedDict
from array import array
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

from .atomic_json import save
from .bot_observation import actors,active,identity
from .bot_rich_features import rich_features,DIM
from .bot_reward import ACTIONS
from .bot_team import SCHEMA,MACROS,team_reward
from .observation_views import NativeFrame

ARRAY_SHAPES={'local':(5,DIM),'entities':(10,DIM),'present':(5,),'entity_present':(10,),
    'next_entities':(10,DIM),'next_entity_present':(10,),'actions':(5,),'action_known':(5,),
    'directions':(5,),'direction_known':(5,),'macros':(5,),'macro_known':(5,),'reward':(),'terminal':(),
    'entity_side':(10,),'next_entity_side':(10,)}
BOOL_FIELDS={'present','entity_present','next_entity_present','action_known','direction_known','macro_known','terminal'}
INT_FIELDS={'actions','directions','macros','entity_side','next_entity_side'}

def row_token(item):
    return tuple(str(item[k]) for k in ('source_run','agent','session_id','clock_source','from_sequence','to_sequence'))


def macro_teacher(label):
    intent=label.get('team_intent') or {}
    if (label.get('decision_source')=='team_role_assignment' and label.get('target_identity') is not None and
            intent.get('target_identity')==label['target_identity'] and intent.get('macro') in MACROS):return intent['macro']
    return {'advance_lane':'lane','farm_jungle':'farm','fight_hero':'fight','gank_hero':'fight',
        'assist_ally':'assist','protect_ally':'assist','retreat':'retreat'}.get(label.get('macro'))

def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def team_heroes(frame):
    camp=frame.get('self_camp');heroes=[e for e in actors(frame) if e['kind']=='heroes' and e['camp'] in (1,2)]
    if camp not in (1,2) or any(sum(e['camp']==c for e in heroes)>5 for c in (1,2)):
        raise ValueError('Unverified five-vs-five hero population')
    return camp,heroes


def encode_team(frame,roster):
    frame=frame if isinstance(frame,NativeFrame) else NativeFrame(frame)
    camp,heroes=team_heroes(frame)
    local=np.zeros((5,DIM),np.float32);present=np.zeros(5,bool);signature=[None]*5
    entity=np.zeros((10,DIM),np.float32);entity_present=np.zeros(10,bool);entity_side=np.zeros(10,np.int64)
    vectors={identity(e):rich_features(frame,e) for e in heroes}
    for spec in roster:
        role=spec['role_id'];matches=[e for e in heroes if e['camp']==camp and e.get('presentation_config_id')==spec['hero_id']]
        if len(matches)==1:
            own=matches[0];local[role]=vectors[identity(own)];present[role]=active(own);signature[role]=list(identity(own))
    ordered=sorted(heroes,key=lambda e:(e['camp']!=camp,identity(e)))
    for index,e in enumerate(ordered):
        entity[index]=vectors[identity(e)];entity_present[index]=True;entity_side[index]=1 if e['camp']==camp else 2
    return {'local':local,'entities':entity,'present':present,'entity_present':entity_present,'entity_side':entity_side,'signature':signature}


class TeamReplayWriter:
    def __init__(self,directory,roster,binding,*,source_run,episode_index,allowed_sequences=None,chunk_rows=128):
        if type(chunk_rows) is not int or not 16<=chunk_rows<=512:raise ValueError('Bounded cooperative chunk size required')
        self.root=Path(directory);self.root.mkdir(parents=True,exist_ok=False)
        self.roster=roster;self.binding=binding;self.source=str(Path(source_run).resolve());self.episode=episode_index
        self.allowed=allowed_sequences;self.chunk_rows=chunk_rows;self.previous=None;self.arrays=[];self.metadata=[];self.chunks=[];self.count=0
        self.skips={};self.closed=False;self.last_comparable=None;self.outcome_credit=None

    def seed(self,frame,label,dispatch):
        team_heroes(frame)
        self.previous=(frame,{'label':label,'dispatch':dispatch},None)

    def observe(self,frame,operation):
        if frame['sequence']!=operation['label']['source_sequence']:raise ValueError('Team action/observation sequence mismatch')
        if operation.get('capture_reset') or not operation.get('learning_active',True):self.previous=None
        if not operation.get('learning_active',True):return
        if not frame.get('match_clock') or frame.get('self_camp') not in (1,2):
            self.previous=None;return
        # Replayed prefixes still establish reward/outcome continuity. Encode
        # features only for transitions selected for this incremental cache.
        team_heroes(frame)
        current=None
        if self.previous:
            before,prior,encoded=self.previous;reward=team_reward(before,frame)
            if reward['valid']:
                clock=before['match_clock']
                self.last_comparable={'source_run':self.source,'agent':self.binding['slot_id'],
                    'session_id':before['session_id'],'clock_source':clock['source_identity'],
                    'from_sequence':before['sequence'],'to_sequence':frame['sequence'],
                    'to_tick_ms':frame['match_clock']['logic_tick_ms'],'self_camp':before['self_camp']}
            if reward['valid'] and (self.allowed is None or frame['sequence'] in self.allowed):
                if encoded is None:encoded=encode_team(before,self.roster)
                current=encode_team(frame,self.roster)
                arrays={k:encoded[k] for k in ('local','entities','present','entity_present','entity_side')}
                arrays.update(next_entities=current['entities'],next_entity_present=current['entity_present'],
                    actions=np.zeros(5,np.int64),action_known=np.zeros(5,bool),directions=np.zeros(5,np.int64),
                    direction_known=np.zeros(5,bool),macros=np.zeros(5,np.int64),macro_known=np.zeros(5,bool),reward=np.float32(reward['reward']),
                    terminal=np.bool_(False),next_entity_side=current['entity_side'])
                label=prior['label'];role=self.binding['role_id'];clock=before['match_clock']
                if prior['dispatch'].get('executed') and label.get('action') in ACTIONS and encoded['present'][role] and label.get('actor_identity') is not None and label['actor_identity']==encoded['signature'][role]:
                    arrays['actions'][role]=ACTIONS.index(label['action']);arrays['action_known'][role]=True
                    direction=label.get('world_direction')
                    if label['action']=='MOVE' and direction and len(direction)==2 and all(math.isfinite(x) for x in direction) and math.hypot(*direction)>0:
                        sign=1 if before['self_camp']==1 else -1
                        arrays['directions'][role]=round(math.atan2(sign*direction[1],sign*direction[0])/(2*math.pi)*16)%16
                        arrays['direction_known'][role]=True
                    macro=macro_teacher(label)
                    if macro in MACROS:arrays['macros'][role]=MACROS.index(macro);arrays['macro_known'][role]=True
                metadata={'source_run':self.source,'dataset_episode_index':self.episode,'agent':self.binding['slot_id'],
                    'session_id':before['session_id'],'clock_source':clock['source_identity'],'from_sequence':before['sequence'],'to_sequence':frame['sequence'],
                    'from_tick_ms':clock['logic_tick_ms'],'to_tick_ms':frame['match_clock']['logic_tick_ms'],
                    'local_signature':encoded['signature'],'next_signature':current['signature'],
                    'coverage':reward['coverage'],'causal_credit_verified':False,'cross_client_join':False}
                self.arrays.append(arrays);self.metadata.append(metadata);self.count+=1
                if len(self.arrays)>=self.chunk_rows:self.flush()
            elif not reward['valid']:
                reason=reward['reason'];self.skips[reason]=self.skips.get(reason,0)+1
        self.previous=(frame,operation,current)

    def flush(self):
        if not self.arrays:return
        number=len(self.chunks);data=self.root/f'chunk-{number:06d}.npz';meta=self.root/f'chunk-{number:06d}.jsonl'
        np.savez_compressed(data,**{key:np.stack([a[key] for a in self.arrays]) for key in ARRAY_SHAPES})
        meta.write_text(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in self.metadata),encoding='utf-8')
        self.chunks.append({'data':data.name,'metadata':meta.name,'rows':len(self.arrays),
            'sha256':digest_file(data),'metadata_sha256':digest_file(meta)})
        self.arrays.clear();self.metadata.clear()

    def set_outcome(self,outcome):
        if not isinstance(outcome,dict):return
        episode=(outcome or {}).get('episode') or {};last=self.last_comparable
        if not last or not outcome.get('valid') or outcome.get('terminal') is not True:return
        if (episode.get('winner') not in (1,2) or episode.get('self_camp')!=last['self_camp'] or
                not episode.get('outcome_source') or episode.get('scope')!=[last['session_id'],last['clock_source']] or
                not 0<=episode.get('last_tick_ms',-1)-last['to_tick_ms']<=2000):return
        value=outcome.get('reward')
        if type(value) not in (int,float) or not math.isfinite(value) or value*(1 if episode['winner']==episode['self_camp'] else -1)<=0:raise ValueError('Invalid verified team outcome')
        self.outcome_credit={'transition':last,'reward':value,'episode':episode,'team_views_not_summed':True}

    def close(self):
        if self.closed:return
        self.flush();self.previous=None;self.closed=True
        save(self.root/'manifest.json',{'schema':SCHEMA,'rows':self.count,'chunks':self.chunks,'source_run':self.source,
            'slot':self.binding['slot_id'],'role_id':self.binding['role_id'],'episode_index':self.episode,
            'unobserved_actions_imputed':False,'cross_client_join':False,'training_mode':'offline_shared_actor_centralized_critic',
            'feature_schema':'native-policy-rich-v1-128','feature_storage':'float32 as originally computed',
            'on_policy_rollout':False,'skips':self.skips,'outcome_credit':self.outcome_credit})

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()


class RowLocations:
    """Bounded chunk/row addresses without one Python tuple per transition."""
    def __init__(self):self.chunks=array('I');self.rows=array('I')
    def append(self,value):
        chunk,row=value;self.chunks.append(chunk);self.rows.append(row)
    def __len__(self):return len(self.chunks)
    def __getitem__(self,index):
        if isinstance(index,slice):return list(zip(self.chunks[index],self.rows[index]))
        return self.chunks[index],self.rows[index]


def shared_metadata(item):
    value={sys.intern(key):field for key,field in item.items()}
    for key in ('source_run','agent'):
        if type(value.get(key)) is str:value[key]=sys.intern(value[key])
    return value


class TeamDataset:
    """Only metadata stays resident; at most two feature chunks are decompressed."""
    def __init__(self,directories,max_metadata_rows=500000,*,action_exclusions=None):
        self.metadata=[];self.locations=RowLocations();self.chunks=[];self.cache=OrderedDict();seen={};credits=[]
        for directory in dict.fromkeys(map(str,directories)):
            root=Path(directory);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
            if manifest.get('schema')!=SCHEMA or manifest.get('on_policy_rollout') is not False:raise ValueError('Expected cooperative offline replay')
            if manifest.get('outcome_credit'):credits.append(manifest['outcome_credit'])
            count=0
            for row in manifest['chunks']:
                for key,sha in [('data','sha256'),('metadata','metadata_sha256')]:
                    if Path(row[key]).name!=row[key] or digest_file(root/row[key])!=row[sha]:raise ValueError('Cooperative chunk hash mismatch')
                metadata=[shared_metadata(json.loads(line)) for line in (root/row['metadata']).read_text(encoding='utf-8').splitlines()]
                if len(metadata)!=row['rows']:raise ValueError('Cooperative metadata count mismatch')
                number=len(self.chunks);self.chunks.append((root/row['data'],row['rows']))
                for index,item in enumerate(metadata):
                    token=row_token(item)
                    if token in seen:raise ValueError('Duplicate cooperative transition')
                    seen[token]=len(self.metadata);self.metadata.append(item);self.locations.append((number,index));count+=1
                    if len(self.metadata)>max_metadata_rows:raise ValueError('Cooperative metadata memory budget exceeded; source chunks retained')
            if count!=manifest['rows']:raise ValueError('Cooperative manifest row count mismatch')
        self.credits={}
        for credit in credits:
            token=row_token(credit['transition']);value=credit['reward']
            if token not in seen:raise ValueError('Team outcome references an unavailable transition')
            if token in self.credits and self.credits[token]!=value:raise ValueError('Conflicting team outcomes')
            self.credits[token]=value
        self.credits={seen[k]:v for k,v in self.credits.items()}
        self.action_exclusions={};self.action_exclusion_provenance=None
        if action_exclusions is not None:
            path=Path(action_exclusions);raw=path.read_bytes();overlay=json.loads(raw)
            if overlay.get('schema')!='native-team-action-exclusions-v1':raise ValueError('Invalid cooperative action exclusion schema')
            for item in overlay['actions']:
                token=row_token(item['transition']);role=item['role_id'];action=item['action']
                if token not in seen or type(role) is not int or not 0<=role<5 or action not in ACTIONS or not item.get('reason'):
                    raise ValueError('Invalid or unavailable cooperative action exclusion')
                key=(seen[token],role);expected=ACTIONS.index(action)
                if key in self.action_exclusions:raise ValueError('Duplicate cooperative action exclusion')
                self.action_exclusions[key]=expected
            self.action_exclusion_provenance={'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),
                'excluded_known_actions':len(self.action_exclusions),'raw_data_or_feature_arrays_removed':False}

    def _chunk(self,index):
        if index not in self.cache:
            path,n=self.chunks[index]
            with np.load(path,allow_pickle=False) as data:
                if set(data.files)!=set(ARRAY_SHAPES):raise ValueError('Cooperative array schema mismatch')
                arrays={k:data[k] for k in ARRAY_SHAPES}
            for key,shape in ARRAY_SHAPES.items():
                array=arrays[key]
                expected=np.dtype(bool if key in BOOL_FIELDS else np.int64 if key in INT_FIELDS else np.float32)
                if array.shape!=(n,*shape) or array.dtype!=expected or not np.isfinite(array).all():raise ValueError('Invalid cooperative array shape/type/value')
            if any(np.any((arrays[k]<0)|(arrays[k]>=maximum)) for k,maximum in [('actions',len(ACTIONS)),('directions',16),('macros',len(MACROS)),('entity_side',3),('next_entity_side',3)]):raise ValueError('Invalid cooperative labels')
            if np.any(arrays['action_known']&~arrays['present']):raise ValueError('Action label for unobserved actor')
            self.cache[index]=arrays
            while len(self.cache)>2:self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]

    def fetch(self,indices):
        indices=np.asarray(indices,dtype=np.int64);shape=indices.shape
        result={k:np.zeros((*shape,*tail),dtype=bool if k in BOOL_FIELDS else np.int64 if k in INT_FIELDS else np.float32) for k,tail in ARRAY_SHAPES.items()}
        groups={}
        for position,index in enumerate(indices.ravel()):
            if index==-1:continue
            if index<0:raise ValueError('Only -1 is a padding index')
            if index>=len(self.locations):raise ValueError('Cooperative index outside dataset')
            chunk,row=self.locations[index];groups.setdefault(chunk,[]).append((position,row))
        for chunk,positions in groups.items():
            arrays=self._chunk(chunk);dest,source=zip(*positions)
            for key,tail in ARRAY_SHAPES.items():result[key].reshape((-1,*tail))[list(dest)]=arrays[key][list(source)]
        for position,index in enumerate(indices.ravel()):
            if index in self.credits:
                result['reward'].reshape(-1)[position]+=self.credits[index];result['terminal'].reshape(-1)[position]=True
            for role in range(5):
                expected=self.action_exclusions.get((int(index),role))
                if expected is None:continue
                if (not result['action_known'].reshape(-1,5)[position,role] or
                        result['actions'].reshape(-1,5)[position,role]!=expected):
                    raise ValueError('Excluded action differs from verified replay')
                for key in ('action_known','direction_known','macro_known'):result[key].reshape(-1,5)[position,role]=False
        return result

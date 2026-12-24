"""Inference-only checkpoint loading without materializing optimizer state."""
import hashlib
from pathlib import Path

class FrozenObserver:
    def __init__(self,device='cuda'):
        import torch
        self.device=torch.device(device);self.model=None;self.sha=None;self.trained_pairs=set()
    def load(self,path):
        import torch
        from .observer_networks import InteractionObserverPolicy,PROFILES,SCALED_SCHEMA
        path=Path(path)
        def digest():
            with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
        before=digest()
        try:checkpoint=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        except RuntimeError as error:
            if 'mmap can only be used with files saved with' not in str(error):raise
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        architecture=checkpoint.get('architecture','legacy')
        # Preserve the established parameter construction/GRU flattening path.
        # Mapped optimizer storages are never materialized or touched.
        if checkpoint.get('schema')==SCALED_SCHEMA and architecture in PROFILES:
            model=InteractionObserverPolicy(checkpoint['teacher_hero_ids'],architecture)
        elif checkpoint.get('schema')=='native-observer-temporal-policy-v3' and architecture=='legacy':
            from .bot_observer_training import ObserverPolicy
            model=ObserverPolicy(checkpoint['teacher_hero_ids'])
        else:raise ValueError('Observer checkpoint schema/architecture mismatch')
        model.load_state_dict(checkpoint['model'],strict=True)
        model=model.to(self.device).eval()
        if digest()!=before:raise ValueError('Frozen observer checkpoint changed while loading')
        self.model=model;self.sha=before
        self.trained_pairs={tuple(pair) for pair in checkpoint.get('trained_role_hero_pairs',[])}

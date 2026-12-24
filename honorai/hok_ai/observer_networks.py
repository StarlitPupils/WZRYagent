"""Explicit, bounded observer architectures; old checkpoints keep their layout."""
import torch
from torch import nn
from .bot_observer import HEROES, SLOTS
from .bot_learning import MACROS

SCALED_SCHEMA = 'native-observer-temporal-policy-v4'
PROFILES = {
    'interaction-medium': dict(entity=128, hidden=512, layers=3, interaction_layers=2),
    'interaction-large': dict(entity=192, hidden=768, layers=4, interaction_layers=3),
}


class InteractionObserverPolicy(nn.Module):
    """Permutation-equivariant ten-player interactions plus recurrent actor history.

    Only past/completed observations enter the GRU. Entity attention operates
    within each time step; no token can attend to a future frame.
    """
    def __init__(self, teacher_heroes=HEROES, architecture='interaction-medium'):
        super().__init__()
        if architecture not in PROFILES:
            raise ValueError('Unknown bounded observer architecture')
        self.architecture = architecture
        p = PROFILES[architecture]; width, hidden = p['entity'], p['hidden']
        self.register_buffer('teacher_hero_ids', torch.tensor(teacher_heroes, dtype=torch.long))
        self.role = nn.Embedding(6, 32); self.hero = nn.Embedding(1024, 32)
        self.players = nn.Sequential(nn.Linear(16, width), nn.LayerNorm(width), nn.GELU())
        layer = nn.TransformerEncoderLayer(width, 4, width*4, dropout=0.,
                                           batch_first=True, activation='gelu', norm_first=True)
        self.interaction = nn.TransformerEncoder(layer, p['interaction_layers'], enable_nested_tensor=False)
        self.query = nn.Linear(128, width)
        self.encoder = nn.Sequential(nn.Linear(144+width+64, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.temporal = nn.GRU(hidden, hidden, num_layers=p['layers'], batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.direction = nn.Linear(hidden, 17)
        self.skill = nn.Linear(hidden, len(SLOTS))
        self.macro = nn.Linear(hidden, len(MACROS))
        self.effect = nn.Linear(hidden, 3)

    def forward(self, x, roles, players, player_mask):
        role_ids, hero_ids = (roles[:, 0], roles[:, 1]) if roles.ndim == 2 else (roles, self.teacher_hero_ids[roles])
        batch, steps = x.shape[:2]; valid = player_mask.bool().reshape(-1, 10)
        # Replace unreadable tokens BEFORE attention. A safe dummy avoids all-masked
        # softmax NaNs; its contribution is removed using the original mask.
        clean = players.masked_fill(~player_mask.bool()[..., None], 0.)
        tokens = self.players(clean).reshape(-1, 10, self.query.out_features)
        safe = valid.clone(); safe[:, 0] |= ~safe.any(-1)
        tokens = self.interaction(tokens, src_key_padding_mask=~safe).reshape(batch, steps, 10, -1)
        query = self.query(x[:, :, :128]).unsqueeze(-2)
        scores = (tokens*query).sum(-1)/(query.shape[-1]**.5)
        weights = torch.softmax(scores.masked_fill(~player_mask.bool(), -1e4), -1)*player_mask
        weights = weights/weights.sum(-1, keepdim=True).clamp_min(1e-8)
        pooled = (tokens*weights[..., None]).sum(-2)
        role = self.role(role_ids)[:, None].expand(-1, steps, -1)
        hero = self.hero(hero_ids)[:, None].expand(-1, steps, -1)
        encoded = self.encoder(torch.cat((x, pooled, role, hero), -1))
        history, _ = self.temporal(encoded)
        z = self.norm(history[:, -1])
        return self.direction(z), self.skill(z), self.macro(z), self.effect(z)

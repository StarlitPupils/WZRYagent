from __future__ import annotations

import math
import torch
from torch import nn
from torch.distributions import Categorical

from .features import DIRECTIONS, ENTITY_DIM, GLOBAL_DIM, GRID_CHANNELS, SCALAR_DIM


def masked_distribution(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    if not bool(mask.any(-1).all()):
        raise ValueError("All-masked distribution: caller must provide a NOOP fallback")
    return Categorical(logits=logits.masked_fill(~mask.bool(), -1e9))


class SharedPolicy(nn.Module):
    """Shared entity/spatial encoder; independent per-agent recurrent states."""

    def __init__(self, hidden_size: int = 256):
        super().__init__()
        self.hidden_size = hidden_size
        self.hero_embedding = nn.Embedding(8192, 16, padding_idx=0)
        self.entity_encoder = nn.Sequential(nn.Linear(ENTITY_DIM+16, 96), nn.ReLU(), nn.Linear(96, 96))
        self.query = nn.Linear(96, 96)
        self.spatial = nn.Sequential(nn.Conv2d(GRID_CHANNELS, 16, 3, stride=2), nn.ReLU(),
                                     nn.Conv2d(16, 24, 3, stride=2), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.scalar = nn.Sequential(nn.Linear(SCALAR_DIM, 48), nn.ReLU())
        self.role_embedding = nn.Embedding(5, 16)
        self.fusion = nn.Sequential(nn.Linear(96 + 96 + 48 + 16, hidden_size), nn.ReLU())
        self.gru = nn.GRUCell(hidden_size, hidden_size)
        self.adapters = nn.ModuleList([nn.Sequential(nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
                                                     nn.Linear(hidden_size // 2, hidden_size)) for _ in range(5)])
        self.macro_head = nn.Linear(hidden_size, 11)
        self.macro_embedding = nn.Embedding(11, 16)
        self.what_head = nn.Linear(hidden_size + 16, 9)
        self.what_embedding = nn.Embedding(9, 16)
        self.pointer_query = nn.Linear(hidden_size + 32, 96)
        self.none_key = nn.Parameter(torch.zeros(1, 1, 96))
        self.direction_head = nn.Linear(hidden_size + 32, DIRECTIONS)
        self.local_value = nn.Linear(hidden_size, 1)

    def initial_state(self, count: int, device=None) -> torch.Tensor:
        return torch.zeros(count, self.hidden_size, device=device or next(self.parameters()).device)

    def forward(self, batch: dict[str, torch.Tensor], hidden: torch.Tensor,
                actions: torch.Tensor | None = None, deterministic: bool = False):
        entity = self.entity_encoder(torch.cat([batch["entities"], self.hero_embedding(batch["hero_ids"])], -1))
        scores = (entity * self.query(entity[:, :1])).sum(-1) / math.sqrt(96)
        scores = scores.masked_fill(~batch["entity_mask"].bool(), -1e9)
        pooled = (scores.softmax(-1).unsqueeze(-1) * entity).sum(1)
        fused = self.fusion(torch.cat([pooled, self.spatial(batch["grid"]), self.scalar(batch["scalar"]),
                                      self.role_embedding(batch["role"])], -1))
        next_hidden = self.gru(fused, hidden)
        adapters = torch.stack([layer(next_hidden) for layer in self.adapters], 1)
        row = torch.arange(len(hidden), device=hidden.device)
        latent = next_hidden + adapters[row, batch["role"]]
        macro_dist = Categorical(logits=self.macro_head(latent))
        choose = lambda dist, index: (actions[:, index] if actions is not None else
                                     dist.logits.argmax(-1) if deterministic else dist.sample())
        macro = choose(macro_dist, 0)
        macro_active = batch.get("macro_active", torch.ones_like(macro, dtype=torch.bool))
        if actions is None:
            macro = torch.where(macro_active, macro, batch.get("macro_previous", torch.zeros_like(macro)))
        context = torch.cat([latent, self.macro_embedding(macro)], -1)
        what_dist = masked_distribution(self.what_head(context), batch["what_mask"])
        what = choose(what_dist, 1)
        context = torch.cat([context, self.what_embedding(what)], -1)
        keys = torch.cat([self.none_key.expand(len(hidden), -1, -1), entity], 1)
        pointer_logits = (keys * self.pointer_query(context).unsqueeze(1)).sum(-1) / math.sqrt(96)
        target_dist = masked_distribution(pointer_logits, batch["target_mask"][row, what])
        target = choose(target_dist, 2)
        direction_dist = Categorical(logits=self.direction_head(context))
        direction = choose(direction_dist, 3)
        directional = batch["direction_active"][row, what]
        if actions is None:
            direction = torch.where(directional, direction, torch.zeros_like(direction))
        log_prob = (macro_dist.log_prob(macro) * macro_active + what_dist.log_prob(what)
                    + target_dist.log_prob(target) + direction_dist.log_prob(direction) * directional)
        entropy = (macro_dist.entropy() * macro_active + what_dist.entropy()
                   + target_dist.entropy() + direction_dist.entropy() * directional)
        return torch.stack([macro, what, target, direction], -1), log_prob, entropy, self.local_value(latent).squeeze(-1), next_hidden


class CentralCritic(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(GLOBAL_DIM, width), nn.Tanh(), nn.Linear(width, width),
                                 nn.Tanh(), nn.Linear(width, 5))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)

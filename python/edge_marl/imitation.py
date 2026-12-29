"""Behavior cloning on short per-agent sequences, using CPU only."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .policy import Policy


@dataclass
class Trajectories:
    own: torch.Tensor
    peers: torch.Tensor
    visible: torch.Tensor
    options: torch.Tensor
    legal: torch.Tensor
    dt: torch.Tensor
    actions: torch.Tensor

    def batch(self, indices):
        return [
            t[indices]
            for t in (
                self.own,
                self.peers,
                self.visible,
                self.options,
                self.legal,
                self.dt,
                self.actions,
            )
        ]


def fit(policy: Policy, data: Trajectories, steps: int, batch: int, seed: int):
    """Train with truncated recurrent windows. Return mean CE over the last updates."""
    if steps < 1 or batch < 1 or not len(data.own):
        raise ValueError("Training needs data and a positive batch and step count")
    if data.dt.shape != (*data.actions.shape, 1):
        raise ValueError("Trajectory time must have shape [batch, steps, 1]")
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.003, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0003)
    history = []
    policy.train()
    for _ in range(steps):
        indices = torch.randint(len(data.own), (batch,), generator=generator)
        own, peers, visible, options, legal, dt, labels = data.batch(indices)
        state = own.new_zeros(batch, policy.hidden_size)
        active = torch.ones_like(labels, dtype=torch.bool)
        logits, _ = policy.sequence(own, peers, visible, options, legal, state, dt, active)
        # Only examples with a real choice carry a supervised signal.
        choices = legal.any(-1)
        if not choices.any():
            continue
        loss = F.cross_entropy(logits[choices], labels[choices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        history.append(loss.item())
    if not history:
        raise ValueError("No decision examples in training set")
    policy.eval()
    return sum(history[-50:]) / len(history[-50:])

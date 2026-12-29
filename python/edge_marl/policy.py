"""Batched FP32 reference for the C17 actor."""

import torch
from torch import Tensor, nn

from .schema import Schema


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    count = mask.sum(1, keepdim=True).clamp_min(1)
    return x.masked_fill(~mask[..., None], 0).sum(1) / count


def relative_ranks(encoded: Tensor, legal: Tensor, capacity: int) -> Tensor:
    """Soft channel-wise ranks of submitted options. Wait keeps its encoding."""
    if encoded.size(1) == 1:
        return encoded
    x = encoded[:, 1:]
    comparisons = ((x[:, :, None, :] - x[:, None, :, :]) * 256).clamp(-1, 1)
    ranks = ((1 + comparisons) * legal[:, None, 1:, None]).sum(2) / (capacity - 1)
    return torch.cat([encoded[:, :1], ranks], dim=1)


class Policy(nn.Module):
    hidden_size = 128

    def __init__(self, schema: Schema, *, refinement_steps: int = 0, relative_rank: bool = False):
        super().__init__()
        if type(refinement_steps) is not int or not 0 <= refinement_steps <= 4:
            raise ValueError("Expected an integer refinement depth from 0 to 4")
        if type(relative_rank) is not bool or (relative_rank and refinement_steps):
            raise ValueError("Relative ranking requires a boolean flag and zero refinement steps")
        self.schema = schema
        self.refinement_steps = refinement_steps
        self.relative_rank = relative_rank
        own, peer, option = schema.dimensions
        self.own = nn.Linear(own, 32)
        self.peer = nn.Linear(peer, 16)
        self.option = nn.Linear(option, 32)
        self._build_cell()
        self.score = nn.Linear(128 + 32, 32)
        self.out = nn.Linear(32, 1)
        if refinement_steps:
            self.refine = nn.Linear(64, 32)

    def _build_cell(self):
        self.trunk = nn.Linear(82 + self.hidden_size, 128)
        self.left = nn.Linear(128, 128)
        self.right = nn.Linear(128, 128)
        self.time_a = nn.Linear(128, 128)
        self.time_b = nn.Linear(128, 128)

    def recurrent(self, z: Tensor, hidden: Tensor, dt: Tensor) -> Tensor:
        # [B] would silently apply the wrong clock when B equals hidden_size.
        if dt.shape != (z.shape[0], 1) or hidden.shape != (z.shape[0], self.hidden_size):
            raise ValueError("Expected dt [B,1] and hidden [B,128]")
        u = self.trunk(torch.cat([z, hidden], 1)).tanh()
        gate = (self.time_a(u) * dt + self.time_b(u)).sigmoid()
        return (1 - gate) * self.left(u).tanh() + gate * self.right(u).tanh()

    def forward(self, own, peers, peer_mask, options, legal, hidden, dt):
        """Score submitted options, prepending wait. dt is in model periods."""
        batch = own.shape[0]
        if peers.size(1) > self.schema.max_peers or options.size(1) >= self.schema.max_options:
            raise ValueError("Input exceeds model capacity")
        if peer_mask.shape != peers.shape[:2] or legal.shape != options.shape[:2]:
            raise ValueError("A mask is missing a row or batch dimension")
        if peer_mask.dtype != torch.bool or legal.dtype != torch.bool:
            raise ValueError("Expected boolean masks")
        # Mask before projection so ignored NaNs cannot poison the backward pass.
        peers = peers.masked_fill(~peer_mask[..., None], 0)
        options = options.masked_fill(~legal[..., None], 0)
        wait = options.new_zeros(batch, 1, options.size(2))
        wait[:, :, 0] = 1
        options = torch.cat([wait, options], 1)
        legal = torch.cat([legal.new_ones(batch, 1), legal], 1)

        encoded = self.option(options).tanh()
        z = torch.cat(
            [
                self.own(own).tanh(),
                masked_mean(self.peer(peers).tanh(), peer_mask),
                peer_mask.sum(1, keepdim=True) / max(1, self.schema.max_peers),
                masked_mean(encoded, legal),
                legal.sum(1, keepdim=True) / self.schema.max_options,
            ],
            1,
        )
        h = self.recurrent(z, hidden, dt)
        logits = self.readout(h, encoded, legal)
        return logits.masked_fill(~legal, torch.finfo(logits.dtype).min), h

    def readout(self, h, encoded, legal):
        """Compare candidates after the single temporal update."""
        if self.relative_rank:
            encoded = relative_ranks(encoded, legal, self.schema.max_options)
        pair = torch.cat([h[:, None, :].expand(-1, encoded.size(1), -1), encoded], 2)
        # Only h persists. Each round reads the same clock update and the
        # previous round's legal candidates, including the wait action.
        anchor = self.score(pair)
        latent = anchor.tanh()
        for _ in range(self.refinement_steps):
            pooled = masked_mean(latent, legal)[:, None, :].expand_as(latent)
            latent = (anchor + self.refine(torch.cat([latent, pooled], 2))).tanh()
        return self.out(latent).squeeze(-1)

    def sequence(self, own, peers, peer_mask, options, legal, hidden, dt, active):
        """Inactive timesteps leave memory untouched and emit zero logits."""
        if dt.shape != (*own.shape[:2], 1) or active.shape != own.shape[:2]:
            raise ValueError("Expected dt [B,T,1] and active [B,T]")
        if active.dtype != torch.bool or not own.size(1):
            raise ValueError("Expected a boolean activity mask and a nonempty sequence")
        outputs = []
        for t in range(own.size(1)):
            use = active[:, t, None]
            score, next_hidden = self(
                own[:, t].masked_fill(~use, 0),
                peers[:, t],
                peer_mask[:, t] & use,
                options[:, t],
                legal[:, t] & use,
                hidden,
                dt[:, t].masked_fill(~use, 1),
            )
            hidden = torch.where(use, next_hidden, hidden)
            outputs.append(score.masked_fill(~use, 0))
        return torch.stack(outputs, 1), hidden

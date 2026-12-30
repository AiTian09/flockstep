"""Batched FP32 reference for the C17 actor."""

from copy import deepcopy

import torch
from torch import Tensor, nn

from .schema import Schema


def task_policies(template, count: int) -> nn.ModuleList:
    """Make same-schema policies sharing every layer except option and out."""
    if type(template) is not Policy or type(count) is not int or count < 1:
        raise ValueError("Expected a reference policy and positive task count")
    first = deepcopy(template)
    models = nn.ModuleList([first])
    shared = {id(m): m for name, m in first.named_children() if name not in ("option", "out")}
    for _ in range(1, count):
        models.append(deepcopy(first, shared.copy()))
    return models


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

    def __init__(
        self,
        schema: Schema,
        *,
        refinement_steps: int = 0,
        relative_rank: bool = False,
        rank_value: bool = False,
    ):
        super().__init__()
        if type(refinement_steps) is not int or not 0 <= refinement_steps <= 4:
            raise ValueError("Expected an integer refinement depth from 0 to 4")
        if type(relative_rank) is not bool or type(rank_value) is not bool:
            raise ValueError("Ranking flags must be booleans")
        if relative_rank + rank_value + bool(refinement_steps) > 1:
            raise ValueError("Choose one readout")
        self.schema = schema
        self.refinement_steps = refinement_steps
        self.relative_rank = relative_rank
        self.rank_value = rank_value
        own, peer, option = schema.dimensions
        self.own = nn.Linear(own, 32)
        self.peer = nn.Linear(peer, 16)
        self.option = nn.Linear(option, 32)
        self._build_cell()
        self.score = nn.Linear(128 + 32, 32)
        self.out = nn.Linear(32, 1)
        if refinement_steps:
            self.refine = nn.Linear(64, 32)
        if rank_value:
            self.value_hidden = nn.Linear(160, 4)
            self.value_out = nn.Linear(4, 1)
            # Give the 32 rank channels more initial influence alongside 128 state channels.
            with torch.no_grad():
                self.score.weight[:, self.hidden_size :].mul_(3)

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
        logits = logits.masked_fill(~legal, torch.finfo(logits.dtype).min)
        if self.rank_value and not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite rank or wait score")
        return logits, h

    def readout(self, h, encoded, legal):
        """Compare candidates after the single temporal update."""
        if self.rank_value:
            ranks = relative_ranks(encoded, legal, self.schema.max_options)
            return self.rank_and_wait(h, ranks, encoded, legal)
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

    def rank_and_wait(self, h, ranks, encoded, legal):
        """Order real options, then score waiting using their absolute features."""
        if encoded.size(1) == 1:
            return h[:, :1] * 0
        context = h[:, None, :].expand(-1, encoded.size(1), -1)
        order = self.out(self.score(torch.cat([context, ranks], 2)).tanh()).squeeze(-1)
        values = self.value_out(self.value_hidden(torch.cat([context, encoded], 2)).tanh())
        valid = legal[:, 1:]
        scores = order[:, 1:].masked_fill(~valid, torch.finfo(order.dtype).min)
        scores = scores - scores.max(1, keepdim=True).values
        probability = scores.softmax(1).masked_fill(~valid, 0)
        value = (probability * values[:, 1:, 0]).sum(1, keepdim=True)
        # Give the four-unit value branch enough range under cross-entropy.
        return torch.cat([-4 * value, scores], dim=1)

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

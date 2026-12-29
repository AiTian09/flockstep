"""Small deterministic, vectorized worlds. One simulation tick is 25 ms."""

from dataclasses import dataclass

import numpy as np

from .contracts import PATROL, WAREHOUSE


def features(*columns):
    return np.stack(np.broadcast_arrays(*columns), axis=-1).astype(np.float32)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def pick(scores, valid):
    # Zero denotes wait. Ties between legal options use the lowest ID.
    return np.where(valid.any(-1), np.where(valid, scores, -np.inf).argmax(-1) + 1, 0)


@dataclass
class Frame:
    own: np.ndarray
    peers: np.ndarray
    visible: np.ndarray
    options: np.ndarray
    legal: np.ndarray
    expert: np.ndarray
    greedy: np.ndarray

    def inputs(self):
        return self.own, self.peers, self.visible, self.options, self.legal


class World:
    def __init__(self, worlds, agents, seed, horizon):
        if not 1 <= agents <= 4 or min(worlds, horizon) < 1:
            raise ValueError("Expected 1-4 agents and positive world count and horizon")
        self.worlds, self.agents, self.horizon = worlds, agents, horizon
        self.rng = np.random.default_rng(seed)
        self.shape = worlds, agents
        self.period = np.array([1, 2, 4, 2])[:agents]
        self.t = 0
        self.set_schedule(np.arange(horizon)[:, None] % self.period == 0)
        self.other = np.where(~np.eye(agents, dtype=bool))[1].reshape(agents, agents - 1)
        self.velocity = np.zeros((*self.shape, 2), dtype=np.float32)
        self.world_idx = np.arange(worlds)[:, None]

    def set_schedule(self, active):
        """Use -1 for absent rows, 0 for first observations, then actual microseconds."""
        if self.t or active.shape != (self.horizon, self.agents) or active.dtype != np.bool_:
            raise ValueError("Set a boolean [ticks, agents] schedule before the first tick")
        self.elapsed = np.full(active.shape, -1, np.int64)
        for agent in range(self.agents):
            ticks = np.flatnonzero(active[:, agent])
            if ticks.size:
                self.elapsed[ticks, agent] = np.diff(ticks, prepend=ticks[0]) * 25000

    def due(self):
        return np.flatnonzero(self.elapsed[self.t] >= 0)

    def neighbors(self, data):
        return data[:, self.other]

    def verify(self, actions, frame):
        if (
            actions.shape != self.shape
            or actions.dtype.kind not in "iu"
            or np.any(actions < 0)
            or np.any(actions > frame.legal.shape[2])
        ):
            raise ValueError("Action outside the host vocabulary")
        indices = np.maximum(actions.astype(np.int64) - 1, 0)
        available = np.take_along_axis(frame.legal, indices[..., None], 2)
        if np.any((actions != 0) & (~available[..., 0] | (self.elapsed[self.t] < 0))):
            raise ValueError("Illegal action or wrong clock")


class Warehouse(World):
    """An order is claimable for 24 ticks. A trip finishes on arrival."""

    schema = WAREHOUSE
    slots = 8

    def __init__(self, worlds, agents, seed, horizon=80):
        super().__init__(worlds, agents, seed, horizon)
        self.xy = self.rng.random((*self.shape, 2))
        self.goal = self.xy.copy()
        self.remaining = np.zeros(self.shape, int)
        self.lost = np.zeros(self.shape, bool)
        self.arrived = np.zeros(self.shape, bool)
        jobs = (worlds, self.slots)
        self.jobs = self.rng.random((*jobs, 2))
        self.priority = self.rng.random(jobs)
        self.birth = -self.rng.integers(0, 24, jobs)
        self.open = np.ones(jobs, bool)
        self.complete = np.zeros(worlds, int)
        self.expired = np.zeros(worlds, int)
        self.bids = np.zeros(worlds, int)
        self.conflicts = np.zeros(worlds, int)
        self.refresh_visibility()

    def refresh_visibility(self):
        self.visible = self.rng.random((*self.shape, self.agents - 1)) >= 0.12

    def observe(self):
        pos = self.xy
        idle = self.remaining == 0
        diff = self.jobs[:, None] - pos[:, :, None]
        distance = norm(diff) / np.sqrt(2)
        travel = np.maximum(1, np.ceil(distance * 14))
        age = (self.t - self.birth)[:, None] / 24
        priority = self.priority[:, None]
        seen_idle = self.visible & self.neighbors(idle)
        competitors = np.where(seen_idle[..., None], self.neighbors(distance), 1.0)
        nearest = competitors.min(axis=2, initial=1.0)
        nearby = (competitors < 0.25).sum(axis=2) / max(1, self.agents - 1)
        legal = self.open[:, None] & idle[..., None]
        open_count = np.maximum(self.open.sum(axis=1, keepdims=True), 1)
        density = norm(self.jobs[:, :, None] - self.jobs[:, None, :]) < 0.35
        density = (density & self.open[:, None]).sum(2)[:, None] / self.slots
        options = features(
            0,
            diff[..., 0],
            diff[..., 1],
            distance,
            priority,
            age,
            1 - age,
            nearest,
            nearest - distance,
            nearby,
            travel / 16,
            1 - age - travel / 24,
            abs(diff[..., 0]),
            abs(diff[..., 1]),
            norm(self.jobs - 0.5)[:, None],
            density,
        )
        delta = self.neighbors(pos) - pos[:, :, None]
        goal_delta = self.neighbors(self.goal) - pos[:, :, None]
        vel = self.neighbors(self.velocity)
        peers = features(
            delta[..., 0],
            delta[..., 1],
            norm(delta),
            self.neighbors(idle),
            self.neighbors(self.remaining) / 16,
            goal_delta[..., 0],
            goal_delta[..., 1],
            vel[..., 0],
            vel[..., 1],
            norm(delta) < 0.3,
            self.neighbors(self.lost),
            self.neighbors(self.arrived),
        )
        goal = self.goal - pos
        own = features(
            pos[..., 0],
            pos[..., 1],
            goal[..., 0],
            goal[..., 1],
            ~idle,
            self.remaining / 16,
            self.lost,
            self.arrived,
            self.velocity[..., 0],
            self.velocity[..., 1],
            1 - self.t / self.horizon,
            self.open.mean(1)[:, None],
            (self.priority * self.open).sum(1)[:, None] / open_count,
            (distance * self.open[:, None]).sum(2) / open_count,
            np.where(self.open[:, None], distance, 1.0).min(2),
            (age * self.open[:, None]).max(2),
            (priority * self.open[:, None]).max(2),
            seen_idle.sum(2) / np.maximum(1, self.visible.sum(2)),
            self.visible.sum(2) / max(1, self.agents - 1),
            self.agents / 4,
            pos[..., 0],
            pos[..., 1],
            0.5 - pos[..., 0],
            0.5 - pos[..., 1],
        )
        # Let a closer, visibly idle peer bid first. Waiting is a learned choice,
        # not a constraint imposed on the policy or the simple greedy baseline.
        utility = -distance + 0.10 * priority + 0.08 * age
        return Frame(
            own,
            peers,
            self.visible,
            options,
            legal,
            pick(utility, legal & (nearest >= distance)),
            pick(-distance, legal),
        )

    def advance(self, actions, frame):
        self.verify(actions, frame)
        claims = actions[..., None] == np.arange(1, self.slots + 1)
        costs = np.where(claims, frame.options[..., 3], np.inf)
        owners = costs.argmin(1)
        won = claims & (owners[:, None] == np.arange(self.agents)[None, :, None])
        accepted = won.any(2)
        self.lost = (actions > 0) & ~accepted
        self.conflicts += self.lost.sum(1)
        self.bids += (actions > 0).sum(1)
        self.open &= ~won.any(1)
        wi, ai, ji = np.where(won)
        self.goal[wi, ai] = self.jobs[wi, ji]
        self.remaining[wi, ai] = np.rint(frame.options[wi, ai, ji, 10] * 16).astype(int)
        self.velocity = (self.goal - self.xy) / np.maximum(self.remaining, 1)[..., None]
        self.xy += self.velocity
        self.arrived = self.remaining == 1
        self.complete += self.arrived.sum(1)
        self.remaining = np.maximum(self.remaining - 1, 0)
        self.t += 1
        # Renewal times depend only on the seed, never on policy actions.
        renew = self.t - self.birth >= 24
        self.expired += (renew & self.open).sum(1)
        self.jobs[renew] = self.rng.random((renew.sum(), 2))
        self.priority[renew] = self.rng.random(renew.sum())
        self.birth[renew] = self.t
        self.open[renew] = True
        self.refresh_visibility()

    def metrics(self):
        return {
            "deliveries": float(self.complete.mean()),
            "expired": float(self.expired.mean()),
            "conflict_rate": float(self.conflicts.sum() / max(1, self.bids.sum())),
        }


class Patrol(World):
    """Explore a grid using one-step moves, local history and visible peers."""

    schema = PATROL
    side = 13
    moves = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])

    def __init__(self, worlds, agents, seed, horizon=80):
        super().__init__(worlds, agents, seed, horizon)
        self.xy = self.rng.integers(0, self.side, (*self.shape, 2))
        self.visited = np.zeros((worlds, self.side, self.side), bool)
        self.interest = self.rng.random(self.visited.shape)
        self.fresh = np.ones(self.shape, bool)
        self.reverse = np.zeros(self.shape, bool)
        self.steps = np.zeros(worlds, int)
        self.repeats = np.zeros(worlds, int)
        self.mark()

    def mark(self):
        self.visited[self.world_idx, self.xy[..., 0], self.xy[..., 1]] = True

    def observe(self):
        edge = self.side - 1
        target = self.xy[:, :, None] + self.moves
        legal = ((target >= 0) & (target <= edge)).all(-1)
        target = np.clip(target, 0, edge)
        wi = self.world_idx[..., None]
        indices = wi, target[..., 0], target[..., 1]
        new = ~self.visited[indices]
        interest = self.interest[indices]
        # Each candidate can see its immediate 3x3 neighborhood.
        free = np.pad(~self.visited, ((0, 0), (1, 1), (1, 1)))
        area = (
            sum(
                free[:, i : i + self.side, j : j + self.side].astype(int)
                for i in range(3)
                for j in range(3)
            )
            / 9
        )
        local = area[indices]
        others = self.neighbors(self.xy)
        delta = others - self.xy[:, :, None]
        visible = norm(delta) <= 4
        peer_velocity = self.neighbors(self.velocity)
        peers = features(
            delta[..., 0] / 4,
            delta[..., 1] / 4,
            norm(delta) / 4,
            peer_velocity[..., 0],
            peer_velocity[..., 1],
            (peer_velocity * delta).sum(-1) < 0,
            self.neighbors(self.fresh),
            self.neighbors(self.reverse),
        )
        distances = norm(target[:, :, :, None] - others[:, :, None, :, :])
        spacing = np.where(visible[:, :, None], distances, 4.0).min(-1, initial=4.0) / 4
        continuity = (self.moves * self.velocity[:, :, None]).sum(-1) / 2
        border = ((target == 0) | (target == edge)).any(-1)
        diagonal = (self.moves != 0).all(-1)
        options = features(
            0,
            self.moves[:, 0],
            self.moves[:, 1],
            new,
            local,
            interest,
            spacing,
            continuity,
            border,
            diagonal,
        )
        x, y = self.xy[..., 0] / edge, self.xy[..., 1] / edge
        own = features(
            x,
            y,
            self.velocity[..., 0],
            self.velocity[..., 1],
            1 - self.t / self.horizon,
            (new & legal).mean(-1),
            self.fresh,
            self.agents / 4,
            x,
            1 - x,
            y,
            1 - y,
            1 - legal.mean(-1),
            visible.sum(-1) / max(1, self.agents - 1),
            (interest * legal).mean(-1),
            0.5 - x,
            0.5 - y,
            self.reverse,
        )
        utility = (
            new + 0.65 * local + 0.18 * interest + 0.3 * spacing + 0.17 * continuity - 0.1 * border
        )
        greedy = new.astype(float) - 0.15 * diagonal
        return Frame(own, peers, visible, options, legal, pick(utility, legal), pick(greedy, legal))

    def advance(self, actions, frame):
        self.verify(actions, frame)
        move = actions > 0
        v = self.moves[actions.astype(int) - 1] * move[..., None]
        self.reverse = np.where(move, (v * self.velocity).sum(-1) < 0, self.reverse)
        self.velocity = np.where(move[..., None], v, self.velocity)
        self.xy += v
        self.fresh = np.where(
            move, ~self.visited[self.world_idx, self.xy[..., 0], self.xy[..., 1]], self.fresh
        )
        covered = self.visited.sum((1, 2))
        self.mark()
        self.steps += move.sum(1)
        self.repeats += move.sum(1) - (self.visited.sum((1, 2)) - covered)
        self.t += 1
        if self.t % 8 == 0:
            self.interest = np.roll(self.interest, 1, axis=1)

    def metrics(self):
        return {
            "coverage": float(self.visited.mean()),
            "revisit_rate": float(self.repeats.sum() / max(1, self.steps.sum())),
        }


WORLDS = {"warehouse": Warehouse, "patrol": Patrol}

"""
Hand-written reference policies. These are calibration points for the task, never
experimental arms:

- `RandomWalk`: uniform random moves, no memory (floor).
- `FrontierExplorer`: perfect memory of every cell it has seen plus the true wall map;
  walks to the nearest remembered item, otherwise to the nearest never-seen cell
  (ceiling for what memory can buy).
"""

import torch

from .env import ForagingWorld

INF = 10**6


class RandomWalk:
    def __init__(self, env: ForagingWorld):
        self.env = env

    def reset(self):
        pass

    def act(self, obs: torch.Tensor):
        E = self.env.E
        move = torch.randint(0, 4, (E,), device=self.env.device)
        return move, torch.zeros_like(move)


class FrontierExplorer:
    def __init__(self, env: ForagingWorld):
        self.env = env
        self.reset()

    def reset(self):
        self.seen = torch.zeros_like(self.env.walls)
        self._mark_seen()

    def _mark_seen(self):
        env = self.env
        ys = env.pos[:, 0].view(-1, 1, 1) + env.win_dy
        xs = env.pos[:, 1].view(-1, 1, 1) + env.win_dx
        self.seen[env.e_idx.view(-1, 1, 1), ys, xs] = True

    def _distance_to(self, targets: torch.Tensor) -> torch.Tensor:
        walls = self.env.walls
        dist = torch.full(targets.shape, INF, dtype=torch.long, device=targets.device)
        dist[targets] = 0
        while True:
            prev = dist
            for _ in range(8):
                nb = torch.full_like(dist, INF)
                nb[:, 1:, :] = torch.minimum(nb[:, 1:, :], dist[:, :-1, :])
                nb[:, :-1, :] = torch.minimum(nb[:, :-1, :], dist[:, 1:, :])
                nb[:, :, 1:] = torch.minimum(nb[:, :, 1:], dist[:, :, :-1])
                nb[:, :, :-1] = torch.minimum(nb[:, :, :-1], dist[:, :, 1:])
                dist = torch.where(walls, INF, torch.minimum(dist, nb + 1))
            if torch.equal(dist, prev):
                return dist

    def act(self, obs: torch.Tensor):
        env = self.env
        if env.t == 0:
            self.reset()
        self._mark_seen()
        known_items = env.items & self.seen
        unseen = ~self.seen & ~env.walls
        has_item = known_items.view(env.E, -1).any(1).view(-1, 1, 1)
        dist = self._distance_to(torch.where(has_item, known_items, unseen))

        y, x = env.pos[:, 0], env.pos[:, 1]
        cand = torch.stack(
            [dist[env.e_idx, y + dy, x + dx] for dy, dx in env.moves.tolist()], dim=1
        )
        move = cand.argmin(dim=1)
        return move, torch.zeros_like(move)


class TeamFrontierExplorer(FrontierExplorer):
    """
    FrontierExplorer for every agent of a team (env.num_agents = K). Each agent remembers
    the cells it has seen and the items it last saw there. With `shared=True` the team
    pools this memory every step (perfect, free communication); with `shared=False` each
    agent knows only what it has seen itself, so it may walk to items a teammate already
    took. Agents choose greedily and independently (ties broken at random). Greedy agents
    with one shared map chase the same targets, so `split=True` (shared only) also divides
    the work: each agent only targets cells at least as close to it as to any teammate.
    None of these is an optimal team plan; they calibrate what information is worth.
    """

    def __init__(self, env: ForagingWorld, shared: bool, split: bool = False):
        assert shared or not split, "splitting needs the teammates' positions"
        self.shared, self.split = shared, split
        self.a_mem = env.a_env if shared else torch.arange(env.N, device=env.device)
        super().__init__(env)

    def reset(self):
        layers = self.env.E if self.shared else self.env.N
        P = self.env.walls.shape[-1]
        self.seen = torch.zeros(layers, P, P, dtype=torch.bool, device=self.env.device)
        self.mem_items = torch.zeros_like(self.seen)
        self._mark_seen()

    def _mark_seen(self):
        env = self.env
        ys = env.pos[:, 0].view(-1, 1, 1) + env.win_dy
        xs = env.pos[:, 1].view(-1, 1, 1) + env.win_dx
        m, e = self.a_mem.view(-1, 1, 1), env.a_env.view(-1, 1, 1)
        self.seen[m, ys, xs] = True
        self.mem_items[m, ys, xs] = env.items[e, ys, xs]

    def _distance_to(self, targets: torch.Tensor) -> torch.Tensor:
        walls = self.env.walls[self.env.a_env]
        dist = torch.full(targets.shape, INF, dtype=torch.long, device=targets.device)
        dist[targets] = 0
        while True:
            prev = dist
            for _ in range(8):
                nb = torch.full_like(dist, INF)
                nb[:, 1:, :] = torch.minimum(nb[:, 1:, :], dist[:, :-1, :])
                nb[:, :-1, :] = torch.minimum(nb[:, :-1, :], dist[:, 1:, :])
                nb[:, :, 1:] = torch.minimum(nb[:, :, 1:], dist[:, :, :-1])
                nb[:, :, :-1] = torch.minimum(nb[:, :, :-1], dist[:, :, 1:])
                dist = torch.where(walls, INF, torch.minimum(dist, nb + 1))
            if torch.equal(dist, prev):
                return dist

    def act(self, obs: torch.Tensor):
        env = self.env
        if env.t == 0:
            self.reset()
        self._mark_seen()
        seen, items = self.seen[self.a_mem], self.mem_items[self.a_mem]  # (N, P, P) per agent
        unseen = ~seen & ~env.walls[env.a_env]
        a = torch.arange(env.N, device=env.device)
        if self.split:
            here = torch.zeros_like(unseen)
            here[a, env.pos[:, 0], env.pos[:, 1]] = True
            d = self._distance_to(here).view(env.E, env.K, *here.shape[1:])
            others = torch.stack([torch.cat([d[:, :k], d[:, k + 1:]], 1).min(1).values
                                  for k in range(env.K)], 1)
            mine = (d <= others).view_as(unseen)
            # items: only those in the agent's own region; unexplored cells: its own region
            # while any are left there, otherwise anywhere
            items = items & mine
            kept = unseen & mine
            unseen = torch.where(kept.view(env.N, -1).any(1).view(-1, 1, 1), kept, unseen)
        has_item = items.view(env.N, -1).any(1).view(-1, 1, 1)
        dist = self._distance_to(torch.where(has_item, items, unseen))

        y, x = env.pos[:, 0], env.pos[:, 1]
        cand = torch.stack([dist[a, y + dy, x + dx] for dy, dx in env.moves.tolist()], dim=1)
        move = (cand.float() + 0.5 * torch.rand(cand.shape, device=env.device)).argmin(dim=1)
        return move, torch.zeros_like(move)


class GreedyOmniscient(FrontierExplorer):
    """Sees the whole map and always walks to the nearest item. A strong reference, not the optimum."""

    def act(self, obs: torch.Tensor):
        env = self.env
        dist = self._distance_to(env.items)
        y, x = env.pos[:, 0], env.pos[:, 1]
        cand = torch.stack([dist[env.e_idx, y + dy, x + dx] for dy, dx in env.moves.tolist()], dim=1)
        move = (cand.float() + 0.5 * torch.rand(cand.shape, device=env.device)).argmin(dim=1)
        return move, torch.zeros_like(move)

"""
Batched partially-observable foraging gridworld, fully resident on the GPU.

Each of `num_envs` worlds is an L x L grid with border walls and random interior
walls. Items sit on a fraction of the reachable cells. The agent sees only a
(2r+1) x (2r+1) window centred on itself, with channels [wall, item, mark], and gets
no position, compass-free map or clock. Picking up an item gives +1 reward.

Every step the agent chooses a move (N, S, W, E) and a write bit. When the write bit
is 1 the cell it is standing on is marked before it moves. Marks persist for the
episode and are visible in the observation window, so they are the agent's only
external memory. With `marks_enabled=False` writes are ignored and the mark channel
stays zero.

Episodes have a fixed horizon T and all worlds reset together, which keeps rollout
boundaries aligned with episode boundaries.

With `num_agents=K > 1` every world holds K agents that share the walls and items but
cannot see each other. Agents are numbered world-major (agent i lives in world i // K),
and observations, actions and rewards are per agent. Each agent picks up the items it
steps on. With `shared_marks=True` all agents of a world write to and read one mark
layer, so marks are the only channel between them; with `shared_marks=False` each agent
has its own private layer. Agents move one after another within a step (agent 0 first).
Agents start on independent random reachable cells, or all on one cell with
`same_start=True`.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])  # N, S, W, E
NUM_MOVES = 4
NUM_CHANNELS = 3  # wall, item, mark


class ForagingWorld:
    def __init__(
        self,
        num_envs: int,
        size: int,
        horizon: int,
        view_radius: int = 2,
        wall_density: float = 0.2,
        item_density: float = 0.15,
        marks_enabled: bool = True,
        num_agents: int = 1,
        shared_marks: bool = True,
        same_start: bool = False,
        auto_marks: bool = False,
        device: torch.device = torch.device("cpu"),
        seed: Optional[int] = None,
    ):
        self.E = num_envs
        self.K = num_agents
        self.N = num_envs * num_agents  # total agents
        self.L = size
        self.T = horizon
        self.r = view_radius
        self.k = 2 * view_radius + 1
        self.wall_density = wall_density
        self.item_density = item_density
        self.marks_enabled = marks_enabled
        self.same_start = same_start
        self.auto_marks = auto_marks  # every cell an agent leaves gets marked, whatever it chose
        self.device = device
        self.gen = torch.Generator(device=device)
        if seed is not None:
            self.gen.manual_seed(seed)

        P = self.L + 2 * self.r  # grids are stored padded so windows never go out of bounds
        self.walls = torch.ones(self.E, P, P, dtype=torch.bool, device=device)
        self.items = torch.zeros_like(self.walls)
        self.visited = torch.zeros_like(self.walls)
        layers = self.E if shared_marks else self.N
        self.marks = torch.zeros(layers, P, P, dtype=torch.bool, device=device)
        self.pos = torch.zeros(self.N, 2, dtype=torch.long, device=device)  # padded coordinates
        self.moves = MOVES.to(device)
        self.e_idx = torch.arange(self.E, device=device)
        self.a_env = self.e_idx.repeat_interleave(self.K)  # world of each agent
        self.a_mark = self.a_env if shared_marks else torch.arange(self.N, device=device)
        self.agents_k = [self.e_idx * self.K + k for k in range(self.K)]  # agent k of every world
        offs = torch.arange(-self.r, self.r + 1, device=device)
        self.win_dy = offs.view(1, self.k, 1)
        self.win_dx = offs.view(1, 1, self.k)
        self.t = 0
        self.reset()

    # ------------------------------------------------------------------ reset
    def _flood_fill(self, free: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """Cells 4-connected to `start` through `free` cells. free: (E, L, L) bool."""
        reach = torch.zeros_like(free)
        reach[self.e_idx, start[:, 0], start[:, 1]] = True
        kernel = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32, device=self.device)
        kernel = kernel.view(1, 1, 3, 3)
        while True:
            prev = reach
            for _ in range(8):
                reach = (F.conv2d(reach.float().unsqueeze(1), kernel, padding=1).squeeze(1) > 0) & free
            if torch.equal(reach, prev):
                return reach

    def reset(self) -> torch.Tensor:
        E, L, r = self.E, self.L, self.r
        rand = torch.rand(E, L, L, generator=self.gen, device=self.device)
        free = rand >= self.wall_density
        free[:, 0, :] = free[:, -1, :] = free[:, :, 0] = free[:, :, -1] = False

        flat = torch.multinomial(free.view(E, -1).float(), 1, generator=self.gen).squeeze(1)
        start = torch.stack([flat // L, flat % L], dim=1)
        reach = self._flood_fill(free, start)

        items = torch.rand(E, L, L, generator=self.gen, device=self.device) < self.item_density
        items &= reach
        if self.K > 1 and self.same_start:
            start = start.repeat_interleave(self.K, dim=0)
        elif self.K > 1:  # agents 1..K-1 start on independent random reachable cells
            more = torch.multinomial(reach.view(E, -1).float(), self.K - 1, replacement=True,
                                     generator=self.gen)
            more = torch.stack([more // L, more % L], dim=2)
            start = torch.cat([start.unsqueeze(1), more], dim=1).view(-1, 2)
        items[self.a_env, start[:, 0], start[:, 1]] = False

        inner = slice(r, r + L)
        self.walls.fill_(True)
        self.walls[:, inner, inner] = ~reach  # unreachable pockets become walls
        self.items.zero_()
        self.items[:, inner, inner] = items
        self.marks.zero_()
        self.visited.zero_()
        self.pos = start + r
        self.visited[self.a_env, self.pos[:, 0], self.pos[:, 1]] = True

        self.items_at_start = items.view(E, -1).sum(1).float()
        self.reachable_cells = reach.view(E, -1).sum(1).float()
        self.collected = torch.zeros(E, device=self.device)
        self.t = 0
        return self.observe()

    # ------------------------------------------------------------ observation
    def observe(self) -> torch.Tensor:
        """(N, 3, k, k) float window centred on each agent."""
        ys = self.pos[:, 0].view(-1, 1, 1) + self.win_dy
        xs = self.pos[:, 1].view(-1, 1, 1) + self.win_dx
        e = self.a_env.view(-1, 1, 1)
        m = self.a_mark.view(-1, 1, 1)
        return torch.stack(
            [self.walls[e, ys, xs], self.items[e, ys, xs], self.marks[m, ys, xs]], dim=1
        ).float()

    # ------------------------------------------------------------------- step
    def step(
        self, move: torch.Tensor, write: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, Dict[str, torch.Tensor]]:
        """
        move: (N,) long in [0, 4); write: (N,) long/bool in {0, 1}.
        Returns obs, reward (N,), done (episode over for every env), info.
        When done, `obs` is already the first observation of the next episode and
        `info` holds per-world statistics of the finished episode.
        """
        reward = torch.zeros(self.N, device=self.device)
        for a in self.agents_k:
            y, x = self.pos[a, 0], self.pos[a, 1]
            if self.marks_enabled:
                self.marks[self.a_mark[a], y, x] |= write[a].bool() | self.auto_marks

            delta = self.moves[move[a]]
            ny, nx = y + delta[:, 0], x + delta[:, 1]
            blocked = self.walls[self.e_idx, ny, nx]
            y = torch.where(blocked, y, ny)
            x = torch.where(blocked, x, nx)
            self.pos[a] = torch.stack([y, x], dim=1)

            got = self.items[self.e_idx, y, x].float()
            self.items[self.e_idx, y, x] = False
            self.visited[self.e_idx, y, x] = True
            self.collected += got
            reward[a] = got
        self.t += 1

        info: Dict[str, torch.Tensor] = {}
        done = self.t >= self.T
        if done:
            info = {
                "items_frac": self.collected / self.items_at_start.clamp(min=1),
                "coverage": self.visited.view(self.E, -1).sum(1).float() / self.reachable_cells,
                # summed over the K private layers when marks are not shared
                "mark_frac": self.marks.view(self.E, -1).sum(1).float() / self.reachable_cells,
            }
            obs = self.reset()
        else:
            obs = self.observe()
        return obs, reward, done, info


class CueMaze(ForagingWorld):
    """
    T-maze with a remembered cue: a different memory demand from foraging, which asks where
    the agent has been. The agent starts at the left end of a corridor of length `size`.
    An item-coloured cue sits above or below the start, visible only within the view radius.
    Breadcrumbs along the corridor pay `crumb` so that the end is found at all. At the right
    end the corridor meets an arm going up and an arm going down, each ending in an item that
    looks the same. Entering the end cell of the arm on the cue's side pays 1, the other pays
    0, and either one ends the agent's episode (it stands still until the horizon).

    Marks stay where they were written, so a memoryless agent can only carry the cue to the
    junction by turning it into a trail, for instance by marking the corridor for one cue
    and not the other. `items_frac` is the fraction of episodes won.
    """

    ARM = 3

    def __init__(self, num_envs, size, horizon=0, view_radius=2, marks_enabled=True, crumb=0.02,
                 auto_marks=False, device=torch.device("cpu"), seed=None):
        self.crumb = crumb
        self.size = size
        height = 2 * self.ARM + 3
        super().__init__(num_envs, max(size + 2, height), horizon or 2 * size + 8, view_radius,
                         marks_enabled=marks_enabled, auto_marks=auto_marks, device=device, seed=seed)

    def reset(self):
        E, r, C = self.E, self.r, self.size
        y0 = r + self.L // 2
        x0 = r + 1
        self.walls.fill_(True)
        self.items.zero_()
        self.marks.zero_()
        self.visited.zero_()
        self.walls[:, y0, x0:x0 + C] = False
        jx = x0 + C - 1
        self.walls[:, y0 - self.ARM:y0 + self.ARM + 1, jx] = False
        self.items[:, y0, x0 + 1:x0 + C] = True  # breadcrumbs
        self.goal_up = (y0 - self.ARM, jx)
        self.goal_down = (y0 + self.ARM, jx)
        self.items[:, y0 - self.ARM, jx] = self.items[:, y0 + self.ARM, jx] = True
        self.cue_up = torch.rand(E, generator=self.gen, device=self.device) < 0.5
        self.items[self.e_idx, torch.where(self.cue_up, y0 - 1, y0 + 1), x0] = True
        self.pos = torch.tensor([y0, x0], device=self.device).repeat(E, 1)
        self.finished = torch.zeros(E, dtype=torch.bool, device=self.device)
        self.won = torch.zeros(E, device=self.device)
        self.items_at_start = torch.ones(E, device=self.device)
        self.reachable_cells = torch.full((E,), float(C + 2 * self.ARM), device=self.device)
        self.visited[self.e_idx, y0, x0] = True
        self.t = 0
        return self.observe()

    def step(self, move, write):
        y, x = self.pos[:, 0], self.pos[:, 1]
        if self.marks_enabled:
            self.marks[self.e_idx, y, x] |= (write.bool() | self.auto_marks) & ~self.finished
        delta = self.moves[move]
        ny, nx = y + delta[:, 0], x + delta[:, 1]
        stay = self.walls[self.e_idx, ny, nx] | self.finished
        y, x = torch.where(stay, y, ny), torch.where(stay, x, nx)
        self.pos = torch.stack([y, x], dim=1)

        up = (y == self.goal_up[0]) & (x == self.goal_up[1])
        down = (y == self.goal_down[0]) & (x == self.goal_down[1])
        arrive = (up | down) & ~self.finished
        win = arrive & (up == self.cue_up)
        crumb = self.items[self.e_idx, y, x] & ~arrive & ~self.finished
        self.items[self.e_idx, y, x] = False
        self.visited[self.e_idx, y, x] = True
        self.finished |= arrive
        self.won += win.float()
        reward = win.float() + self.crumb * crumb.float()
        self.t += 1

        info = {}
        done = self.t >= self.T
        if done:
            info = {"items_frac": self.won.clone(),
                    "coverage": self.finished.float(),
                    "mark_frac": self.marks.view(self.E, -1).sum(1).float() / self.reachable_cells}
            obs = self.reset()
        else:
            obs = self.observe()
        return obs, reward, done, info


class LawfulWorld(ForagingWorld):
    """
    A foraging world whose layout follows simple laws, with a dial for how far they hold.

    Height is smooth noise. The highest cells are mountains (walls), and rivers run downhill
    from springs. Items grow near rivers. `lawfulness` sets where items are placed: 1 follows
    the rivers, 0 is uniform over the same reachable cells, and values between mix the two.
    Walls, water and item count are the same at every setting, so the dial changes only how
    predictable the items are. The agent also sees water and which cells are higher than the
    one it stands on (channels: wall, item, mark, water, higher).
    """

    SPRINGS = 6

    def __init__(self, num_envs, size, horizon, lawfulness=1.0, marks_enabled=True, device=torch.device("cpu"),
                 seed=None, view_radius=2):
        self.lawfulness = lawfulness
        super().__init__(num_envs, size, horizon, view_radius, marks_enabled=marks_enabled, device=device, seed=seed)

    def _blur(self, x, sigma):
        radius = max(1, int(3 * sigma))
        grid = torch.arange(-radius, radius + 1, device=self.device, dtype=torch.float32)
        g = torch.exp(-grid ** 2 / (2 * sigma ** 2))
        g = (g / g.sum()).view(1, 1, 1, -1)
        x = F.pad(x.unsqueeze(1), (radius, radius, 0, 0), mode="replicate")
        x = F.conv2d(x, g)
        x = F.pad(x, (0, 0, radius, radius), mode="replicate")
        return F.conv2d(x, g.transpose(2, 3)).squeeze(1)

    def _rivers(self, height, reach):
        E, L = self.E, self.L
        river = torch.zeros_like(reach)
        high = reach.float() * (height - height.view(E, -1).min(1).values.view(-1, 1, 1) + 1e-3)
        start = torch.multinomial(high.view(E, -1), self.SPRINGS, replacement=True, generator=self.gen)
        y, x = start // L, start % L
        e = self.e_idx.unsqueeze(1).expand(-1, self.SPRINGS)
        steps = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], device=self.device)
        cost = height.masked_fill(~reach, float("inf"))
        for _ in range(2 * L):
            river[e, y, x] = True
            ny = (y.unsqueeze(2) + steps[:, 0]).clamp(0, L - 1)
            nx = (x.unsqueeze(2) + steps[:, 1]).clamp(0, L - 1)
            next_cost = cost[e.unsqueeze(2), ny, nx]
            best = next_cost.argmin(2, keepdim=True)
            lower = next_cost.gather(2, best).squeeze(2) < cost[e, y, x]
            y = torch.where(lower, ny.gather(2, best).squeeze(2), y)
            x = torch.where(lower, nx.gather(2, best).squeeze(2), x)
        return river

    def reset(self) -> torch.Tensor:
        E, L, r = self.E, self.L, self.r
        height = self._blur(torch.rand(E, L, L, generator=self.gen, device=self.device), L / 8)
        cut = torch.quantile(height.view(E, -1), 1 - self.wall_density, dim=1).view(-1, 1, 1)
        free = height < cut
        free[:, 0, :] = free[:, -1, :] = free[:, :, 0] = free[:, :, -1] = False

        # the lowest free cell sits in the main valley; pockets cut off from it become walls
        low = height.masked_fill(~free, float("inf")).view(E, -1).argmin(1)
        reach = self._flood_fill(free, torch.stack([low // L, low % L], dim=1))
        flat = torch.multinomial(reach.view(E, -1).float(), 1, generator=self.gen).squeeze(1)
        start = torch.stack([flat // L, flat % L], dim=1)

        river = self._rivers(height, reach)
        land = reach & ~river  # items never sit in the water, at any setting of the dial
        moisture = self._blur(river.float(), 1.0) * land
        lawful = moisture / moisture.view(E, -1).sum(1).view(-1, 1, 1).clamp(min=1e-9)
        uniform = land.float() / land.view(E, -1).sum(1).view(-1, 1, 1).clamp(min=1)
        weight = self.lawfulness * lawful + (1 - self.lawfulness) * uniform + 1e-9 * land
        weight[self.e_idx, start[:, 0], start[:, 1]] = 0

        # weighted sampling without replacement (Gumbel top-k); never picks a zero-weight cell
        # as long as the count is below the number of cells with weight
        cells = (weight > 0).view(E, -1).sum(1)
        count = (reach.view(E, -1).sum(1).float() * self.item_density).long().clamp(min=1)
        count = torch.minimum(count, cells)
        noise = -torch.log(-torch.log(torch.rand(E, L * L, generator=self.gen, device=self.device).clamp(1e-12, 1 - 1e-7)))
        order = (weight.view(E, -1).log() + noise).argsort(1, descending=True)
        keep = torch.arange(L * L, device=self.device).unsqueeze(0) < count.unsqueeze(1)
        items = torch.zeros(E, L * L, dtype=torch.bool, device=self.device)
        items.scatter_(1, order, keep)
        items = items.view(E, L, L)

        inner = slice(r, r + L)
        self.walls.fill_(True)
        self.walls[:, inner, inner] = ~reach
        self.items.zero_()
        self.items[:, inner, inner] = items
        self.marks.zero_()
        self.visited.zero_()
        self.water = torch.zeros_like(self.walls)
        self.water[:, inner, inner] = river
        self.heights = F.pad(height, (r, r, r, r), value=2.0)
        self.pos = start + r
        self.visited[self.e_idx, self.pos[:, 0], self.pos[:, 1]] = True
        self.items_at_start = items.view(E, -1).sum(1).float().clamp(min=1)
        self.reachable_cells = reach.view(E, -1).sum(1).float()
        self.collected = torch.zeros(E, device=self.device)
        self.t = 0
        return self.observe()

    def observe(self) -> torch.Tensor:
        ys = self.pos[:, 0].view(-1, 1, 1) + self.win_dy
        xs = self.pos[:, 1].view(-1, 1, 1) + self.win_dx
        e = self.e_idx.view(-1, 1, 1)
        here = self.heights[self.e_idx, self.pos[:, 0], self.pos[:, 1]].view(-1, 1, 1)
        extra = torch.stack([self.water[e, ys, xs], self.heights[e, ys, xs] > here], dim=1).float()
        return torch.cat([super().observe(), extra], dim=1)


class SeasonWorld(LawfulWorld):
    """
    A conditional law: where food is depends on the season and the terrain together.

    Items are placed uniformly, and each belongs to one of two groups. Only the group of the
    current season can be seen and eaten; the seasons alternate every `PERIOD` steps. With
    strength 1 each item's group follows the terrain (uplands in one season, lowlands in the
    other); with strength 0 the groups are random. The same items exist at every setting. The
    season is visible as a sixth channel.
    """

    PERIOD = 24

    def __init__(self, num_envs, size, horizon, strength=1.0, marks_enabled=True, device=torch.device("cpu"),
                 seed=None, view_radius=2):
        self.strength = strength
        super().__init__(num_envs, size, horizon, 0.0, marks_enabled=marks_enabled, device=device, seed=seed,
                         view_radius=view_radius)

    def _season(self):
        return (self.t // self.PERIOD) % 2 == 1

    def reset(self) -> torch.Tensor:
        super().reset()
        land = ~self.walls
        middle = (self.heights.masked_fill(~land, float("nan"))).view(self.E, -1).nanmedian(1).values.view(-1, 1, 1)
        high = self.heights > middle
        lawful = torch.rand(self.items.shape, generator=self.gen, device=self.device) < self.strength
        coin = torch.rand(self.items.shape, generator=self.gen, device=self.device) < 0.5
        self.group = torch.where(lawful, high, coin)
        self.stock = self.items.clone()
        self.items = self.stock & (self.group == self._season())
        return self.observe()

    def observe(self) -> torch.Tensor:
        obs = super().observe()
        return torch.cat([obs, torch.full_like(obs[:, :1], float(self._season()))], dim=1)

    def step(self, move, write):
        season = self._season()
        obs, reward, done, info = super().step(move, write)
        if done:
            return obs, reward, done, info
        self.stock &= self.items | (self.group != season)  # what was eaten is gone for good
        self.items = self.stock & (self.group == self._season())
        return self.observe(), reward, done, info


class HerdWorld(LawfulWorld):
    """
    A law of motion: food moves. Every second step each animal moves one cell. With strength 1
    it keeps its heading and turns back at walls; with strength 0 it picks a random heading each
    time. Where each animal just was is visible as a sixth channel, so its heading can be read
    from one observation.
    """

    def __init__(self, num_envs, size, horizon, strength=1.0, marks_enabled=True, device=torch.device("cpu"),
                 seed=None, view_radius=2):
        self.strength = strength
        super().__init__(num_envs, size, horizon, 0.0, marks_enabled=marks_enabled, device=device, seed=seed,
                         view_radius=view_radius)

    def reset(self) -> torch.Tensor:
        self.trail = torch.zeros_like(self.walls)
        super().reset()
        world, y, x = self.items.nonzero(as_tuple=True)
        self.a_world, self.a_y, self.a_x = world, y, x
        self.a_alive = torch.ones_like(world, dtype=torch.bool)
        self.a_head = torch.randint(0, NUM_MOVES, world.shape, generator=self.gen, device=self.device)
        return self.observe()

    def observe(self) -> torch.Tensor:
        obs = super().observe()
        ys = self.pos[:, 0].view(-1, 1, 1) + self.win_dy
        xs = self.pos[:, 1].view(-1, 1, 1) + self.win_dx
        trail = self.trail[self.e_idx.view(-1, 1, 1), ys, xs].unsqueeze(1).float()
        return torch.cat([obs, trail], dim=1)

    def step(self, move, write):
        obs, reward, done, info = super().step(move, write)
        if done:
            return obs, reward, done, info
        self.a_alive &= self.items[self.a_world, self.a_y, self.a_x]
        if self.t % 2 == 0:
            keep = torch.rand(self.a_head.shape, generator=self.gen, device=self.device) < self.strength
            fresh = torch.randint(0, NUM_MOVES, self.a_head.shape, generator=self.gen, device=self.device)
            self.a_head = torch.where(keep, self.a_head, fresh)
            step = self.moves[self.a_head]
            ny, nx = self.a_y + step[:, 0], self.a_x + step[:, 1]
            blocked = self.walls[self.a_world, ny, nx]
            self.a_head = torch.where(blocked, self.a_head ^ 1, self.a_head)  # N<->S, W<->E
            self.trail.zero_()
            self.trail[self.a_world[self.a_alive], self.a_y[self.a_alive], self.a_x[self.a_alive]] = True
            self.a_y = torch.where(blocked, self.a_y, ny)
            self.a_x = torch.where(blocked, self.a_x, nx)
            self.items.zero_()
            self.items[self.a_world[self.a_alive], self.a_y[self.a_alive], self.a_x[self.a_alive]] = True
        return self.observe(), reward, done, info


def make_law_world(law, num_envs, size, horizon, strength, marks_enabled=True, device=torch.device("cpu"), seed=None,
                   view_radius=2):
    cls = {"river": LawfulWorld, "season": SeasonWorld, "herd": HerdWorld}[law]
    return cls(num_envs, size, horizon, strength, marks_enabled=marks_enabled, device=device, seed=seed,
               view_radius=view_radius)


class LifeWorld(LawfulWorld):
    """
    A richer world with a ladder of skills. One episode is one life.

    Terrain has sea, mountains and rivers. Berries grow near water and regrow except in winter.
    Trees and stones can be gathered. Wood and stone make a net; with a net an agent on the coast
    can fish. Eating a berry gives a seed; a seed planted near water ripens and can be harvested.
    Only food is rewarded, so the steps in between have to be discovered. `laws` switches the
    fishing and farming ladders on: ("fish", "farm"), one of them, or neither.

    Actions: 0-3 move, 4 gather, 5 craft, 6 plant. Channels: wall, berry, mark, sea, river, tree,
    stone, field, ripe, higher, winter, has wood, has stone, has net, has seed.
    """

    ACTIONS = 7
    BERRY, FISH, CROP = 1.0, 3.0, 5.0
    SEASON = 64
    RIPE = 40
    FISH_REST = 30
    REGROW = 0.01

    def __init__(self, num_envs, size, horizon, laws=("fish", "farm"), marks_enabled=True,
                 device=torch.device("cpu"), seed=None, view_radius=3):
        self.laws = set(laws)
        super().__init__(num_envs, size, horizon, 1.0, marks_enabled=marks_enabled, device=device, seed=seed,
                         view_radius=view_radius)

    def _pad(self, x, value=0):
        r = self.r
        return F.pad(x.float(), (r, r, r, r), value=float(value)) > 0.5 if x.dtype == torch.bool else F.pad(x, (r, r, r, r), value=value)

    def _near(self, x):
        k = torch.ones(1, 1, 3, 3, device=self.device)
        return F.conv2d(x.float().unsqueeze(1), k, padding=1).squeeze(1) > 0

    def _pick(self, weight, count):
        """Boolean grid with `count` cells per world, sampled by weight without replacement."""
        E, L = weight.shape[0], weight.shape[1]
        count = torch.minimum(count, (weight > 0).view(E, -1).sum(1))
        noise = -torch.log(-torch.log(torch.rand(E, L * L, generator=self.gen, device=self.device).clamp(1e-12, 1 - 1e-7)))
        order = (weight.view(E, -1).log() + noise).argsort(1, descending=True)
        keep = torch.arange(L * L, device=self.device).unsqueeze(0) < count.unsqueeze(1)
        out = torch.zeros(E, L * L, dtype=torch.bool, device=self.device)
        out.scatter_(1, order, keep)
        return out.view(E, L, L)

    def reset(self) -> torch.Tensor:
        E, L, r = self.E, self.L, self.r
        height = self._blur(torch.rand(E, L, L, generator=self.gen, device=self.device), L / 8)
        low = torch.quantile(height.view(E, -1), 0.25, dim=1).view(-1, 1, 1)
        high = torch.quantile(height.view(E, -1), 0.85, dim=1).view(-1, 1, 1)
        sea, mountain = height < low, height > high
        free = ~sea & ~mountain
        free[:, 0, :] = free[:, -1, :] = free[:, :, 0] = free[:, :, -1] = False

        # the largest land mass is approximated by flooding from the land cell furthest from sea and peak
        middle = (height - (low + high) / 2).abs().masked_fill(~free, float("inf"))
        seed_cell = middle.view(E, -1).argmin(1)
        reach = self._flood_fill(free, torch.stack([seed_cell // L, seed_cell % L], dim=1))
        flat = torch.multinomial(reach.view(E, -1).float(), 1, generator=self.gen).squeeze(1)
        start = torch.stack([flat // L, flat % L], dim=1)

        river = self._rivers(height, reach)
        land = reach & ~river
        moisture = self._blur(river.float(), 1.0) * land
        cells = land.view(E, -1).sum(1).float()
        wet = moisture + 1e-9 * land
        wet[self.e_idx, start[:, 0], start[:, 1]] = 0
        self.grow = self._near(river) & land  # where berries regrow and seeds can be planted
        berry = self._pick(wet, (cells * 0.08).long().clamp(min=1))
        rest = land & ~berry
        rest[self.e_idx, start[:, 0], start[:, 1]] = False
        tree = self._pick(rest.float(), (cells * 0.04).long().clamp(min=1))
        foot = self._near(mountain) & rest & ~tree
        stone = self._pick(foot.float() + 1e-9 * rest, (cells * 0.03).long().clamp(min=1))

        self.walls.fill_(True)
        self.walls[:, r:r + L, r:r + L] = ~reach
        self.items = self._pad(berry)
        self.tree, self.stone, self.sea, self.water = self._pad(tree), self._pad(stone), self._pad(sea), self._pad(river)
        self.grow = self._pad(self.grow)
        self.coast = self._pad(self._near(sea) & reach)
        self.heights = F.pad(height, (r, r, r, r), value=2.0)
        self.marks.zero_()
        self.visited.zero_()
        self.field = torch.full_like(self.heights, -1.0)
        self.fish_rest = torch.zeros_like(self.heights)
        self.pos = start + r
        self.has_wood = torch.zeros(E, dtype=torch.bool, device=self.device)
        self.has_stone, self.has_net, self.has_seed = self.has_wood.clone(), self.has_wood.clone(), self.has_wood.clone()
        self.food = torch.zeros(E, device=self.device)
        self.count = {k: torch.zeros(E, device=self.device) for k in ("berry", "net", "fish", "planted", "harvest")}
        self.reachable_cells = reach.view(E, -1).sum(1).float()
        self.items_at_start = torch.ones(E, device=self.device)
        self.collected = torch.zeros(E, device=self.device)
        self.t = 0
        return self.observe()

    def observe(self) -> torch.Tensor:
        ys = self.pos[:, 0].view(-1, 1, 1) + self.win_dy
        xs = self.pos[:, 1].view(-1, 1, 1) + self.win_dx
        e = self.e_idx.view(-1, 1, 1)
        here = self.heights[self.e_idx, self.pos[:, 0], self.pos[:, 1]].view(-1, 1, 1)
        field = self.field[e, ys, xs]
        layers = [self.walls[e, ys, xs], self.items[e, ys, xs], self.marks[e, ys, xs], self.sea[e, ys, xs],
                  self.water[e, ys, xs], self.tree[e, ys, xs], self.stone[e, ys, xs], field >= 0, field >= self.RIPE,
                  self.heights[e, ys, xs] > here]
        obs = torch.stack(layers, dim=1).float()
        winter = (self.t // self.SEASON) % 2 == 1
        flags = torch.stack([torch.full_like(self.has_wood, winter), self.has_wood, self.has_stone, self.has_net,
                             self.has_seed], dim=1).float()
        planes = flags.view(self.E, 5, 1, 1).expand(-1, -1, self.k, self.k)
        return torch.cat([obs, planes], dim=1)

    def step(self, move, write):
        e = self.e_idx
        y, x = self.pos[:, 0], self.pos[:, 1]
        if self.marks_enabled:
            self.marks[e, y, x] |= write.bool()

        walking = move < NUM_MOVES
        delta = self.moves[move.clamp(max=NUM_MOVES - 1)]
        ny, nx = y + delta[:, 0], x + delta[:, 1]
        blocked = self.walls[e, ny, nx] | ~walking
        y, x = torch.where(blocked, y, ny), torch.where(blocked, x, nx)
        self.pos = torch.stack([y, x], dim=1)
        self.visited[e, y, x] = True

        gather, craft, plant = move == 4, move == 5, move == 6
        reward = torch.zeros(self.E, device=self.device)

        berry = gather & self.items[e, y, x]
        self.items[e[berry], y[berry], x[berry]] = False
        reward += self.BERRY * berry
        self.count["berry"] += berry.float()
        self.has_seed |= berry

        wood = gather & self.tree[e, y, x]
        self.has_wood |= wood
        rock = gather & self.stone[e, y, x]
        self.has_stone |= rock

        if "fish" in self.laws:
            make = craft & self.has_wood & self.has_stone & ~self.has_net
            self.has_net |= make
            self.has_wood &= ~make
            self.has_stone &= ~make
            self.count["net"] += make.float()
            fish = gather & self.has_net & self.coast[e, y, x] & (self.fish_rest[e, y, x] <= 0)
            reward += self.FISH * fish
            self.fish_rest[e[fish], y[fish], x[fish]] = self.FISH_REST
            self.count["fish"] += fish.float()
            self.fish_rest = (self.fish_rest - 1).clamp(min=0)

        if "farm" in self.laws:
            sow = plant & self.has_seed & self.grow[e, y, x] & (self.field[e, y, x] < 0)
            self.field[e[sow], y[sow], x[sow]] = 0
            self.has_seed &= ~sow
            self.count["planted"] += sow.float()
            reap = gather & (self.field[e, y, x] >= self.RIPE)
            self.field[e[reap], y[reap], x[reap]] = -1
            reward += self.CROP * reap
            self.has_seed |= reap
            self.count["harvest"] += reap.float()
            growing = self.field >= 0
            self.field = torch.where(growing, self.field + 1, self.field)

        winter = (self.t // self.SEASON) % 2 == 1
        if not winter:
            sprout = torch.rand(self.items.shape, generator=self.gen, device=self.device) < self.REGROW
            self.items |= sprout & self.grow & ~self.walls

        self.food += reward
        self.t += 1
        info: Dict[str, torch.Tensor] = {}
        done = self.t >= self.T
        if done:
            info = {"items_frac": self.food.clone(), "coverage": self.count["fish"].clone(),
                    "mark_frac": self.count["harvest"].clone(), **{k: v.clone() for k, v in self.count.items()}}
            obs = self.reset()
        else:
            obs = self.observe()
        return obs, reward, done, info

"""
Populations of short rule lists that evolve by selection and mutation, with no gradients.

A genome ("DNA") is an ordered list of R rules. The window is turned so that a candidate
direction points up, and the first rule whose conditions all hold gives that direction a
score and a write probability. So one genome covers all four directions, and the last
rule has no conditions and always matches. A rule has up to M conditions, each testing
one of 75 window cells or one of the 4 compass directions.
"""

from dataclasses import dataclass

import torch

from .env import NUM_MOVES

TURNS = {0: 0, 1: 2, 2: 3, 3: 1}  # move index (N, S, W, E) -> quarter turns bringing it to the top
NUM_FEATURES = 79  # 75 window cells + 4 compass directions


def turned_features(obs: torch.Tensor) -> torch.Tensor:
    """obs: (B, 3, k, k). Returns (4 B, 79) bool, one block per direction."""
    B = len(obs)
    turned = []
    for d, k in TURNS.items():
        window = torch.rot90(obs, k, dims=(2, 3)).flatten(1).bool()
        compass = torch.zeros(B, NUM_MOVES, dtype=torch.bool, device=obs.device)
        compass[:, d] = True
        turned.append(torch.cat([window, compass], 1))
    return torch.cat(turned)


@dataclass
class EvolveConfig:
    population: int = 256
    rules: int = 64
    conditions: int = 3
    tournament: int = 3
    elites: int = 8
    condition_rate: float = 0.02  # per condition: replaced by a random one
    value_rate: float = 0.05  # per rule: score and write are perturbed
    value_sigma: float = 0.15


class RulePopulation:
    def __init__(self, cfg: EvolveConfig, device: torch.device, seed: int):
        self.cfg = cfg
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        P, R, M = cfg.population, cfg.rules, cfg.conditions
        self.feature = self._randint(NUM_FEATURES, (P, R, M))
        self.value = self._rand((P, R, M)) < 0.5
        self.active = self._rand((P, R, M)) < 0.5
        self.score = self._rand((P, R))
        self.write = self._rand((P, R))
        self._fix_default()

    def _rand(self, shape):
        return torch.rand(shape, generator=self.gen, device=self.device)

    def _randint(self, high, shape):
        return torch.randint(0, high, shape, generator=self.gen, device=self.device)

    def _fix_default(self):
        self.active[:, -1] = False

    def state_dict(self):
        return {k: getattr(self, k).cpu() for k in ("feature", "value", "active", "score", "write")}

    def apply(self, x: torch.Tensor, who: torch.Tensor):
        """x: (B, 79) bool, who: (B,) genome of each row. Returns score, write of the first match."""
        B = len(x)
        got = x.gather(1, self.feature[who].view(B, -1)).view(B, self.cfg.rules, self.cfg.conditions)
        hit = ((got == self.value[who]) | ~self.active[who]).all(2)
        first = hit.float().argmax(1)
        return self.score[who, first], self.write[who, first]

    def probs(self, obs: torch.Tensor, who: torch.Tensor):
        """obs: (B, 3, k, k). Returns move probabilities (B, 4) and write probability (B,)."""
        x = turned_features(obs)
        score, write = self.apply(x, who.repeat(NUM_MOVES))
        score = score.view(NUM_MOVES, -1).T + 1e-3
        return score / score.sum(1, keepdim=True), write.view(NUM_MOVES, -1).mean(0)

    def act(self, obs: torch.Tensor, who: torch.Tensor):
        move_p, write_p = self.probs(obs, who)
        move = torch.multinomial(move_p, 1)[:, 0]
        return move, (torch.rand_like(write_p) < write_p).long()

    def next_generation(self, fitness: torch.Tensor):
        """Tournament selection, uniform crossover between rules, mutation, elitism."""
        cfg = self.cfg
        P, R, M = cfg.population, cfg.rules, cfg.conditions

        def tournament():
            entrants = self._randint(P, (P, cfg.tournament))
            return entrants[torch.arange(P, device=self.device), fitness[entrants].argmax(1)]

        mum, dad = tournament(), tournament()
        take_mum = self._rand((P, R)) < 0.5
        cond = take_mum.unsqueeze(2)

        feature = torch.where(cond, self.feature[mum], self.feature[dad])
        value = torch.where(cond, self.value[mum], self.value[dad])
        active = torch.where(cond, self.active[mum], self.active[dad])
        score = torch.where(take_mum, self.score[mum], self.score[dad])
        write = torch.where(take_mum, self.write[mum], self.write[dad])

        new = self._rand((P, R, M)) < cfg.condition_rate
        feature = torch.where(new, self._randint(NUM_FEATURES, (P, R, M)), feature)
        value = torch.where(new, self._rand((P, R, M)) < 0.5, value)
        active = torch.where(new, self._rand((P, R, M)) < 0.5, active)
        for name, x in (("score", score), ("write", write)):
            hit = self._rand((P, R)) < cfg.value_rate
            noise = torch.randn((P, R), generator=self.gen, device=self.device) * cfg.value_sigma
            value_new = torch.where(hit, (x + noise).clamp(0, 1), x)
            if name == "score":
                score = value_new
            else:
                write = value_new

        best = fitness.topk(cfg.elites).indices
        for name, x in (("feature", feature), ("value", value), ("active", active),
                        ("score", score), ("write", write)):
            x[:cfg.elites] = getattr(self, name)[best]
            setattr(self, name, x)
        self._fix_default()

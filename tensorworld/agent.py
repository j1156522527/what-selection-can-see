"""
The four agent variants share one network; only two switches differ:

- `recurrent`: a GRU core (internal memory) vs. a feed-forward core of similar size.
- `writes`: whether the policy has a write head that can mark the ground (external memory).

| arm        | recurrent | writes |
| :--------- | :-------: | :----: |
| mlp        |    no     |   no   |
| gru        |    yes    |   no   |
| mlp_marks  |    no     |  yes   |
| gru_marks  |    yes    |  yes   |

`gru_big` is a capacity control: a GRU with a 512-wide hidden state and no marks.
`gru_big_marks` adds marks on top of it, to test whether marks still help once internal
capacity is large. `lstm` and `lstm_marks` are the same comparison with the other common
recurrent cell. `mlp_automark` is the scripted control: the agent has no write head and the
world marks every cell it leaves, so any gain of `mlp_marks` over it comes from learning what
to write.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

ARMS = {
    "mlp": dict(recurrent=False, writes=False),
    "gru": dict(recurrent=True, writes=False),
    "mlp_marks": dict(recurrent=False, writes=True),
    "gru_marks": dict(recurrent=True, writes=True),
    "gru_big": dict(recurrent=True, writes=False, hidden=512),
    "gru_big_marks": dict(recurrent=True, writes=True, hidden=512),
    "lstm": dict(recurrent=True, writes=False, cell="lstm"),
    "lstm_marks": dict(recurrent=True, writes=True, cell="lstm"),
    "mlp_automark": dict(recurrent=False, writes=False, auto=True),
}


class WindowEncoder(nn.Module):
    """Reads the square of cells around a person with convolutions, so that where a thing lies keeps its meaning,
    and joins it to the person's own values. `window` is (cells across, channels), and those values come first."""

    def __init__(self, obs_dim: int, window: Tuple[int, int], hidden: int):
        super().__init__()
        self.k, self.channels = window
        self.cells = self.k * self.k * self.channels
        self.see = nn.Sequential(nn.Conv2d(self.channels, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.own = nn.Sequential(nn.Linear(obs_dim - self.cells, hidden), nn.ReLU())
        self.mix = nn.Sequential(nn.Linear(32 * self.k * self.k + hidden, hidden), nn.ReLU())

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        shape = flat.shape[:-1]
        flat = flat.reshape(-1, flat.shape[-1])
        grid = flat[:, :self.cells].view(-1, self.k, self.k, self.channels).permute(0, 3, 1, 2)
        joined = torch.cat([self.see(grid).flatten(1), self.own(flat[:, self.cells:])], dim=1)
        return self.mix(joined).view(*shape, -1)


def heads_of(state) -> dict:
    """The optional heads that saved weights have, to build a Policy that loads them."""
    extra = 0
    split_cues = "split_cues_flag" in state
    distractors = int(state["distractor_cues_flag"].numel()) if "distractor_cues_flag" in state else 0
    if "direct_head.weight" in state and "encoder.see.0.weight" in state:  # how many values more than the encoder does the direct head read?
        own_in, hidden = state["encoder.own.0.weight"].shape[1], state["encoder.own.0.weight"].shape[0]
        cells = (state["encoder.mix.0.weight"].shape[1] - hidden) // 32 * state["encoder.see.0.weight"].shape[1]
        extra = state["direct_head.weight"].shape[1] - cells - own_in - (SPLIT_CUES if split_cues else 0) - distractors
    heads = {"direct": "direct_head.weight" in state, "aux": "aux_head.weight" in state,
             "cue": extra in (1, 2, 1 + PLANT_CUES, 2 + PLANT_CUES)}
    if extra in (PLANT_CUES, 1 + PLANT_CUES, 2 + PLANT_CUES):
        heads["plant"] = True
    if extra in (2, 2 + PLANT_CUES):  # starving_cue is read after child_cue (and plant_cue if present)
        heads["starving"] = True
    if "fake_cue_flag" in state:
        heads["fake_cue"] = True
    if split_cues:
        heads["split_cues"] = True
    if distractors:
        heads["distractors"] = distractors
    return heads


def load_direct_policy_state(policy: "Policy", state: dict) -> None:
    """Load saved weights into `policy`, zero-padding `direct_head` for any newly added cue inputs so behaviour starts unchanged."""
    state = dict(state.get("policy", state))
    if policy.direct_head is not None:
        target_in = policy.direct_head.weight.shape[1]
        if "direct_head.weight" in state:
            short = target_in - state["direct_head.weight"].shape[1]
            if short > 0:
                w = state["direct_head.weight"]
                state["direct_head.weight"] = torch.cat([w, w.new_zeros(w.shape[0], short)], dim=1)
        else:
            state["direct_head.weight"] = torch.zeros_like(policy.direct_head.weight)
            state["direct_head.bias"] = torch.zeros_like(policy.direct_head.bias)
    missing, unexpected = policy.load_state_dict(state, strict=False)
    allowed_missing = {"fake_cue_flag", "split_cues_flag", "distractor_cues_flag"}
    assert not unexpected and all(name.startswith("direct_head.") or name in allowed_missing for name in missing), (missing, unexpected)


SPLIT_CUES = 2  # teammate_near_cues: [hungry_teammate_near, child_teammate_near] without same-cell conjunction
DISTRACTOR_RATES = (0.05, 0.09, 0.15, 0.25)


def teammate_near_cues(seen: torch.Tensor, window: Tuple[int, int]) -> torch.Tensor:
    """Two un-conjoined cues for grown people: (1) any hungry teammate in 3x3, (2) any child teammate in 3x3."""
    from .eraworld import ADULT, LIFE_YEARS, OWN_YEARS, YEAR
    k, channels = window
    cells = k * k * channels
    grid = seen[..., :cells].unflatten(-1, (k, k, channels))
    mid = k // 2
    near = grid[..., mid - 1:mid + 2, mid - 1:mid + 2, :]
    hungry_near = (near[..., channels - 2] > 0).flatten(-2).amax(-1, keepdim=True)
    child_near = (near[..., channels - 1] > 0).flatten(-2).amax(-1, keepdim=True)
    grown = seen[..., cells + OWN_YEARS:cells + OWN_YEARS + 1] >= ADULT / (LIFE_YEARS[-1] * YEAR) - 1e-6
    return torch.cat([hungry_near, child_near], dim=-1).to(seen.dtype) * grown.to(seen.dtype)


def distractor_cues(seen: torch.Tensor, window: Tuple[int, int], count: int) -> torch.Tensor:
    """`count` distractor signals on grown people: first the two un-conjoined cues, then independent Bernoulli cues."""
    if count <= 0:
        return seen[..., :0]
    from .eraworld import ADULT, LIFE_YEARS, OWN_YEARS, YEAR
    parts = [teammate_near_cues(seen, window)[..., :min(count, SPLIT_CUES)]]
    if count > SPLIT_CUES:
        k, channels = window
        cells = k * k * channels
        grown = (seen[..., cells + OWN_YEARS:cells + OWN_YEARS + 1] >= ADULT / (LIFE_YEARS[-1] * YEAR) - 1e-6).to(seen.dtype)
        for i in range(count - SPLIT_CUES):
            rate = DISTRACTOR_RATES[i % len(DISTRACTOR_RATES)]
            parts.append((torch.rand_like(grown) < rate).to(seen.dtype) * grown)
    return torch.cat(parts, dim=-1)


def child_cue(seen: torch.Tensor, window: Tuple[int, int]) -> torch.Tensor:
    """1 if the person is grown and, on their cell or one next to it, the window shows someone of their group
    who is hungry and a child of their group on the same cell; else 0. Shape (..., 1). It is worked out from
    what the person already sees (the last two cell channels and their own age), so it adds nothing they
    could not know; it only puts the combination into one value (instinct stage). Without the age, a
    hungry child would be shown it about themselves."""
    from .eraworld import ADULT, LIFE_YEARS, OWN_YEARS, YEAR
    k, channels = window
    cells = k * k * channels
    grid = seen[..., :cells].unflatten(-1, (k, k, channels))
    mid = k // 2
    near = grid[..., mid - 1:mid + 2, mid - 1:mid + 2, :]
    both = near[..., channels - 2] * near[..., channels - 1]  # a hungry one and a child of the group on the cell
    grown = seen[..., cells + OWN_YEARS:cells + OWN_YEARS + 1] >= ADULT / (LIFE_YEARS[-1] * YEAR) - 1e-6
    return both.flatten(-2).amax(-1, keepdim=True) * grown


FAKE_CUE_RATE = 0.09  # empirical adult child_cue lit rate (~8.6%-9.0%); fixed across steps so temporal corr = 0.0


def fake_child_cue(seen: torch.Tensor, window: Tuple[int, int]) -> torch.Tensor:
    """Independent Bernoulli cue on grown people at fixed rate FAKE_CUE_RATE, breaking both within-step and cross-step correlation (Exp E-e)."""
    from .eraworld import ADULT, LIFE_YEARS, OWN_YEARS, YEAR
    k, channels = window
    cells = k * k * channels
    grown = seen[..., cells + OWN_YEARS:cells + OWN_YEARS + 1] >= ADULT / (LIFE_YEARS[-1] * YEAR) - 1e-6
    return (torch.rand_like(grown, dtype=seen.dtype) < FAKE_CUE_RATE).to(seen.dtype) * grown.to(seen.dtype)


PLANT_CUES = 4  # plant_cue's values: north, south, west, east, in the order of the four moves (eraworld.MOVES)
WILD = 7  # the window's channel for wild plants (EraWorld.observe)


def plant_cue(seen: torch.Tensor, window: Tuple[int, int]) -> torch.Tensor:
    """For a hungry person not on a plant: which way the nearest wild plant in the window is (1 for each of north,
    south, west and east that brings them closer, by steps; the first such plant in the window's order when several
    are as near, as why_hungry.py counts it); else 0. Shape (..., 4). Like child_cue it is worked out from what the
    person already sees (the plant channel and their own food), and only puts it into a few values
    (instinct stage)."""
    k, channels = window
    cells = k * k * channels
    plants = seen[..., :cells].unflatten(-1, (k, k, channels))[..., WILD] > 0
    offs = torch.arange(k, device=seen.device) - k // 2
    dy, dx = offs.view(k, 1).expand(k, k), offs.view(1, k).expand(k, k)
    dist = (dy.abs() + dx.abs()).float() + 100 * (~plants).float()
    best = dist.flatten(-2).argmin(-1)
    ty, tx = dy.flatten()[best], dx.flatten()[best]
    hungry = seen[..., cells:cells + 2].amin(-1) < 0.6  # as the window marks hungry people
    show = plants.flatten(-2).any(-1) & ~plants[..., k // 2, k // 2] & hungry
    return torch.stack([ty < 0, ty > 0, tx < 0, tx > 0], dim=-1).float() * show.unsqueeze(-1).float()


STARVING = 0.25  # starving_cue's line: as why_hungry.py's lowest band (fed<.25), where the instinct stage's checks look


def starving_cue(seen: torch.Tensor, window: Tuple[int, int]) -> torch.Tensor:
    """1 if the less of the person's two foods is below STARVING, else 0. Shape (..., 1). It is one of the values
    the person already sees about themselves, put as a yes or no (instinct stage)."""
    k, channels = window
    cells = k * k * channels
    return (seen[..., cells:cells + 2].amin(-1, keepdim=True) < STARVING).float()


class Policy(nn.Module):
    def __init__(self, obs_dim: int, num_moves: int, recurrent: bool, writes: bool, hidden: int = 128,
                 cell: str = "gru", critic_hidden: int = 0, window: Optional[Tuple[int, int]] = None,
                 topics: int = 0, items: int = 0, critic_extra: int = 0, direct: bool = False, aux: bool = False, cue: bool = False,
                 plant: bool = False, starving: bool = False, fake_cue: bool = False, split_cues: bool = False, distractors: int = 0):
        super().__init__()
        assert critic_hidden or not critic_extra, "only a separate critic can see more than the actor"
        self.cell = cell
        self.critic_extra = critic_extra  # the last values of each observation are for the critic alone
        self.allowed = None  # if set, a mask of the moves that exist; not saved with the weights
        self.allowed_topics = None  # and of the technologies that can be worked on or taught
        self.lineage = None  # if set, each person's own inherited change to the moves (tensorworld/heritable.py); not saved with the weights
        self.recurrent = recurrent
        self.writes = writes
        self.hidden = hidden
        actor_dim = obs_dim - critic_extra
        self.encoder = WindowEncoder(actor_dim, window, hidden) if window else nn.Sequential(
            nn.Linear(actor_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        if recurrent:
            self.core = nn.LSTM(hidden, hidden) if cell == "lstm" else nn.GRU(hidden, hidden)
        else:
            # Feed-forward core with a parameter count close to the GRU's
            self.core = nn.Sequential(
                nn.Linear(hidden, 2 * hidden), nn.ReLU(),
                nn.Linear(2 * hidden, hidden), nn.ReLU(),
            )
        self.move_head = nn.Linear(hidden, num_moves)
        self.direct_head = None  # with `direct`, the moves also read the observation itself; it starts at zero, so nothing changes until it is trained
        assert not cue or (direct and window), "the cue is read by the direct head, from the window"
        self.cue = window if cue else None  # with `cue`, the direct head also reads child_cue
        assert not fake_cue or cue, "a fake cue takes the place of child_cue"
        self.fake_cue = fake_cue
        if fake_cue:
            self.register_buffer("fake_cue_flag", torch.ones(1))
        assert not split_cues or (direct and window), "split cues are read by the direct head, from the window"
        self.split_cues = window if split_cues else None
        if split_cues:
            self.register_buffer("split_cues_flag", torch.ones(1))
        assert distractors >= 0 and (not distractors or (direct and window)), "distractors are read by the direct head"
        self.distractors = int(distractors)
        self.distractor_window = window if distractors else None
        if distractors:
            self.register_buffer("distractor_cues_flag", torch.ones(int(distractors)))
        assert not plant or (direct and window), "the plant cue is read by the direct head, from the window"
        self.plant = window if plant else None  # with `plant`, it also reads plant_cue, after child_cue
        assert not starving or cue, "the starving cue is read after the hungry-child cue"
        self.starving = window if starving else None  # with `starving`, it also reads starving_cue, last
        if direct:
            extra_dims = (1 if cue else 0) + (SPLIT_CUES if split_cues else 0) + (PLANT_CUES if plant else 0) + (1 if starving else 0) + int(distractors)
            self.direct_head = nn.Linear(actor_dim + extra_dims, num_moves)
            nn.init.zeros_(self.direct_head.weight)
            nn.init.zeros_(self.direct_head.bias)
        self.aux_head = nn.Linear(hidden, actor_dim) if aux else None  # with `aux`, training also asks the features to give back the observation
        self.write_head = nn.Linear(hidden, 2) if writes else None
        self.topic_head = nn.Linear(hidden, topics) if topics else None  # after an action: which technology
        self.item_head = nn.Linear(hidden, items) if items else None  # and which item
        self.value_head = nn.Linear(hidden, 1)
        # By default the critic shares the actor's layers. With critic_hidden it is a separate MLP.
        self.critic = None
        if critic_hidden:
            first = (WindowEncoder(obs_dim, window, critic_hidden),) if window else (nn.Linear(obs_dim, critic_hidden), nn.ReLU())
            self.critic = nn.Sequential(*first, nn.Linear(critic_hidden, critic_hidden), nn.ReLU(),
                                        nn.Linear(critic_hidden, 2 * critic_hidden), nn.ReLU(),
                                        nn.Linear(2 * critic_hidden, 1))

    def initial_state(self, batch: int, device: torch.device):
        h = torch.zeros(1, batch, self.hidden, device=device)
        return (h, h.clone()) if self.cell == "lstm" else h

    def forward(
        self, obs: torch.Tensor, h: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """obs: (S, B, C, k, k). Returns move logits, write logits, value (S, B), new state."""
        flat = obs.flatten(2)
        seen = flat[..., :flat.shape[-1] - self.critic_extra]
        x = self.encoder(seen)
        if self.recurrent:
            x, h = self.core(x, h)
        else:
            x = self.core(x)
        self.features = x  # for the heads that choose after the action
        write_logits = self.write_head(x) if self.writes else None
        value = self.critic(flat) if self.critic is not None else self.value_head(x)
        return self._moves(x, seen), write_logits, value.squeeze(-1), h

    def unroll(self, obs: torch.Tensor, h: torch.Tensor, reset: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a recurrent policy over obs (S, B, D), clearing the state where `reset` (S, B) is set.
        Returns move logits and value."""
        flat = obs.flatten(2)
        seen = flat[..., :flat.shape[-1] - self.critic_extra]
        x = self.encoder(seen)
        outputs = []
        for step, clear in zip(x, reset):
            h = h * ~clear.view(1, -1, 1)
            output, h = self.core(step.unsqueeze(0), h)
            outputs.append(output)
        x = torch.cat(outputs)
        self.features = x
        value = self.critic(flat) if self.critic is not None else self.value_head(x)
        return self._moves(x, seen), value.squeeze(-1)

    def _moves(self, x: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        logits = self.move_head(x) if self.direct_head is None else self.move_head(x) + self.direct_head(self.direct_input(seen))
        if self.lineage is not None:
            logits = logits + self.lineage.delta(x, seen)
        return logits if self.allowed is None else logits.masked_fill(~self.allowed, -1e8)

    def direct_input(self, seen: torch.Tensor) -> torch.Tensor:
        parts = [seen]
        if self.cue is not None:
            parts.append(fake_child_cue(seen, self.cue) if self.fake_cue else child_cue(seen, self.cue))
        if self.split_cues is not None:
            parts.append(teammate_near_cues(seen, self.split_cues))
        if self.plant is not None:
            parts.append(plant_cue(seen, self.plant))
        if self.starving is not None:
            parts.append(starving_cue(seen, self.starving))
        if self.distractors:
            parts.append(distractor_cues(seen, self.distractor_window, self.distractors))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def distributions(self, move_logits, write_logits):
        move_d = Categorical(logits=move_logits)
        write_d = Categorical(logits=write_logits) if write_logits is not None else None
        return move_d, write_d

    @torch.no_grad()
    def act(self, obs: torch.Tensor, h: Optional[torch.Tensor], greedy: bool = False):
        """obs: (B, C, k, k). Returns move, write, joint log-prob, value, new state."""
        move_logits, write_logits, value, h = self.forward(obs.unsqueeze(0), h)
        move_d, write_d = self.distributions(move_logits[0], None if write_logits is None else write_logits[0])
        move = move_d.probs.argmax(-1) if greedy else move_d.sample()
        logp = move_d.log_prob(move)
        if write_d is not None:
            write = write_d.probs.argmax(-1) if greedy else write_d.sample()
            logp = logp + write_d.log_prob(write)
        else:
            write = torch.zeros_like(move)
        return move, write, logp, value[0], h

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

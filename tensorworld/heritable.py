"""
Heritable instinct (instinct stage; after Taylor-Davies et al. 2024, arXiv:2411.10536). Every person carries
their own change to the last layer of the shared network: to their move logits it adds h·ΔW + Δb, where h is the
shared network's features, plus Δc times the hungry-child cue (agent.child_cue) and Δk times whether one of their own
children is next to them and hungry, and, with `starving`, Δs times whether they are starving themselves
(agent.starving_cue). A child is born with its parent's copy plus a little noise. Nothing scores
anyone: the copies that last are those of people who live and have children who live.

A world that dies out starts again with founders whose copies are drawn from people alive in the other worlds
(with noise), or, when testing, from a saved pool (without noise).
"""

import os
from typing import Optional

import torch

from .agent import child_cue, starving_cue
from .eraworld import ADULT, NUM_CELL_CHANNELS

HUNGRY_CHILD = 0.6  # as the window's "hungry" (EraWorld.observe)


class Lineage:
    def __init__(self, env, hidden: int, sigma: float, pool: Optional[torch.Tensor] = None, seed: int = 0,
                 genes: Optional[torch.Tensor] = None, starving: bool = False):
        """`pool`: copies to found worlds from, when testing; children then inherit without noise. `genes`: a mask
        of the numbers that are inherited and change (see genes_of); the others stay 0. None: all of them.
        `starving`: copies also hold Δs; a pool's width says whether its copies do."""
        self.env, self.H, self.M = env, hidden, env.ACTIONS
        self.terms = (pool.shape[1] - hidden * self.M) // self.M if pool is not None else 4 if starving else 3
        assert self.terms in (3, 4), "copies hold Δb, Δc, Δk and maybe Δs"
        self.size = hidden * self.M + self.terms * self.M
        self.sigma = 0.0 if pool is not None else sigma
        self.pool = pool
        self.genes = None if genes is None else genes.nonzero().squeeze(1).to(env.device)
        # ΔW / Δk are left out of the sum when no one can have any
        k0, k1 = hidden * self.M + 2 * self.M, hidden * self.M + 3 * self.M
        self.uses_w = (genes is None or bool(genes[:hidden * self.M].any())) and (pool is None or bool(pool[:, :hidden * self.M].any()))
        self.uses_k = (genes is None or bool(genes[k0:k1].any())) and (pool is None or bool(pool[:, k0:k1].any()))
        self.window = (env.k, NUM_CELL_CHANNELS)
        # The copies of the living sit in rows of `bank`; `row` says which row is each slot's. Most slots are
        # empty, so a copy for every slot would take far more memory. New copies go after the last used row,
        # and when the bank is full the copies of the living are moved to the front.
        self.bank = torch.zeros(max(4096, 4 * int(env.alive.sum())), self.size, device=env.device)
        self.row = torch.full((env.W, env.A), -1, dtype=torch.long, device=env.device)
        self.depth = torch.zeros(env.W, env.A, dtype=torch.long, device=env.device)
        self.used = 0
        self.gen = torch.Generator(device=env.device).manual_seed(seed)
        self.t = None
        self.restarts = 0
        self._found(env.alive.any(1))  # everyone alive now is a founder
        self.t = env.t

    def _noise(self, n: int) -> torch.Tensor:
        if self.sigma == 0:
            return torch.zeros(n, self.size, device=self.env.device)
        if self.genes is None:
            return self.sigma * torch.randn(n, self.size, generator=self.gen, device=self.env.device)
        noise = torch.zeros(n, self.size, device=self.env.device)
        noise[:, self.genes] = self.sigma * torch.randn(n, len(self.genes), generator=self.gen, device=self.env.device)
        return noise

    def sync(self) -> None:
        """Bring the copies up to the world: children born and worlds started again since the last call. Must be
        called every step (delta does it)."""
        env = self.env
        if self.t == env.t:
            return
        if self.t is not None:
            assert env.t == self.t + 1, "a lineage has to see every step"
            if env.births is not None:
                w, child, parent = env.births
                self.put(w, child, self.get(w, parent) + self._noise(len(w)))
                self.depth[w, child] = self.depth[w, parent] + 1
        fresh = env.born == env.t  # worlds that started (again) at this step
        if fresh.any():
            self._found(fresh)
        self.t = env.t

    def _found(self, fresh: torch.Tensor) -> None:
        env = self.env
        w, slot = (fresh.unsqueeze(1) & env.alive).nonzero(as_tuple=True)
        n = len(w)
        if self.t is not None:
            self.restarts += int(fresh.sum())
        if self.pool is not None:
            source = self.pool[torch.randint(len(self.pool), (n,), generator=self.gen, device=env.device)]
            self.depth[w, slot] = 0
        else:
            dw, ds = (env.alive & ~fresh.unsqueeze(1)).nonzero(as_tuple=True)
            if len(dw):
                pick = torch.randint(len(dw), (n,), generator=self.gen, device=env.device)
                source = self.get(dw[pick], ds[pick])
                self.depth[w, slot] = self.depth[dw[pick], ds[pick]] + 1
            else:
                source = torch.zeros(n, self.size, device=env.device)
                self.depth[w, slot] = 0
        self.put(w, slot, source + self._noise(n))

    def mean_generation(self) -> float:
        alive = self.env.alive
        return self.depth[alive].float().mean().item() if alive.any() else 0.0

    def get(self, w: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        return self.bank[self.row[w, slot]]

    def put(self, w: torch.Tensor, slot: torch.Tensor, copies: torch.Tensor) -> None:
        n = len(copies)
        if self.used + n > len(self.bank):
            self._compact(n)
        self.bank[self.used:self.used + n] = copies
        self.row[w, slot] = torch.arange(self.used, self.used + n, device=self.env.device)
        self.used += n

    def _compact(self, extra: int) -> None:
        """Move the copies of the living to the front of the bank, and make it larger if that leaves too little room."""
        keep = self.env.alive & (self.row >= 0)
        rows = self.row[keep]
        m = len(rows)
        size = len(self.bank) if 4 * (m + extra) <= 3 * len(self.bank) else 2 * (m + extra)
        bank = torch.zeros(size, self.size, device=self.env.device)
        bank[:m] = self.bank[rows]
        self.row = torch.where(keep, 0, -1)
        self.row[keep] = torch.arange(m, device=self.env.device)
        self.bank, self.used = bank, m

    def own_child_near(self) -> torch.Tensor:
        return own_child_near(self.env)

    def parts(self, genome: torch.Tensor):
        """ΔW (n, H, M), Δb, Δc, Δk, Δs (n, M); Δs is 0 when the copies do not hold it."""
        n = genome.shape[0]
        dW = genome[:, :self.H * self.M].view(n, self.H, self.M)
        tail = genome[:, self.H * self.M:].view(n, self.terms, self.M).unbind(1)
        db, dc, dk = tail[:3]
        ds = tail[3] if self.terms == 4 else torch.zeros_like(db)
        return dW, db, dc, dk, ds

    def delta(self, x: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """The change to the move logits of the living, whose rows x (..., n, H) and seen (..., n, D) hold in slot order."""
        self.sync()
        env = self.env
        w, slot = env.alive.nonzero(as_tuple=True)
        n = len(w)
        assert x.shape[-2] == n, "a lineage needs one row for each living person, in slot order"
        dW, db, dc, dk, ds = self.parts(self.get(w, slot))
        h = x.reshape(n, self.H)
        cue = child_cue(seen.reshape(n, -1), self.window)
        out = db + dc * cue
        if self.uses_k:
            out = out + dk * self.own_child_near()[w, slot].unsqueeze(1)
        if self.terms == 4:
            out = out + ds * starving_cue(seen.reshape(n, -1), self.window)
        if self.uses_w:
            out = out + torch.bmm(h.unsqueeze(1), dW).squeeze(1)
        return out.view(*x.shape[:-1], self.M)

    def living(self) -> torch.Tensor:
        w, slot = self.env.alive.nonzero(as_tuple=True)
        return self.get(w, slot)


def own_child_near(env) -> torch.Tensor:
    """(W, A): 1 for a grown person with a hungry child of their own on their cell or one of the eight around it."""
    kid = env.alive & (env.parent >= 0) & (env.age < ADULT) & (env.body.min(2).values < HUNGRY_CHILD)
    kw, ks = kid.nonzero(as_tuple=True)
    p = env.parent[kw, ks]
    # a slot is used again after a death, so the parent must be alive and older than the child
    ok = env.alive[kw, p] & (env.age[kw, p] > env.age[kw, ks]) & ((env.pos[kw, p] - env.pos[kw, ks]).abs().amax(1) <= 1)
    near = torch.zeros(env.W, env.A, device=env.device)
    near[kw[ok], p[ok]] = 1.0
    return near * (env.age >= ADULT)


def care_split_masks(env, obs: torch.Tensor, w: torch.Tensor, slot: torch.Tensor):
    """Mutually exclusive masks over living grown people carrying food (`own`, `only other`, `no hungry child`)
    plus `starving`, aligned with child_cue / own_child_near / starving_cue."""
    window = (env.k, NUM_CELL_CHANNELS)
    seen = obs if env.living_only else obs[w * env.A + slot]
    grown_packed = (env.age[w, slot] >= ADULT) & (env.pack[w, slot].sum(1) > 0)
    own = grown_packed & (own_child_near(env)[w, slot] > 0)
    any_cue = child_cue(seen, window)[:, 0] > 0
    other = grown_packed & ~own & any_cue
    none = grown_packed & ~own & ~any_cue
    low = starving_cue(seen, window)[:, 0] > 0
    return (("own hungry child", own), ("only other child", other), ("no hungry child", none)), low


def genes_of(name: str, hidden: int, moves: int, give: int = 16) -> Optional[torch.Tensor]:
    """The mask of inherited numbers: "all"; "small" for Δb, Δc and Δk (no ΔW); "give" for only their entries for
    giving; "give_starving" for those and Δs's entry for giving; "give3" for Δb, Δc and Δs for giving without Δk."""
    if name == "all":
        return None
    terms = 4 if starving_genes(name) else 3
    mask = torch.zeros(hidden * moves + terms * moves, dtype=torch.bool)
    tail = mask[hidden * moves:].view(terms, moves)
    if name == "small":
        tail[:] = True
    elif name in ("give", "give_starving"):
        tail[:, give] = True
    elif name == "give3":
        tail[[0, 1, 3], give] = True
    else:
        raise ValueError(f"unknown genes {name!r}")
    return mask


def starving_genes(name: str) -> bool:
    return name in ("give_starving", "give3")


from pathlib import Path


def checkpoint_path(label: str) -> str:
    """Resolve either a bare model label under `results/era_diag/` (with sibling `inputs/` / export fallback) or an explicit `.pt` path."""
    if label.endswith(".pt") or "/" in label or "\\" in label:
        if os.path.exists(label):
            return label
        export_dir = os.environ.get("AGI_EXPORT_DIR")
        if export_dir:
            exp_cand = Path(export_dir) / "era_diag" / Path(label).name
            if exp_cand.is_file():
                return str(exp_cand)
        bundled = Path(__file__).resolve().parents[2] / "inputs" / Path(label).name
        if bundled.is_file():
            return str(bundled)
        return label
    cand = f"results/era_diag/{label}.pt"
    if os.path.exists(cand):
        return cand
    export_dir = os.environ.get("AGI_EXPORT_DIR")
    if export_dir:
        exp_cand = Path(export_dir) / "era_diag" / f"{label}.pt"
        if exp_cand.is_file():
            return str(exp_cand)
    bundled = Path(__file__).resolve().parents[2] / "inputs" / f"{label}.pt"
    if bundled.is_file():
        return str(bundled)
    return cand


def out_dir_path() -> str:
    """Return output checkpoint dir: `$AGI_EXPORT_DIR/era_diag` under host batches, else `results/era_diag`."""
    export_dir = os.environ.get("AGI_EXPORT_DIR")
    if export_dir:
        d = os.path.join(export_dir, "era_diag")
        os.makedirs(d, exist_ok=True)
        return d
    os.makedirs("results/era_diag", exist_ok=True)
    return "results/era_diag"


def pool_path(label: str) -> str:
    return f"results/era_diag/{label}_pool.pt"


def load_pool(policy, weights: str, device) -> None:
    """For the test scripts: if the weights at path `weights` were made by heritable evolution, their people act with
    copies drawn from the pool saved next to them. Call bind(policy, env) before each step's choice."""
    path = weights[:-len(".pt")] + "_pool.pt"
    policy.pool = torch.load(path, map_location=device)["genomes"] if os.path.exists(path) else None
    if policy.pool is not None:
        print(f"{weights}: heritable, {len(policy.pool)} copies in the pool", flush=True)
    policy.lineages = {}


def bind(policy, env) -> None:
    """Use this world's lineage, made on first sight, and bring it up to the world."""
    if getattr(policy, "pool", None) is None:
        return
    if id(env) not in policy.lineages:
        policy.lineages[id(env)] = Lineage(env, policy.hidden, 0.0, pool=policy.pool, seed=11)
    policy.lineage = policy.lineages[id(env)]
    policy.lineage.sync()

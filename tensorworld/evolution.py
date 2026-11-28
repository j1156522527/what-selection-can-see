"""
The instinct stage by selection instead of learning (instinct-stage evolution). Each group of each world is given one
member of a population of policies; all its people act by that member for a stretch of years, and a member's
fitness is the reward its groups' people get each step, the same reward PPO trains on. The policies change by
evolution strategies (Salimans et al. 2017): pairs of opposite random changes to the shared weights, and a
step towards the changes whose groups did better. Nothing is learned within a life.
"""

import re
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import torch
from torch.distributions import Categorical
from torch.func import functional_call, vmap

from .agent import PLANT_CUES, SPLIT_CUES, Policy, load_direct_policy_state
from .erappo import INSTINCT_ACTIONS, INSTINCT_TECHS
from .eraworld import GROUP_SIZE, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, EraWorld
from .maps import MAPS
from .techtree import TECHS

ACTOR = ("encoder", "core", "move_head", "direct_head", "topic_head", "item_head")  # what evolves; the critic is left as it began


@dataclass
class EvolveConfig:
    maps: Sequence[str] = tuple(MAPS)
    copies: int = 32
    population: int = 64  # members, in pairs of opposite changes
    sigma: float = 0.02  # size of a member's change to the weights
    lr: float = 0.01
    weight_decay: float = 0.005
    years: int = 50  # each generation's worlds run this long from their founders
    generations: int = 100
    hidden: int = 256
    critic_hidden: int = 256
    instinct: bool = True  # the actions of the stage before culture, as in erappo
    start_from: str = ""  # weights to begin with, such as a policy trained by PPO
    evolve: Sequence[str] = ACTOR  # the parts that change, by name or name prefix ("core.2"), or single weights ("direct_head.weight[16][-1]"); the rest of the actor stays as it began
    cue_evolve: Sequence[str] = ()  # optional single weights inside `evolve` given separate sigma/lr (M4b hybrid control)
    cue_sigma: float = 0.0  # perturbation scale for `cue_evolve` when > 0
    cue_lr: float = 0.0  # Adam step size for `cue_evolve` when > 0
    direct: bool = False  # the moves also read the observation itself through a head that starts at zero (Policy's `direct`)
    cue: bool = False  # and that head also reads whether a hungry child of the group is near (Policy's `cue`, agent.child_cue)
    fake_cue: bool = False  # or child_cue permuted across grown people so the rate matches without targeting (Exp E-e)
    split_cues: bool = False  # un-conjoined hungry_teammate_near & child_teammate_near instead of conjunction
    distractors: int = 0  # extra distractor cue columns appended last for selection-among-cues controls (M6)
    plant: bool = False  # and, after it, which way the nearest plant is for a hungry person (Policy's `plant`, agent.plant_cue)
    starving: bool = False  # and, last, whether the person is starving (Policy's `starving`, agent.starving_cue)
    save_to: str = ""  # the policy after each generation, and what is needed to carry on
    resume: str = ""
    seed: int = 0
    chunk: int = 0  # members that choose at once (0: all); fewer need less memory and choose the same


def actor_names(policy: Policy):
    return [name for name, _ in policy.named_parameters() if name.split(".")[0] in ACTOR]


def batched_actor(policy: Policy):
    """A function of (stacked weights, (P, M, D) observations) that gives the move, technology and item
    logits of P members at once, each for its own M rows."""
    modules = {name: getattr(policy, name) for name in ACTOR}

    def one(params: Dict[str, torch.Tensor], x: torch.Tensor):
        part = lambda name: {key[len(name) + 1:]: value for key, value in params.items() if key.startswith(name + ".")}
        h = functional_call(modules["core"], part("core"), (functional_call(modules["encoder"], part("encoder"), (x,)),))
        move, topic, item = (functional_call(modules[name], part(name), (h,)) for name in ("move_head", "topic_head", "item_head"))
        if modules["direct_head"] is not None:
            move = move + functional_call(modules["direct_head"], part("direct_head"), (policy.direct_input(x),))
        return move, topic, item

    return vmap(one, randomness="different") if (policy.fake_cue or policy.distractors > SPLIT_CUES) else vmap(one)


def member_of_groups(W: int, members: int, gen: torch.Generator, device) -> torch.Tensor:
    """(W, NUM_GROUPS): which member each group follows. Every member gets as many groups of each of the
    seven homes as the others, give or take one, on worlds drawn at random; with fewer worlds than members,
    the homes take turns so that every member still gets groups."""
    out = torch.empty(W, NUM_GROUPS, dtype=torch.long, device=device)
    for g in range(NUM_GROUPS):
        out[torch.randperm(W, generator=gen, device=device), g] = (torch.arange(W, device=device) + g * W) % members
    return out


def centred_ranks(x: torch.Tensor) -> torch.Tensor:
    ranks = torch.empty_like(x)
    ranks[x.argsort()] = torch.arange(len(x), dtype=x.dtype, device=x.device)
    return ranks / (len(x) - 1) - 0.5


def single_weight(part: str):
    """'direct_head.weight[16][-1]' -> ('direct_head.weight', (16, -1)); a whole part -> None."""
    match = re.fullmatch(r"([\w.]+)((?:\[-?\d+\])+)", part)
    return (match.group(1), tuple(int(i) for i in re.findall(r"-?\d+", match.group(2)))) if match else None


def resolve_cue_indices(cue_specs: Sequence[str], names: Sequence[str], sizes: Sequence[int],
                        cells: Sequence[tuple], params: Dict[str, torch.Tensor]):
    """Map single-weight specs inside `evolve` to flat indices inside `theta`."""
    offsets = {}
    pos = 0
    for name, sz in zip(names, sizes):
        offsets[name] = pos
        pos += sz
    resolved = []
    for spec in cue_specs:
        parsed = single_weight(spec)
        if parsed is None:
            raise ValueError(f"cue_evolve entry {spec!r} must address a single weight")
        pname, raw_idx = parsed
        if pname in offsets:
            shape = params[pname].shape
            if len(raw_idx) != len(shape):
                raise ValueError(f"Index rank mismatch for {spec!r}: expected {len(shape)}, got {len(raw_idx)}")
            norm_idx = tuple(i % d for i, d in zip(raw_idx, shape))
            flat, stride = 0, 1
            for i, d in reversed(list(zip(norm_idx, shape))):
                flat += i * stride
                stride *= d
            resolved.append((spec, offsets[pname] + flat))
            continue
        matched = None
        for k, (cn, cidx) in enumerate(cells):
            if cn == pname and len(raw_idx) == len(cidx) == len(params[cn].shape):
                shape = params[cn].shape
                if tuple(i % d for i, d in zip(raw_idx, shape)) == tuple(i % d for i, d in zip(cidx, shape)):
                    matched = pos + k
                    break
        if matched is None:
            raise ValueError(f"cue_evolve entry {spec!r} is not inside cfg.evolve")
        resolved.append((spec, matched))
    indices = [idx for _, idx in resolved]
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate coordinates in cue_evolve: {cue_specs!r}")
    return resolved


def run_members(env: EraWorld, act_all, stacked, follows: torch.Tensor, members: int, steps: int, allowed: torch.Tensor,
                allowed_topics: torch.Tensor, watch: Optional[Callable] = None, chunk: int = 0) -> torch.Tensor:
    """Run the worlds from where they are for `steps`, each group's living people acting by the member it
    follows (`follows`, (W, NUM_GROUPS)). Returns the reward each group got over the run, (W, NUM_GROUPS):
    each of a group's living people gets the same each step, so it is counted once. `watch(w, slot, move)`,
    if given, sees each step's choices before the world moves. With `chunk`, the members choose that many at a
    time, which needs less memory and chooses the same."""
    device = follows.device
    total = torch.zeros(env.W, NUM_GROUPS, device=device)
    obs = env.observe()
    for _ in range(steps):
        w, slot = env.alive.nonzero(as_tuple=True)
        act = torch.zeros(env.N, dtype=torch.long, device=device)
        topic, item = torch.full((env.N,), -1, device=device), torch.full((env.N,), -1, device=device)
        if len(w):
            who = follows[w, env.group[w, slot]]
            order = who.argsort(stable=True)
            count = torch.bincount(who, minlength=members)
            place = torch.arange(len(who), device=device) - (count.cumsum(0) - count)[who[order]]
            rows = torch.zeros(members, int(count.max()), obs.shape[1], device=device)
            rows[who[order], place] = obs[order]
            if chunk and chunk < members:
                outs = [act_all({name: value[c:c + chunk] for name, value in stacked.items()}, rows[c:c + chunk])
                        for c in range(0, members, chunk)]
                move_l, topic_l, item_l = (torch.cat(parts) for parts in zip(*outs))
            else:
                move_l, topic_l, item_l = act_all(stacked, rows)
            pick = (who[order], place)
            move = torch.empty(len(who), dtype=torch.long, device=device)
            move[order] = Categorical(logits=move_l[pick].masked_fill(~allowed, -1e8)).sample()
            can_work, can_teach, can_store, can_take = env.options()
            topics = torch.where((move == 9).unsqueeze(1), can_teach, can_work)
            topics = (topics | ~topics.any(1, keepdim=True)) & allowed_topics
            items = torch.where((move == 11).unsqueeze(1), can_take, can_store)
            items = items | ~items.any(1, keepdim=True)
            t_logits, i_logits = torch.empty_like(topic_l[pick]), torch.empty_like(item_l[pick])
            t_logits[order], i_logits[order] = topic_l[pick], item_l[pick]
            idx = w * env.A + slot
            act[idx] = move
            topic[idx] = Categorical(logits=t_logits.masked_fill(~topics, -1e8)).sample()
            item[idx] = Categorical(logits=i_logits.masked_fill(~items, -1e8)).sample()
            if watch is not None:
                watch(w, slot, move)
        obs, reward, _ = env.step(act, topic, item)
        total += reward.view(env.W, NUM_GROUPS, GROUP_SIZE).amax(2)
    return total


def evolve(cfg: EvolveConfig, device: torch.device, log: Optional[Callable[[Dict], None]] = None):
    torch.manual_seed(cfg.seed)
    assert cfg.population % 2 == 0
    env = EraWorld(cfg.maps, cfg.copies, device=device, seed=cfg.seed, restart=False)
    env.living_only = True
    obs = env.observe()
    policy = Policy(obs.shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
                    window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, direct=cfg.direct, cue=cfg.cue,
                    plant=cfg.plant, starving=cfg.starving, fake_cue=cfg.fake_cue, split_cues=cfg.split_cues,
                    distractors=cfg.distractors).to(device)
    allowed = torch.ones(env.ACTIONS, dtype=torch.bool, device=device)
    allowed_topics = torch.ones(len(TECHS), dtype=torch.bool, device=device)
    if cfg.instinct:
        allowed[:] = False
        allowed[list(INSTINCT_ACTIONS)] = True
        allowed_topics = torch.tensor([tech.name in INSTINCT_TECHS for tech in TECHS], device=device)
    if cfg.start_from:
        state = torch.load(cfg.start_from, map_location=device, weights_only=True)
        load_direct_policy_state(policy, state)
    params = dict(policy.named_parameters())
    cells = [single_weight(part) for part in cfg.evolve if single_weight(part)]  # (name, index) of single weights that change
    wholes = [part for part in cfg.evolve if not single_weight(part)]
    changes = lambda name: any(name == part or name.startswith(part + ".") for part in wholes)
    fixed = [name for name in actor_names(policy) if not changes(name)]
    names = [name for name in actor_names(policy) if changes(name)]
    shapes = [params[name].shape for name in names]
    sizes = [params[name].numel() for name in names] + ([len(cells)] if cells else [])
    theta = torch.cat([params[name].detach().reshape(-1) for name in names] + [params[name].detach()[index].reshape(1) for name, index in cells])
    cue_resolved = resolve_cue_indices(cfg.cue_evolve, names, sizes, cells, params) if cfg.cue_evolve else []
    if cue_resolved:
        cue_idx_t = torch.tensor([idx for _, idx in cue_resolved], dtype=torch.long, device=device)
        cue_mask = torch.zeros(theta.numel(), dtype=torch.bool, device=device)
        cue_mask[cue_idx_t] = True
        base_idx_t = (~cue_mask).nonzero(as_tuple=True)[0]
        sigma_vec = torch.full((theta.numel(),), cfg.sigma, dtype=theta.dtype, device=device)
        if cfg.cue_sigma > 0:
            sigma_vec[cue_idx_t] = cfg.cue_sigma
        cue_lr = cfg.cue_lr if cfg.cue_lr > 0 else cfg.lr
        opt_base = theta[base_idx_t].clone().requires_grad_(True)
        opt_cue = theta[cue_idx_t].clone().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [opt_base], "lr": cfg.lr}, {"params": [opt_cue], "lr": cue_lr}])
        total_dim = theta.numel()
    else:
        sigma_vec = cfg.sigma
        opt_theta = theta.clone().requires_grad_(True)
        opt = torch.optim.Adam([opt_theta], lr=cfg.lr)
    noise_gen = torch.Generator(device=device)
    assign_gen = torch.Generator(device=device)
    start, history = 0, []
    if cfg.resume:
        saved = torch.load(cfg.resume, map_location=device, weights_only=False)
        policy.load_state_dict(saved["policy"])
        if cue_resolved:
            opt_base.data.copy_(saved["theta"][base_idx_t])
            opt_cue.data.copy_(saved["theta"][cue_idx_t])
        else:
            opt_theta.data.copy_(saved["theta"])
        opt.load_state_dict(saved["opt"])
        start, history = saved["generation"], saved["history"]
    act_all = batched_actor(policy)
    P, half, steps = cfg.population, cfg.population // 2, cfg.years * 16
    members = P + 1  # the last one is the unchanged centre, watched but not used for the step

    for generation in range(start, cfg.generations):
        t0 = time.time()
        noise_gen.manual_seed(cfg.seed * 100003 + generation)
        assign_gen.manual_seed(cfg.seed * 100019 + generation)
        if cue_resolved:
            theta = torch.empty(total_dim, dtype=opt_base.dtype, device=device)
            theta[base_idx_t] = opt_base.detach()
            theta[cue_idx_t] = opt_cue.detach()
        else:
            theta = opt_theta.detach()
        eps = torch.randn(half, theta.numel(), generator=noise_gen, device=device)
        flat = torch.cat([theta + sigma_vec * eps, theta - sigma_vec * eps, theta.unsqueeze(0)])  # (members, n)
        stacked = dict(zip(names, (part.view(members, *shape) for part, shape in zip(flat.split(sizes, 1), shapes))))
        stacked.update({name: params[name].detach().expand(members, *params[name].shape) for name in fixed})  # shared by every member
        for k, (name, index) in enumerate(cells):
            if stacked[name].stride(0) == 0:
                stacked[name] = stacked[name].clone()  # its own copy for each member, which then differs in that weight
            stacked[name][(slice(None),) + index] = flat[:, sum(sizes[:len(names)]) + k]
        env.reset_worlds(torch.ones(env.W, dtype=torch.bool, device=device))
        follows = member_of_groups(env.W, members, assign_gen, device)
        groups_of = torch.bincount(follows.reshape(-1), minlength=members).float()
        per_group = run_members(env, act_all, stacked, follows, members, steps, allowed, allowed_topics, chunk=cfg.chunk)
        fitness = torch.zeros(members, device=device).index_add_(0, follows.reshape(-1), per_group.reshape(-1))
        fitness = fitness / groups_of / steps  # per group and step
        u = centred_ranks(fitness[:P])
        grad = (u[:half] - u[half:]) @ eps / (P * sigma_vec)
        opt.zero_grad()
        step_grad = -(grad - cfg.weight_decay * theta)
        if cue_resolved:
            opt_base.grad = step_grad[base_idx_t]
            opt_cue.grad = step_grad[cue_idx_t]
            opt.step()
            updated = torch.empty_like(theta)
            updated[base_idx_t] = opt_base.detach()
            updated[cue_idx_t] = opt_cue.detach()
        else:
            opt_theta.grad = step_grad
            opt.step()
            updated = opt_theta.detach()
        with torch.no_grad():
            parts = updated.split(sizes)
            for name, part in zip(names, parts):
                params[name].copy_(part.view(params[name].shape))
            for k, (name, index) in enumerate(cells):
                params[name][index] = parts[-1][k]
        row = {"generation": generation + 1, "centre": fitness[P].item(), "mean": fitness[:P].mean().item(),
               "best": fitness[:P].max().item(), "people": env.alive.sum().item() / env.W,
               "worlds_alive": env.alive.any(1).float().mean().item(), "seconds": time.time() - t0}
        if cells or cue_resolved:  # track explicitly chosen single weights after each step
            weights_log = dict(zip([part for part in cfg.evolve if single_weight(part)], parts[-1].tolist())) if cells else {}
            for spec, tidx in cue_resolved:
                weights_log[spec] = updated[tidx].item()
            row["weights"] = weights_log
        history.append(row)
        if log is not None:
            log(row)
        if cfg.save_to:
            torch.save({"policy": policy.state_dict(), "theta": updated, "opt": opt.state_dict(),
                        "generation": generation + 1, "history": history}, f"{cfg.save_to}_state.pt")
            torch.save(policy.state_dict(), f"{cfg.save_to}.pt")
    env.living_only = False
    return policy, history, env

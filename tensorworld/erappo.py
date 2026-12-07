"""
PPO for the era world. The world never stops, so a rollout is a fixed slice of time and the value of
its last state is bootstrapped. Only living people are trained on. The agent is not told when a
person dies, except through the end of that person's rewards.
"""

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .agent import PLANT_CUES, Policy, load_direct_policy_state
from torch.distributions import Categorical

from .eraworld import GROUP_SIZE, NUM_CELL_CHANNELS, NUM_GROUPS, NUM_ITEMS, TECHS, EraWorld
from .maps import MAPS
from .techtree import TECHS


@dataclass
class EraConfig:
    maps: Sequence[str] = tuple(MAPS)
    copies: int = 16
    rollout: int = 128
    total_steps: int = 50_000_000  # steps of living people
    hidden: int = 256
    critic_hidden: int = 256
    memory: bool = False  # a GRU that keeps a state for each person, cleared when they die
    sequence: int = 32  # steps of a training run with memory; must divide `rollout`
    max_sequences: int = 2000  # at most this many runs in one minibatch, to stay inside video memory
    civilisation: bool = False  # a death does not end a person's return: their group's value takes over
    show_birth_gap: bool = True  # people see how long ago they last had a child
    show_team: bool = False  # people see how well fed their group is
    solo_reward: bool = False  # diagnostic only, see EraWorld
    critic_team: bool = False  # the critic, not the actor, sees how well fed the group is; the reward is unchanged
    kin_reward: bool = False  # each person is paid for themselves and their young children, not for the group
    imitate_share: float = 0.0  # also copy the choices of the people of this share of groups that got the most reward in the rollout
    imitate_coef: float = 0.1  # how much the copying counts against the rest of the loss
    aux_coef: float = 0.0  # if set, the actor's features must also give back what the person sees, through a linear head; the reward is unchanged
    collapse: float = 0.25  # stop when people stay below this share of their peak, and keep the policy of the peak
    collapse_patience: int = 20  # updates
    conv: bool = True  # read the cells around a person with convolutions
    team_norm: bool = True  # scale advantages among people of teams of like size, so large teams do not drown out small ones
    popart: bool = False  # when the return scale changes, change the critic's output with it so that its values keep their meaning
    offload_obs: bool = True  # store rollout uint8 observations in CPU RAM on CUDA and pack in-place without torch.cat doubling
    fused: bool = True  # the optimiser's work in one call on the GPU
    save_every: int = 0  # keep a checkpoint each time this many more steps have been lived
    save_to: str = ""  # path prefix of the checkpoints
    resume: str = ""  # checkpoint to carry on from: the policy, optimiser and counters return, the worlds start afresh
    instinct: bool = False  # the stage before culture: people can only move, gather, eat, have children and give food
    start_from: str = ""  # weights to begin with, such as those of the instinct stage; the optimiser and counters start afresh
    direct: bool = False  # the moves also read the observation through a linear head that starts at zero (Policy's `direct`)
    cue: bool = False  # and that head also reads whether a hungry child is near (agent.child_cue); the reward is unchanged
    two_weights: bool = False  # freeze all actor weights except child_cue -> give and give bias (Exp F3), keeping critic trainable
    lr: float = 3e-4
    gamma: float = 0.999
    gae_lambda: float = 0.99
    history: int = 4800  # steps before a world gives way to a new one: 300 years, or ten lifetimes of the first era
    clip: float = 0.2
    epochs: int = 2
    minibatches: int = 512
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0


# What people could do before Homo sapiens, from the record of apes and early hominins (instinct stage):
# move, gather, work stone and make fire, collect materials, eat, show others, have and feed children, watch and take land.
# Left out: planting, storing and taking from a store, and trade.
INSTINCT_ACTIONS = (0, 1, 2, 3, 4, 5, 8, 9, 10, 12, 13, 15, 16)
INSTINCT_TECHS = ("gather", "stone_tool", "fire")


def highest_era(env: EraWorld) -> torch.Tensor:
    """The highest era any living person of each world knows a technology of."""
    eras = torch.tensor([t.era for t in TECHS], device=env.device)
    level = (env.knows * (eras + 1)).amax((1, 2))
    return level - 1


def to_bytes(obs: torch.Tensor) -> torch.Tensor:
    return (obs * 255).round().clamp(0, 255).to(torch.uint8)


def _pack_obs(kept: List[torch.Tensor], total_n: int, obs_dim: int, target_device: torch.device) -> torch.Tensor:
    """Assemble rollout uint8 observations in-place while popping chunks to avoid 2x peak RAM."""
    flat = torch.empty((total_n, obs_dim), dtype=torch.uint8, device=target_device)
    pos = total_n
    while kept:
        chunk = kept.pop()
        n_rows = chunk.shape[0]
        pos -= n_rows
        if n_rows:
            flat[pos:pos + n_rows].copy_(chunk)
        del chunk
    if pos != 0:
        raise RuntimeError(f"Observation row mismatch in _pack_obs: expected {total_n}, leftover {pos}")
    return flat


def _gather_obs(flat_obs: torch.Tensor, rows: torch.Tensor, device: torch.device, cols: Optional[int] = None) -> torch.Tensor:
    """Fetch minibatch uint8 observations onto `device` without altering device RNG state."""
    idx = rows.cpu() if flat_obs.device != rows.device else rows
    sel = flat_obs[idx] if cols is None else flat_obs[idx, :cols]
    return sel.to(device, non_blocking=True) if sel.device != device else sel


def clip_gradients(policy: Policy, max_norm: float) -> None:
    """Clip the critic apart from the actor, so that large value errors cannot shrink the policy's update."""
    if getattr(policy, "_clip_groups", None) is None:  # the same lists every time, so worked out once
        policy._clip_groups = ([p for name, p in policy.named_parameters() if not name.startswith("critic") and p.requires_grad],
                               [p for name, p in policy.named_parameters() if name.startswith("critic") and p.requires_grad])
    actor, critic = policy._clip_groups
    nn.utils.clip_grad_norm_(actor, max_norm)
    nn.utils.clip_grad_norm_(critic, max_norm)


def team_value(values: torch.Tensor, living: torch.Tensor, ended: torch.Tensor, worlds: int):
    """For each slot, the mean value of the living people of its group, and whether the group goes on at all."""
    v = (values * living).view(worlds, NUM_GROUPS, GROUP_SIZE)
    heads = living.view(worlds, NUM_GROUPS, GROUP_SIZE).sum(2, keepdim=True)
    goes_on = (heads > 0) & ~ended.view(worlds, 1, 1)
    mean = v.sum(2, keepdim=True) / heads.clamp(min=1) * goes_on
    return mean.expand_as(v).reshape(-1), goes_on.expand_as(v).reshape(-1)


def choice_dists(policy: Policy, features: torch.Tensor, topics: torch.Tensor, items: torch.Tensor):
    """What a person works on or teaches and what they store or take, among what `topics` and `items` allow."""
    topics, items = topics | ~topics.any(1, keepdim=True), items | ~items.any(1, keepdim=True)
    if policy.allowed_topics is not None:
        topics = topics & policy.allowed_topics
    return Categorical(logits=policy.topic_head(features).masked_fill(~topics, -1e8)), Categorical(logits=policy.item_head(features).masked_fill(~items, -1e8))


def choice_terms(act: torch.Tensor, topic_d, item_d, topic: torch.Tensor, item: torch.Tensor):
    """Log-probability and entropy of the choices that count for these actions."""
    names_topic, names_item = (act == 5) | (act == 9), (act == 7) | (act == 11)
    logp = names_topic * topic_d.log_prob(topic) + names_item * item_d.log_prob(item)
    return logp, names_topic * topic_d.entropy() + names_item * item_d.entropy()


@torch.no_grad()
def decide(policy: Policy, env: EraWorld, obs: torch.Tensor, state):
    """Choose for the living: `obs` holds one row for each, in slot order."""
    logits, _, value, state = policy(obs.unsqueeze(0), state)
    features = policy.features[0]
    dist = Categorical(logits=logits[0])
    move = dist.sample()
    can_work, can_teach, can_store, can_take = env.options()
    topics = torch.where((move == 9).unsqueeze(1), can_teach, can_work)
    items = torch.where((move == 11).unsqueeze(1), can_take, can_store)
    topic_d, item_d = choice_dists(policy, features, topics, items)
    topic, item = topic_d.sample(), item_d.sample()
    logp = dist.log_prob(move) + choice_terms(move, topic_d, item_d, topic, item)[0]
    return move, topic, item, logp, value[0], state, topics, items


def train_era(cfg: EraConfig, device: torch.device, log: Optional[Callable[[Dict], None]] = None):
    torch.manual_seed(cfg.seed)
    env = EraWorld(cfg.maps, cfg.copies, device=device, seed=cfg.seed, history=cfg.history, show_birth_gap=cfg.show_birth_gap,
                   show_team=cfg.show_team, solo_reward=cfg.solo_reward, critic_team=cfg.critic_team,
                   kin_reward=cfg.kin_reward)
    env.living_only = True
    obs = env.observe()
    policy = Policy(obs.shape[1], env.ACTIONS, recurrent=cfg.memory, writes=False, hidden=cfg.hidden,
                    critic_hidden=cfg.critic_hidden, window=(env.k, NUM_CELL_CHANNELS) if cfg.conv else None, topics=len(TECHS), items=NUM_ITEMS,
                    critic_extra=env.critic_columns, aux=cfg.aux_coef > 0, direct=cfg.direct or cfg.cue, cue=cfg.cue).to(device)
    if cfg.instinct:
        policy.allowed = torch.zeros(env.ACTIONS, dtype=torch.bool, device=device)
        policy.allowed[list(INSTINCT_ACTIONS)] = True
        policy.allowed_topics = torch.zeros(len(TECHS), dtype=torch.bool, device=device)
        policy.allowed_topics[[i for i, tech in enumerate(TECHS) if tech.name in INSTINCT_TECHS]] = True
    if cfg.start_from:
        saved = torch.load(cfg.start_from, map_location=device, weights_only=True)
        load_direct_policy_state(policy, saved)
    cue_col = -1 - (PLANT_CUES if policy.plant else 0) - (1 if policy.starving else 0) - policy.distractors if policy.cue is not None else None
    if cfg.two_weights:
        assert cfg.direct and cfg.cue, "two_weights PPO optimizes child_cue -> give and give bias"
        for name, param in policy.named_parameters():
            if not name.startswith("critic") and not name.startswith("direct_head."):
                param.requires_grad_(False)
        w_mask = torch.zeros_like(policy.direct_head.weight)
        w_mask[16, cue_col] = 1.0
        b_mask = torch.zeros_like(policy.direct_head.bias)
        b_mask[16] = 1.0
        policy.direct_head.weight.register_hook(lambda g: g * w_mask)
        policy.direct_head.bias.register_hook(lambda g: g * b_mask)
    opt = torch.optim.Adam([p for p in policy.parameters() if p.requires_grad], lr=cfg.lr, eps=1e-5, fused=cfg.fused and device.type == "cuda")
    S, N, D = cfg.rollout, env.N, obs.shape[1]
    buf_act = torch.zeros(S, N, dtype=torch.long, device=device)
    buf_logp, buf_val, buf_rew = (torch.zeros(S, N, device=device) for _ in range(3))
    buf_alive, buf_done, buf_cut = (torch.zeros(S, N, dtype=torch.bool, device=device) for _ in range(3))
    buf_team = torch.zeros(S, N, device=device)
    buf_ended = torch.zeros(S, env.W, dtype=torch.bool, device=device)
    L = cfg.sequence
    h = torch.zeros(1, N, cfg.hidden, device=device) if cfg.memory else None
    buf_h = torch.zeros(S // L, N, cfg.hidden, device=device) if cfg.memory else None  # the state at the start of each run
    alive = env.alive.reshape(-1).clone()
    history: List[Dict] = []
    lived, update, t_start = 0, 0, time.time()
    returns = torch.zeros(N, device=device)  # discounted return so far, to keep the value targets near 1
    return_var, scale = 1.0, 1.0
    peak, low, best = 0.0, 0, None
    if cfg.resume:
        saved = torch.load(cfg.resume, map_location=device, weights_only=True)
        policy.load_state_dict(saved["policy"])
        opt.load_state_dict(saved["opt"])
        lived, update, return_var, peak, best = saved["lived"], saved["update"], saved["return_var"], saved["peak"], saved["best"]
        scale = max(return_var, 1e-6) ** 0.5
    lived_before = lived
    next_save = (lived // cfg.save_every + 1) * cfg.save_every if cfg.save_every else 0

    offload_obs = cfg.offload_obs and device.type == "cuda"
    obs_dev = torch.device("cpu") if offload_obs else device

    while lived < cfg.total_steps:
        update += 1
        for g in opt.param_groups:
            g["lr"] = cfg.lr * max(1 - lived / cfg.total_steps, 0.05)
        ended = 0
        kept, kept_topic, kept_item, kept_topics, kept_items = [], [], [], [], []  # observations and choices of the living, step by step
        for t in range(S):
            idx = alive.nonzero().squeeze(1)
            act = torch.zeros(N, dtype=torch.long, device=device)
            obs_b = to_bytes(obs)  # the policy acts on exactly what it is later trained on
            kept.append(obs_b.cpu() if offload_obs else obs_b)
            if cfg.memory and t % L == 0:
                buf_h[t // L] = h[0]
            state = h[:, idx] if cfg.memory else None
            move, topic, item, logp, value, state, can_topics, can_items = decide(policy, env, obs_b.float() / 255, state)
            del obs_b
            kept_topic.append(topic)
            kept_item.append(item)
            kept_topics.append(can_topics)
            kept_items.append(can_items)
            if cfg.memory:
                h[:, idx] = state
            act[idx] = move
            buf_act[t], buf_alive[t] = act, alive
            if cfg.team_norm:
                buf_team[t] = env._heads()[env.w_idx, env.group].reshape(-1)
            buf_logp[t], buf_val[t] = 0, 0
            buf_logp[t, idx], buf_val[t, idx] = logp, value
            topics, items = torch.full((N,), -1, device=device), torch.full((N,), -1, device=device)
            topics[idx], items[idx] = topic, item
            obs, rew, info = env.step(act, topics, items)
            buf_rew[t], buf_done[t], buf_cut[t], buf_ended[t] = rew, info["done"], info["cut"], info["ended"]
            returns = (cfg.gamma * returns + rew) * ~(info["done"] | info["cut"])
            if cfg.memory:
                h[:, info["done"] | info["cut"]] = 0
            alive = info["alive"]
            ended += int(info["ended"].sum())
        with torch.no_grad():
            next_v = torch.zeros(N, device=device)
            idx = alive.nonzero().squeeze(1)
            next_v[idx] = policy.act(to_bytes(obs).float() / 255, h[:, idx] if cfg.memory else None)[3]

        return_var = 0.95 * return_var + 0.05 * returns[alive].var().nan_to_num(1.0).item()
        old_scale, scale = scale, max(return_var, 1e-6) ** 0.5
        if cfg.popart:
            with torch.no_grad():
                out = policy.critic[-1]
                out.weight *= old_scale / scale
                out.bias *= old_scale / scale
            buf_val *= old_scale / scale
            next_v *= old_scale / scale
        adv = torch.zeros(S, N, device=device)
        last = torch.zeros(N, device=device)
        for t in reversed(range(S)):
            carry = (buf_alive[t] & ~buf_done[t]).float()
            following = next_v if t == S - 1 else buf_val[t + 1]
            following = torch.where(buf_cut[t], buf_val[t], following)  # a history that stops is not a death: its value goes on
            chain = carry * ~buf_cut[t]
            if cfg.civilisation:
                living = alive if t == S - 1 else buf_alive[t + 1]
                inherited, goes_on = team_value(next_v if t == S - 1 else buf_val[t + 1], living, buf_ended[t], env.W)
                following = torch.where(buf_done[t], inherited, following)
                carry = torch.where(buf_done[t] & goes_on, torch.ones_like(carry), carry)
            delta = buf_rew[t] / scale + cfg.gamma * following * carry - buf_val[t]
            last = (delta + cfg.gamma * cfg.gae_lambda * chain * last) * buf_alive[t]
            adv[t] = last
        ret = adv + buf_val

        index = buf_alive.reshape(-1).nonzero().squeeze(1)
        copy = torch.zeros(len(index), dtype=torch.bool, device=device)
        if cfg.imitate_share > 0:  # the groups that did best this rollout, by the reward each of their people got
            per_group = buf_rew.view(S, env.W, NUM_GROUPS, -1).amax(3).sum(0)  # every living member gets the same each step
            lived_in = buf_alive.view(S, env.W, NUM_GROUPS, -1).any(3).any(0)
            scores = per_group[lived_in]
            if len(scores):
                bar = scores.quantile(1 - cfg.imitate_share)
                best_groups = lived_in & (per_group >= bar)
                n = index % N
                copy = best_groups.view(-1)[(n // env.A) * NUM_GROUPS + (n % env.A) // GROUP_SIZE]  # a group is a block of slots
        flat_obs = _pack_obs(kept, len(index), D, obs_dev) if cfg.offload_obs else torch.cat(kept)  # in the same order as `index`
        flat_topic, flat_item, flat_topics, flat_items = torch.cat(kept_topic), torch.cat(kept_item), torch.cat(kept_topics), torch.cat(kept_items)
        kept, kept_topic, kept_item, kept_topics, kept_items = [], [], [], [], []
        batch = [x.reshape(-1)[index] for x in (buf_act, buf_logp, adv, ret)]
        count = len(index)
        if cfg.team_norm:
            sizes = buf_team.reshape(-1)[index].clamp(min=1).log2().floor().long()
            for size in sizes.unique():
                like = sizes == size
                batch[2][like] = (batch[2][like] - batch[2][like].mean()) / (batch[2][like].std().nan_to_num(1.0) + 1e-8)
        lived += count

        def minibatches():
            """Yields logits, features, value, action, old log-probability, advantage, return and row of living people."""
            if not cfg.memory:
                for chunk in torch.randperm(count, device=device).chunk(cfg.minibatches):
                    mb_obs = _gather_obs(flat_obs, chunk, device)
                    logits, _, value, _ = policy(mb_obs.float().unsqueeze(0) / 255, None)
                    yield (logits[0], policy.features[0], value[0], *(b[chunk] for b in batch), chunk)
                return
            runs = buf_alive.view(S // L, L, N).any(1).nonzero()
            parts = max(cfg.minibatches, len(runs) // cfg.max_sequences + 1)
            for chunk in torch.randperm(len(runs), device=device).chunk(parts):
                run, slot = runs[chunk].T
                times = run * L + torch.arange(L, device=device).unsqueeze(1)  # (L, B)
                living = buf_alive[times, slot]
                inputs = torch.zeros(L, len(slot), D, device=device)
                pos_rows = position[times, slot][living]
                inputs[living] = _gather_obs(flat_obs, pos_rows, device).float() / 255
                logits, value = policy.unroll(inputs, buf_h[run, slot].unsqueeze(0), buf_reset[times, slot])
                yield (logits[living], policy.features[living], value[living], *(b[times, slot][living] for b in (buf_act, buf_logp, adv, ret)), pos_rows)

        if cfg.memory:  # a new person in a slot starts with an empty state
            position = torch.zeros(S * N, dtype=torch.long, device=device)
            position[index] = torch.arange(count, device=device)
            position = position.view(S, N)
            buf_reset = torch.zeros_like(buf_alive)
            buf_reset[1:] = ~buf_alive[:-1] | buf_done[:-1] | buf_cut[:-1]
            buf_reset[::L] = False  # the stored state at the start of a run already says so
        for _ in range(cfg.epochs):
            for logits, features, value, act, old_logp, a, r, rows in minibatches():
                dist, _ = policy.distributions(logits, None)
                topic_d, item_d = choice_dists(policy, features, flat_topics[rows], flat_items[rows])
                extra_logp, extra_entropy = choice_terms(act, topic_d, item_d, flat_topic[rows], flat_item[rows])
                if not cfg.team_norm:
                    a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (dist.log_prob(act) + extra_logp - old_logp).exp()
                pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                loss = pg + cfg.value_coef * 0.5 * (value - r).pow(2).mean() - cfg.entropy_coef * (dist.entropy() + extra_entropy).mean()
                if cfg.imitate_share > 0:
                    loss = loss - cfg.imitate_coef * ((dist.log_prob(act) + extra_logp) * copy[rows]).mean()
                if cfg.aux_coef > 0:
                    aux_obs = _gather_obs(flat_obs, rows, device, cols=D - env.critic_columns)
                    aux_error = (policy.aux_head(features) - aux_obs.float() / 255).pow(2).sum(-1).mean()
                    loss = loss + cfg.aux_coef * aux_error
                opt.zero_grad()
                loss.backward()
                clip_gradients(policy, cfg.max_grad_norm)
                opt.step()
        del flat_obs, flat_topic, flat_item, flat_topics, flat_items, adv, ret, index
        torch.cuda.empty_cache()  # batches grow with the population, and on Windows a full card pages to RAM instead of failing

        era = highest_era(env).float()
        row = {"energy_era": env.energy_era().float().mean().item(), "update": update, "lived": lived, "alive": alive.float().sum().item() / env.W,
               "reward": buf_rew.sum().item() / max(count, 1), "era_mean": era.mean().item(), "era_max": era.max().item(),
               "ended": ended, "known": env.knows.any(1).float().sum(1).mean().item(),
               "sps": (lived - lived_before) / (time.time() - t_start), "world_steps": env.t, "return_scale": scale,
               "entropy": dist.entropy().mean().item(), "kl": (old_logp - dist.log_prob(act)).mean().item(),
               "value_error": (value - r).pow(2).mean().item(), "value_mean": buf_val[buf_alive].mean().item(),
               "actions": (torch.bincount(batch[0], minlength=env.ACTIONS).float() / count).tolist(),
               "copied": copy.float().mean().item(), "aux_error": aux_error.item() if cfg.aux_coef > 0 else 0.0,
               **env.labour_stats()}
        del batch, copy
        if cue_col is not None and policy.direct_head is not None:
            row["weights"] = {
                "direct_head.weight[16][-1]": float(policy.direct_head.weight[16, cue_col].item()),
                "direct_head.bias[16]": float(policy.direct_head.bias[16].item()),
            }
        history.append(row)
        if log is not None:
            log(row)
        if row["alive"] > peak:
            peak = row["alive"]
            best = {name: value.clone() for name, value in policy.state_dict().items()}
        low = low + 1 if row["alive"] < cfg.collapse * peak else 0
        if low >= cfg.collapse_patience:
            policy.load_state_dict(best)
            row["collapsed"] = True
            break
        if cfg.save_every and lived >= next_save:
            torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "lived": lived, "update": update,
                        "return_var": return_var, "peak": peak, "best": best}, f"{cfg.save_to}_{lived // 10**6}M.pt")
            next_save += cfg.save_every
    env.living_only = False
    return policy, history, env

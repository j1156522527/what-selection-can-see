"""
PPO for the four arms. Rollouts are exactly one episode long (the world's horizon), so
every rollout starts from a fresh episode and a zero recurrent state, and recurrent arms
are trained with full-episode BPTT through cuDNN.
"""

import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .agent import ARMS, Policy
from .env import NUM_CHANNELS, NUM_MOVES, CueMaze, ForagingWorld, LifeWorld, make_law_world


@dataclass
class PPOConfig:
    arm: str = "gru_marks"
    size: int = 16
    horizon: int = 0  # 0 -> size * size // 2 // num_agents (same agent-steps per world)
    num_envs: int = 4096  # agents per rollout; worlds = num_envs // num_agents
    num_agents: int = 1
    shared_marks: bool = True
    same_start: bool = False
    team_reward: bool = False  # every agent gets the team's mean reward, not its own
    task: str = "foraging"  # or "maze", where `size` is the corridor length, or "lawful"
    lawfulness: float = 1.0  # only for task "lawful"
    law: str = "river"  # only for task "lawful": river, season or herd
    critic_hidden: int = 0  # 0 shares the actor's layers; otherwise a separate critic of this width
    view_radius: int = 2  # only for task "lawful"
    laws: tuple = ("fish", "farm")  # only for task "life"
    total_steps: int = 20_000_000
    hidden: int = 128
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 32
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 0

    def __post_init__(self):
        if self.horizon == 0:
            self.horizon = (2 * self.size + 8 if self.task == "maze"
                            else self.size * self.size // 2 // self.num_agents)


def make_policy(arm: str, view_radius: int = 2, hidden: int = 128, channels: int = NUM_CHANNELS,
                critic_hidden: int = 0, actions: int = NUM_MOVES) -> Policy:
    k = 2 * view_radius + 1
    spec = dict(ARMS[arm])
    spec.pop("auto", None)
    hidden = spec.pop("hidden", hidden)
    return Policy(channels * k * k, actions, hidden=hidden, critic_hidden=critic_hidden, **spec)


def train(cfg: PPOConfig, device: torch.device, log: Optional[Callable[[Dict], None]] = None,
          inherit: Optional[Dict] = None, keep: float = 1.0):
    """`inherit` is a parent's state_dict; each weight is copied with probability `keep`, the rest stay fresh."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    writes = ARMS[cfg.arm]["writes"]
    auto = ARMS[cfg.arm].get("auto", False)
    if cfg.task == "maze":
        env = CueMaze(cfg.num_envs, cfg.size, cfg.horizon, marks_enabled=writes or auto,
                      auto_marks=auto, device=device, seed=cfg.seed)
    elif cfg.task == "life":
        env = LifeWorld(cfg.num_envs, cfg.size, cfg.horizon, cfg.laws, marks_enabled=writes, device=device,
                        seed=cfg.seed, view_radius=cfg.view_radius)
    elif cfg.task == "lawful":
        env = make_law_world(cfg.law, cfg.num_envs, cfg.size, cfg.horizon, cfg.lawfulness, marks_enabled=writes,
                             device=device, seed=cfg.seed, view_radius=cfg.view_radius)
    else:
        env = ForagingWorld(
            cfg.num_envs // cfg.num_agents, cfg.size, cfg.horizon, marks_enabled=writes or auto,
            auto_marks=auto, num_agents=cfg.num_agents, shared_marks=cfg.shared_marks, same_start=cfg.same_start,
            device=device, seed=cfg.seed,
        )
    policy = make_policy(cfg.arm, env.r, cfg.hidden, env.observe().shape[1], cfg.critic_hidden,
                         getattr(env, "ACTIONS", NUM_MOVES)).to(device)
    if inherit is not None:
        for name, weights in policy.state_dict().items():
            mask = torch.rand(weights.shape, device=device) < keep
            weights.copy_(torch.where(mask, inherit[name].to(device), weights))
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    S, E = cfg.horizon, env.N  # E counts agents: each agent's episode is one PPO sequence
    num_updates = max(1, cfg.total_steps // (S * E))
    obs = env.observe()
    history: List[Dict] = []
    t_start = time.time()

    for update in range(1, num_updates + 1):
        frac = 1.0 - (update - 1) / num_updates
        for g in opt.param_groups:
            g["lr"] = cfg.lr * frac

        # ---------------- rollout: exactly one episode
        assert env.t == 0
        buf_obs = torch.zeros(S, E, *obs.shape[1:], device=device)
        buf_move = torch.zeros(S, E, dtype=torch.long, device=device)
        buf_write = torch.zeros(S, E, dtype=torch.long, device=device)
        buf_logp = torch.zeros(S, E, device=device)
        buf_val = torch.zeros(S, E, device=device)
        buf_rew = torch.zeros(S, E, device=device)
        h = policy.initial_state(E, device)
        for t in range(S):
            move, write, logp, value, h = policy.act(obs, h)
            buf_obs[t], buf_move[t], buf_write[t], buf_logp[t], buf_val[t] = obs, move, write, logp, value
            obs, rew, done, info = env.step(move, write)
            if cfg.team_reward:
                rew = rew.view(-1, cfg.num_agents).mean(1).repeat_interleave(cfg.num_agents)
            buf_rew[t] = rew
        assert done

        # ---------------- GAE (episode ends at the last step: bootstrap value 0)
        adv = torch.zeros_like(buf_rew)
        last = torch.zeros(E, device=device)
        for t in reversed(range(S)):
            next_v = buf_val[t + 1] if t + 1 < S else torch.zeros(E, device=device)
            delta = buf_rew[t] + cfg.gamma * next_v - buf_val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * last
            adv[t] = last
        ret = adv + buf_val

        # ---------------- PPO epochs over env-minibatches of whole episodes
        mb_size = E // cfg.minibatches
        stats = []
        for _ in range(cfg.epochs):
            perm = torch.randperm(E, device=device)
            for i in range(cfg.minibatches):
                idx = perm[i * mb_size:(i + 1) * mb_size]
                h0 = policy.initial_state(len(idx), device)
                move_logits, write_logits, value, _ = policy(buf_obs[:, idx], h0)
                move_d, write_d = policy.distributions(move_logits, write_logits)
                logp = move_d.log_prob(buf_move[:, idx])
                entropy = move_d.entropy()
                if write_d is not None:
                    logp = logp + write_d.log_prob(buf_write[:, idx])
                    entropy = entropy + write_d.entropy()

                a = adv[:, idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - buf_logp[:, idx]).exp()
                pg_loss = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
                v_loss = 0.5 * (value - ret[:, idx]).pow(2).mean()
                ent = entropy.mean()
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                opt.step()
                stats.append([pg_loss.item(), v_loss.item(), ent.item()])

        pg, vl, en = np.mean(stats, axis=0)
        row = {
            "update": update,
            "env_steps": update * S * E,
            "items_frac": info["items_frac"].mean().item(),
            "coverage": info["coverage"].mean().item(),
            "mark_frac": info["mark_frac"].mean().item(),
            "pg_loss": float(pg),
            "v_loss": float(vl),
            "entropy": float(en),
            "sps": update * S * E / (time.time() - t_start),
        }
        history.append(row)
        if log is not None:
            log(row)

    return policy, history, asdict(cfg)

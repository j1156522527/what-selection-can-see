"""
Evaluate every trained run on held-out worlds, plus the two reference policies.

For each run (runs/<arm>_L<size>_s<seed>/policy.pt):
  - `normal`       : on map sizes 12, 16, 24, 32 (horizon L*L/2)
  - `marks_hidden` : marks arms only; the mark channel is zeroed in the observation,
                     so the agent can still write but can no longer read its marks

Held-out worlds use env seeds >= 10_000, never seen in training (training uses the run seed).

    python experiments/evaluate.py                                          -> results/eval_main.json
    python experiments/evaluate.py --pattern "gru_big_marks_*" --out results/eval_bigmarks.json
"""

import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tensorworld.agent import ARMS
from tensorworld.env import ForagingWorld
from tensorworld.ppo import make_policy
from tensorworld.references import FrontierExplorer, RandomWalk

EVAL_SIZES = [12, 16, 24, 32]
EPISODES = 2048
BATCH = 1024
EVAL_SEED = 10_000


def horizon(size: int) -> int:
    return size * size // 2


@torch.no_grad()
def rollout(act, size, marks_enabled, device, on_reset=None, auto=False):
    """Runs EPISODES episodes; `act(obs, h) -> move, write, h`. Returns mean stats."""
    env = ForagingWorld(BATCH, size, horizon(size), marks_enabled=marks_enabled or auto,
                        auto_marks=auto, device=device, seed=EVAL_SEED + size)
    sums = {"items_frac": 0.0, "coverage": 0.0, "mark_frac": 0.0}
    for _ in range(EPISODES // BATCH):
        obs, h = env.observe(), None
        if on_reset:
            h = on_reset(env)
        for _ in range(env.T):
            move, write, h = act(obs, h)
            obs, _, done, info = env.step(move, write)
        for k in sums:
            sums[k] += info[k].mean().item() / (EPISODES // BATCH)
    return sums


def eval_policy(policy, arm, size, hide_marks, device):
    def act(obs, h):
        if hide_marks:
            obs = obs.clone()
            obs[:, 2] = 0
        move, write, _, _, h = policy.act(obs, h)
        return move, write, h

    return rollout(act, size, ARMS[arm]["writes"], device,
                   on_reset=lambda env: policy.initial_state(env.E, device),
                   auto=ARMS[arm].get("auto", False))


def eval_reference(cls, size, device):
    state = {}

    def on_reset(env):
        state["pol"] = cls(env)

    def act(obs, h):
        move, write = state["pol"].act(obs)
        return move, write, h

    return rollout(act, size, False, device, on_reset)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/eval_main.json")
    p.add_argument("--pattern", default="*", help="glob over run directory names")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    for size in EVAL_SIZES:
        for name, cls in (("random_walk", RandomWalk), ("frontier_oracle", FrontierExplorer)):
            r = eval_reference(cls, size, device)
            rows.append({"arm": name, "train_size": None, "seed": None,
                         "eval_size": size, "condition": "reference", **r})
            print(f"{name:16s} L{size:<3d} items {r['items_frac']:.3f}", flush=True)

    for path in sorted(glob.glob(os.path.join(args.runs, args.pattern, "policy.pt"))):
        run = os.path.dirname(path)
        cfg = json.load(open(os.path.join(run, "config.json")))
        arm = cfg["arm"]
        policy = make_policy(arm, hidden=cfg["hidden"]).to(device)
        policy.load_state_dict(torch.load(path, map_location=device))
        policy.eval()
        reads = ARMS[arm]["writes"] or ARMS[arm].get("auto", False)
        conditions = ["normal"] + (["marks_hidden"] if reads else [])
        for size in EVAL_SIZES:
            for cond in conditions:
                r = eval_policy(policy, arm, size, cond == "marks_hidden", device)
                rows.append({"arm": arm, "train_size": cfg["size"], "seed": cfg["seed"],
                             "eval_size": size, "condition": cond, **r})
                print(f"{os.path.basename(run):20s} L{size:<3d} {cond:13s} items {r['items_frac']:.3f} "
                      f"cover {r['coverage']:.3f} marks {r['mark_frac']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

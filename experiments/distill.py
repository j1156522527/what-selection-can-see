"""
Distill a trained memoryless policy into a decision tree: how many rules does it take?

A feed-forward policy is a function from the 5x5 window to action probabilities, so it
can be rewritten as "if these cells look like this, act like that". Each leaf of the tree
is one rule and stores action probabilities. They stay stochastic because a deterministic
memoryless policy gets stuck in loops.

Trees are fitted with DAgger: the first dataset comes from the teacher, later ones from
the tree itself, always labelled with the teacher's probabilities, because a tree that
makes a mistake reaches states the teacher never visited. Of all iterations, the tree
that scores best on validation worlds is kept. Training worlds use seeds in the 1000s,
validation worlds in the 5000s, and evaluation the same held-out worlds (>= 10 000) as
evaluate.py.

With --symmetric there is one set of rules for all four directions. The window is turned
so that a candidate direction points up, the tree scores "how good is going this way", and
the four scores become the move probabilities. A plain tree has to state "item to the
north: go north" once per direction; this one states it once. The direction itself stays
available as an input, so rules can still depend on the compass where the teacher does.

    python experiments/distill.py --teacher runs_long/mlp_marks_L24_s0
    python experiments/distill.py --teacher runs_long/mlp_marks_L24_s0 --symmetric --out results/distill_sym --trees runs_distill_sym

Writes results/distill/<teacher>.json and runs_distill/<teacher>/tree_<leaves>.pt.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluate import eval_policy, horizon, rollout
from tensorworld.agent import ARMS
from tensorworld.env import NUM_MOVES, ForagingWorld
from tensorworld.ppo import make_policy

LEAVES = [4, 16, 64, 256, 1024, 4096, 16384]
EVAL_SIZES = [12, 16, 24, 32, 48]  # teachers were trained on 24 x 24
DAGGER_ITERS = 5
WORLDS = 1024
VAL_WORLDS = 256
TURNS = {0: 0, 1: 2, 2: 3, 3: 1}  # move index (N, S, W, E) -> quarter turns bringing it to the top


class TreePolicy:
    """A fitted tree evaluated on the GPU. Every feature is binary: 0 goes left, 1 right."""

    def __init__(self, feature, left, right, value):
        self.feature, self.left, self.right, self.value = feature, left, right, value

    @classmethod
    def from_sklearn(cls, tree, device):
        t = tree.tree_
        return cls(*(torch.as_tensor(a.astype(np.int64), device=device)
                     for a in (t.feature, t.children_left, t.children_right)),
                   torch.as_tensor(t.value[:, :, 0], dtype=torch.float32, device=device))

    def state_dict(self):
        return {k: getattr(self, k).cpu() for k in ("feature", "left", "right", "value")}

    @staticmethod
    def features(obs):
        return obs.flatten(1).bool()

    @staticmethod
    def targets(label):
        return label

    def probs(self, obs):
        return self.leaf_values(self.features(obs))

    def leaf_values(self, x):
        a = torch.arange(len(x), device=x.device)
        node = torch.zeros(len(x), dtype=torch.long, device=x.device)
        while True:
            f = self.feature[node]
            inner = f >= 0
            if not inner.any():
                return self.value[node]
            right = x[a, f.clamp(min=0)]
            node = torch.where(inner, torch.where(right, self.right[node], self.left[node]), node)


class SymmetricTreePolicy(TreePolicy):
    """One tree for all directions: scores (go this way[, write]) on the turned window."""

    @staticmethod
    def features(obs):
        B = len(obs)
        turned = []
        for d, k in TURNS.items():
            window = torch.rot90(obs, k, dims=(2, 3)).flatten(1).bool()
            one_hot = torch.zeros(B, NUM_MOVES, dtype=torch.bool, device=obs.device)
            one_hot[:, d] = True
            turned.append(torch.cat([window, one_hot], 1))
        return torch.cat(turned)  # (4 B, 79), direction first

    @staticmethod
    def targets(label):
        go = label[:, :NUM_MOVES].T.reshape(-1, 1)
        if label.shape[1] == NUM_MOVES:
            return go
        return torch.cat([go, label[:, NUM_MOVES + 1:].repeat(NUM_MOVES, 1)], 1)

    def probs(self, obs):
        v = self.leaf_values(self.features(obs)).view(NUM_MOVES, len(obs), -1)
        move = v[:, :, 0].T
        move = move / move.sum(1, keepdim=True).clamp(min=1e-6)
        if v.shape[2] == 1:
            return move
        write = v[:, :, 1].mean(0, keepdim=True).T
        return torch.cat([move, 1 - write, write], 1)


def sample(probs):
    """probs: (B, 4) or (B, 6) move and write probabilities."""
    move = torch.multinomial(probs[:, :4].clamp(min=1e-6), 1)[:, 0]
    if probs.shape[1] == 4:
        return move, torch.zeros_like(move)
    return move, torch.multinomial(probs[:, 4:].clamp(min=1e-6), 1)[:, 0]


@torch.no_grad()
def teacher_probs(policy, obs):
    move_logits, write_logits, _, _ = policy(obs.unsqueeze(0), None)
    probs = [move_logits[0].softmax(-1)]
    if write_logits is not None:
        probs.append(write_logits[0].softmax(-1))
    return torch.cat(probs, 1)


@torch.no_grad()
def collect(cls, teacher, tree, size, marks, device, seed, worlds):
    """One batch of episodes driven by `tree` (by the teacher if None), teacher-labelled."""
    env = ForagingWorld(worlds, size, horizon(size), marks_enabled=marks, device=device, seed=seed)
    xs, ys = [], []
    obs = env.observe()
    for _ in range(env.T):
        label = teacher_probs(teacher, obs)
        xs.append(cls.features(obs).cpu().numpy())
        ys.append(cls.targets(label).cpu().numpy())
        move, write = sample(label if tree is None else tree.probs(obs))
        obs, _, _, _ = env.step(move, write)
    return np.concatenate(xs), np.concatenate(ys)


@torch.no_grad()
def validate(tree, size, marks, device, seed):
    env = ForagingWorld(VAL_WORLDS, size, horizon(size), marks_enabled=marks, device=device, seed=seed)
    obs = env.observe()
    for _ in range(env.T):
        move, write = sample(tree.probs(obs))
        obs, _, _, info = env.step(move, write)
    return info["items_frac"].mean().item()


def fit_tree(cls, teacher, leaves, size, marks, device, seed):
    X, Y, best, best_score = [], [], None, -1.0
    tree = None
    worlds = WORLDS // 2 if cls is SymmetricTreePolicy else WORLDS  # every state gives 4 rows
    for i in range(DAGGER_ITERS):
        x, y = collect(cls, teacher, tree, size, marks, device, 1000 + 100 * seed + i, worlds)
        X.append(x)
        Y.append(y)
        fit = DecisionTreeRegressor(max_leaf_nodes=leaves, min_samples_leaf=5, random_state=seed)
        fit.fit(np.concatenate(X), np.concatenate(Y))
        tree = cls.from_sklearn(fit, device)
        score = validate(tree, size, marks, device, 5000 + seed)
        if score > best_score:
            best, best_score = tree, score
    return best, best_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True, help="run directory of a feed-forward arm")
    p.add_argument("--leaves", type=int, nargs="+", default=LEAVES)
    p.add_argument("--out", default="results/distill")
    p.add_argument("--trees", default="runs_distill")
    p.add_argument("--symmetric", action="store_true", help="one rule set for all four directions")
    args = p.parse_args()
    cls = SymmetricTreePolicy if args.symmetric else TreePolicy
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    name = os.path.basename(args.teacher.rstrip("/\\"))
    cfg = json.load(open(os.path.join(args.teacher, "config.json")))
    arm, size, seed = cfg["arm"], cfg["size"], cfg["seed"]
    assert not ARMS[arm]["recurrent"], "only memoryless policies are functions of the window"
    marks = ARMS[arm]["writes"]
    teacher = make_policy(arm, hidden=cfg["hidden"]).to(device)
    teacher.load_state_dict(torch.load(os.path.join(args.teacher, "policy.pt"), map_location=device))
    teacher.eval()

    def row(leaves, eval_size, r):
        return {"arm": arm, "seed": seed, "train_size": size, "leaves": leaves, "eval_size": eval_size,
                "symmetric": args.symmetric, "num_params": cfg["num_params"], **r}

    rows = []
    for s in EVAL_SIZES:
        r = eval_policy(teacher, arm, s, False, device)
        rows.append(row(0, s, r))  # leaves = 0 marks the teacher itself
        print(f"{name} teacher        L{s:<3d} items {r['items_frac']:.3f}", flush=True)

    tree_dir = os.path.join(args.trees, name)
    os.makedirs(tree_dir, exist_ok=True)
    for leaves in args.leaves:
        t0 = time.time()
        tree, val = fit_tree(cls, teacher, leaves, size, marks, device, seed)
        torch.save(tree.state_dict(), os.path.join(tree_dir, f"tree_{leaves}.pt"))

        def act(obs, h):
            return (*sample(tree.probs(obs)), h)

        for s in EVAL_SIZES:
            r = rollout(act, s, marks, device)
            rows.append(row(leaves, s, r))
            print(f"{name} {leaves:6d} rules  L{s:<3d} items {r['items_frac']:.3f} "
                  f"cover {r['coverage']:.3f} marks {r['mark_frac']:.3f}", flush=True)
        print(f"{name} {leaves:6d} rules  val {val:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{name}.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

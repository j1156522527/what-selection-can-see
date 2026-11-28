"""
How far can evolution move the chosen numbers when no member is better than any other? The same step as
tensorworld/evolution.py (antithetic pairs, centred ranks, Adam), but each member's fitness is a random number, so
any movement is drift. Used to read the -0.9 of "starving -> give" (null-drift calibration).

    python experiments/drift_baseline.py [--numbers 3] [--population 64] [--sigma 0.5] [--lr 0.1] [--generations 40] [--runs 1000]
"""
import sys

import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld.evolution import centred_ranks


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


n, P, sigma, lr = option("--numbers", 3), option("--population", 64), option("--sigma", 0.5), option("--lr", 0.1)
generations, runs = option("--generations", 40), option("--runs", 1000)
half = P // 2
gen = torch.Generator().manual_seed(0)
finals = torch.zeros(runs, n)
for run in range(runs):
    theta = torch.zeros(n, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=lr)
    for g in range(generations):
        eps = torch.randn(half, n, generator=gen)
        fitness = torch.rand(P, generator=gen)  # no member is better: pure chance
        u = centred_ranks(fitness)
        grad = (u[:half] - u[half:]) @ eps / (P * sigma)
        opt.zero_grad()
        theta.grad = -grad
        opt.step()
    finals[run] = theta.detach()

v = finals.flatten()
q = torch.quantile(v, torch.tensor([0.025, 0.5, 0.975]))
print(f"{runs} runs x {n} numbers, {generations} generations, population {P}, sigma {sigma}, lr {lr}")
print(f"final value: median {q[1]:.3f}, 95% range {q[0]:.3f} to {q[2]:.3f}, mean |value| {v.abs().mean():.3f}, max |value| {v.abs().max():.3f}")
for t in (0.5, 0.9, 1.0, 1.5):
    print(f"  share at or below -{t}: {(v <= -t).float().mean():.3%}   |value| >= {t}: {(v.abs() >= t).float().mean():.3%}")
pairs = finals[: runs // 2 * 2, 0].view(-1, 2)
print(f"two independent runs both at or below -0.9: {((pairs <= -0.9).all(1)).float().mean():.3%}")

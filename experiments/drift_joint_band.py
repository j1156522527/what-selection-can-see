"""
Zero-signal band for the net cue log-odds increment w + delta_b (paper §4.3 and Figure 3a).

The same drift simulation as drift_baseline.py (antithetic pairs, centred ranks, Adam, every member's
fitness a random number), with the two evolved numbers (w_cue, b_16) added together at the end.

The paper quotes the band [-1.98, +1.93] from a 5,000-run simulation whose seed and output were not saved.
This script, with its fixed seed, gives [-1.958, +1.999]; every 25-, 50- and 100-year value in Table 5 falls
on the same side of either band (the closest is s3 at 50 years, +2.010).

    python experiments/drift_joint_band.py [--runs 5000] [--population 64] [--sigma 0.5] [--lr 0.1] [--generations 40]
"""
import sys

import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld.evolution import centred_ranks


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


n = 2  # w_cue and b_16
P, sigma, lr = option("--population", 64), option("--sigma", 0.5), option("--lr", 0.1)
generations, runs = option("--generations", 40), option("--runs", 5000)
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

net = finals.sum(1)
q = torch.quantile(net, torch.tensor([0.025, 0.5, 0.975]))
print(f"{runs} runs x (w_cue, b_16), {generations} generations, population {P}, sigma {sigma}, lr {lr}, seed 0")
print(f"w + delta_b: median {q[1]:.3f}, 95% null band [{q[0]:.3f}, {q[2]:.3f}]")
for t in (2.487, 2.536):  # the two smallest 100-year values in Table 5
    print(f"  share at or above {t}: {(net >= t).float().mean():.3%}")

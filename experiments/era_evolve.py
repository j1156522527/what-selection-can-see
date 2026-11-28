"""Evolve the instinct stage (tensorworld/evolution.py). The policy is written to results/era_diag/<out>.pt after each
generation, and can be tested with era_diagnose.py --evaluate and why_hungry.py --instinct, or carried on with --start-from.

    python experiments/era_evolve.py --generations 100 --out world3_evolved
"""
import json
import sys

import torch

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld.evolution import EvolveConfig, evolve
from tensorworld.heritable import checkpoint_path, out_dir_path


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


out = option("--out", "world3_evolved")
save_dir = out_dir_path()
device = torch.device(option("--device", "cuda"))
start_arg = option("--start-from", EvolveConfig.start_from)
resume_arg = option("--resume", EvolveConfig.resume)
cue_evolve_arg = option("--cue-evolve", "")
cfg = EvolveConfig(copies=option("--copies", EvolveConfig.copies), population=option("--population", EvolveConfig.population),
                   sigma=option("--sigma", EvolveConfig.sigma), lr=option("--lr", EvolveConfig.lr),
                   weight_decay=option("--weight-decay", EvolveConfig.weight_decay), years=option("--years", EvolveConfig.years),
                   generations=option("--generations", EvolveConfig.generations), seed=option("--seed", EvolveConfig.seed),
                   save_to=f"{save_dir}/{out}", resume=checkpoint_path(resume_arg) if resume_arg else "",
                   start_from=checkpoint_path(start_arg) if start_arg else "", direct="--direct" in sys.argv, cue="--cue" in sys.argv, fake_cue="--fake-cue" in sys.argv, split_cues="--split-cues" in sys.argv, distractors=option("--distractors", 0), plant="--plant" in sys.argv, starving="--starving" in sys.argv, chunk=option("--chunk", EvolveConfig.chunk),
                   evolve=tuple(option("--evolve", ",".join(EvolveConfig.evolve)).split(",")),
                   cue_evolve=tuple(p for p in cue_evolve_arg.split(",") if p),
                   cue_sigma=option("--cue-sigma", EvolveConfig.cue_sigma),
                   cue_lr=option("--cue-lr", EvolveConfig.cue_lr))
print("evolving", cfg, flush=True)
rows = open(f"{save_dir}/{out}.jsonl", "a" if cfg.resume else "w", encoding="utf-8")


def show(row):
    peak = torch.cuda.max_memory_reserved() / 2 ** 30 if device.type == "cuda" else 0.0
    print(f"  generation {row['generation']:4d} centre {row['centre']:.3f} mean {row['mean']:.3f} best {row['best']:.3f} "
          f"people {row['people']:6.1f} worlds alive {row['worlds_alive']:.0%} {row['seconds']:.0f}s peak {peak:.1f}GB", flush=True)
    rows.write(json.dumps(row) + "\n")
    rows.flush()


evolve(cfg, device, show)

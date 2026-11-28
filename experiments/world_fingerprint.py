"""
A fingerprint of the world after some steps, to check that a change meant only to make the code faster leaves
what happens bit for bit the same. A saved policy acts for everyone; deterministic algorithms are on. Run it
before and after the change and compare the two lines.

    python experiments/world_fingerprint.py t4_instinct_s1_direct_y100 [--steps 300] [--copies 2] [--all-actions] [--device cuda]
"""
import hashlib
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

sys.path.insert(0, ".")
from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig, decide
from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, EraWorld
from tensorworld.techtree import TECHS


def option(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a in ("--steps", "--copies", "--device")}
label = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values][0]
steps, copies, device = option("--steps", 300), option("--copies", 2), torch.device(option("--device", "cuda"))
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
cfg = EraConfig()
env = EraWorld(list(maps.MAPS), copies, device=device, seed=3)
env.living_only = True
state = torch.load(f"results/era_diag/{label}.pt", map_location=device)
policy = Policy(env.observe().shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
                window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, **heads_of(state)).to(device)
policy.load_state_dict(state)
if "--all-actions" not in sys.argv:
    policy.allowed = torch.zeros(env.ACTIONS, dtype=torch.bool, device=device)
    policy.allowed[list(INSTINCT_ACTIONS)] = True
    policy.allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)
obs = env.observe()
with torch.no_grad():
    for _ in range(steps):
        w, slot = env.alive.nonzero(as_tuple=True)
        move, topic, item, *_ = decide(policy, env, obs, None)
        act = torch.zeros(env.N, dtype=torch.long, device=device)
        tp, it = torch.full((env.N,), -1, device=device), torch.full((env.N,), -1, device=device)
        idx = w * env.A + slot
        act[idx], tp[idx], it[idx] = move, topic, item
        obs, _, _ = env.step(act, tp, it)
digest = hashlib.sha256()
for name in sorted(vars(env)):
    value = getattr(env, name)
    if torch.is_tensor(value):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
print(f"{label} {steps} steps: living {int(env.alive.sum())}, fingerprint {digest.hexdigest()[:24]}")

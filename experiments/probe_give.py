"""
Can a trained network tell, from what it computes, that a person carrying food has a hungry child of their group
on or next to their cell? The network acts in the world as trained; grown people carrying food are kept, half with
such a child near and half without. A logistic regression is fit on each layer's output with the network fixed, on
half of the worlds, and its balanced accuracy is measured on the other half. A small two-layer network on the raw
observation is the ceiling. If the layer the move head reads tells the two apart about as well as the ceiling,
the information is there and only the search fails; if it is lost on the way, the layers drop it.

    python experiments/probe_give.py world3_instinct world3_instinct_core_evolved copy_forager random
    python experiments/probe_give.py t4_instinct_s2 random_s2   # the first network acts; random_s2 is untrained, seed 2
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from tensorworld import maps
from tensorworld.agent import Policy, heads_of
from tensorworld.heritable import checkpoint_path
from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig, decide
from tensorworld.eraworld import ADULT, NUM_CELL_CHANNELS, NUM_ITEMS, EraWorld
from tensorworld.techtree import TECHS

device = torch.device("cuda")
STEPS, KEEP = 2000, 60000  # steps to run; at most this many of each class
labels = [a for a in sys.argv[1:] if not a.startswith("--")]
cfg = EraConfig()
env = EraWorld(list(maps.MAPS), 4, device=device, seed=7)
env.living_only = True


def network(label):
    """A saved network, or an untrained one: "random" as drawn so far, "random_s3" drawn from seed 3."""
    if label.startswith("random_s"):
        torch.manual_seed(int(label[len("random_s"):]))
    state = {} if label.startswith("random") else torch.load(checkpoint_path(label), map_location=device)
    policy = Policy(env.observe().shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=cfg.hidden, critic_hidden=cfg.critic_hidden,
                    window=(env.k, NUM_CELL_CHANNELS), topics=len(TECHS), items=NUM_ITEMS, **heads_of(state)).to(device)
    if state:
        policy.load_state_dict(state)
    policy.allowed = torch.zeros(env.ACTIONS, dtype=torch.bool, device=device)
    policy.allowed[list(INSTINCT_ACTIONS)] = True
    policy.allowed_topics = torch.tensor([t.name in INSTINCT_TECHS for t in TECHS], device=device)
    return policy.eval()


# what the trained policy sees as it lives, for grown people carrying food
actor = network(labels[0])
torch.manual_seed(3)
seen, near, world = [], [], []
obs = env.observe()
with torch.no_grad():
    for t in range(STEPS):
        w, slot = env.alive.nonzero(as_tuple=True)
        keep = (env.age[w, slot] >= ADULT) & (env.pack[w, slot].sum(1) > 0)
        seen.append(obs[keep].half())
        near.append(env.child_in_need()[w, slot][keep])
        world.append(w[keep])
        move, topic, item, *_ = decide(actor, env, obs, None)
        act = torch.zeros(env.N, dtype=torch.long, device=device)
        tp, it = torch.full((env.N,), -1, device=device), torch.full((env.N,), -1, device=device)
        idx = w * env.A + slot
        act[idx], tp[idx], it[idx] = move, topic, item
        obs, _, _ = env.step(act, tp, it)
seen, near, world = torch.cat(seen), torch.cat(near), torch.cat(world)
pos, neg = near.nonzero()[:, 0], (~near).nonzero()[:, 0]
n = min(len(pos), len(neg), KEEP)
pick = torch.cat([pos[torch.randperm(len(pos), device=device)[:n]], neg[torch.randperm(len(neg), device=device)[:n]]])
seen, near, world = seen[pick].float(), near[pick].float(), world[pick]
train = world % 2 == 0
print(f"grown people carrying food: {len(pos) + len(neg)} person-steps, hungry child near {len(pos) / (len(pos) + len(neg)):.1%}; "
      f"kept {n} of each, {int(train.sum())} to learn from, {int((~train).sum())} to test", flush=True)


def balanced(guess, truth):
    return 0.5 * ((guess[truth > 0] > 0).float().mean() + (guess[truth == 0] <= 0).float().mean()).item()


def fit(x, hidden=0, epochs=60):
    """Fit on the worlds of one half and return the balanced accuracy on the other half."""
    mean, std = x[train].mean(0), x[train].std(0) + 1e-4
    x = (x - mean) / std
    model = (nn.Linear(x.shape[1], 1) if not hidden else
             nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xs, ys = x[train], near[train]
    for epoch in range(epochs):
        for chunk in torch.randperm(len(xs), device=device).split(2048):
            loss = nn.functional.binary_cross_entropy_with_logits(model(xs[chunk])[:, 0], ys[chunk])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return balanced(model(x[~train])[:, 0], near[~train]), balanced(model(xs)[:, 0], ys)


def layers(policy, x):
    """The output of each layer the actor computes, in order."""
    enc = policy.encoder
    grid = x[:, :enc.cells].view(-1, enc.k, enc.k, enc.channels).permute(0, 3, 1, 2)
    see = enc.see(grid).flatten(1)
    mixed = enc.mix(torch.cat([see, enc.own(x[:, enc.cells:])], dim=1))
    wide = policy.core[1](policy.core[0](mixed))
    return {"convolution": see, "encoder": mixed, "core.0": wide, "core (move head reads)": policy.core(mixed)}


test, learned = fit(seen, hidden=256)
print(f"ceiling, two-layer network on the raw observation: test {test:.1%} (learned {learned:.1%})", flush=True)
test, learned = fit(seen)
print(f"linear on the raw observation: test {test:.1%} (learned {learned:.1%})", flush=True)
for label in labels:
    policy = network(label)
    with torch.no_grad():
        out = [layers(policy, chunk) for chunk in seen.split(8192)]
    for name in out[0]:
        test, learned = fit(torch.cat([o[name] for o in out]))
        print(f"  {label:30s} {name:24s} test {test:.1%} (learned {learned:.1%})", flush=True)

import sys
sys.path.insert(0, ".")
import torch
from tensorworld import maps
from tensorworld.eraworld import ADULT, BIRTH_GAP, LIFE_YEARS, YEAR, EraWorld

def forager_act(env, gen):
    W, A = env.W, env.A
    w, slot = env.alive.nonzero(as_tuple=True)
    act = torch.randint(0, 4, (env.N,), generator=gen)
    y, x = env.pos[w, slot, 0], env.pos[w, slot, 1]
    ys, xs = y.view(-1, 1, 1) + env.win_dy, x.view(-1, 1, 1) + env.win_dx
    plant = env.wild[w.view(-1, 1, 1), ys, xs] > 0
    dy, dx = env.win_dy.expand_as(plant), env.win_dx.expand_as(plant)
    cost = (dy.abs() + dx.abs()).float() + 100 * (~plant).float() + torch.rand(plant.shape, generator=gen) * 0.5
    best = cost.flatten(1).argmin(1)
    ty, tx = dy.flatten(1).gather(1, best[:, None])[:, 0], dx.flatten(1).gather(1, best[:, None])[:, 0]
    seen = plant.flatten(1).any(1)
    go = torch.where(ty != 0, torch.where(ty < 0, 0, 1), torch.where(tx < 0, 2, 3))
    choice = torch.where(seen & (ty == 0) & (tx == 0), torch.full_like(go, 4), go)
    choice = torch.where(seen, choice, torch.randint(0, 4, choice.shape, generator=gen))
    hungry = env.body[w, slot].min(1).values < 0.6
    packed = env.pack[w, slot].sum(1) > 0
    choice = torch.where(hungry & packed, torch.full_like(choice, 8), choice)
    choice = torch.where(env.can_have_child()[w, slot] & (env.body[w, slot].min(1).values > 0.75), torch.full_like(choice, 10), choice)
    choice = torch.where(~hungry & packed & env.child_in_need()[w, slot], torch.full_like(choice, 16), choice)
    act[w * A + slot] = choice
    return act

for life in (22, 30, 45, 60, 80):
    env = EraWorld(list(maps.MAPS)[:4], 2, seed=0, lifespan=life)
    gen = torch.Generator().manual_seed(0)
    depth = torch.zeros(env.W, env.A)
    births, ages_sum = 0, 0.0
    for t in range(100 * YEAR):
        age_before = env.age.clone()
        act = forager_act(env, gen)
        env.step(act)
        if env.births is not None:
            bw, bc, bp = env.births
            depth[bw, bc] = depth[bw, bp] + 1
            births += len(bw)
            ages_sum += float((age_before[bw, bp] / YEAR).sum())
        fresh = env.born == env.t
        if fresh.any():
            depth[fresh] = 0
    mg = depth[env.alive].mean().item() if env.alive.any() else 0.0
    print(f"life={life:2d}y | 100y mean_gen={mg:.2f} | births={births} | mean_parent_age={ages_sum/max(births,1):.1f}y | alive={env.alive.sum().item()/env.W:.1f}")

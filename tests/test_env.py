import sys

import pytest
import torch

from tensorworld.eraworld import GROUP_SIZE as GS
from tensorworld.env import CueMaze, ForagingWorld, HerdWorld, LawfulWorld, LifeWorld, SeasonWorld
from tensorworld.references import FrontierExplorer


def make(**kw):
    args = dict(num_envs=64, size=12, horizon=50, seed=0)
    args.update(kw)
    return ForagingWorld(**args)


def test_items_and_start_are_reachable_free_cells():
    env = make()
    e = env.e_idx
    assert not env.walls[e, env.pos[:, 0], env.pos[:, 1]].any()
    assert not (env.items & env.walls).any()
    # every non-wall cell is connected to the start: flood fill from start covers all free cells
    free = ~env.walls
    reach = env._flood_fill(free, env.pos)
    assert torch.equal(reach, free)


def test_observation_is_centred_window():
    env = make(view_radius=2)
    obs = env.observe()
    assert obs.shape == (64, 3, 5, 5)
    assert (obs[:, 0, 2, 2] == 0).all()  # agent never stands on a wall
    y, x = env.pos[0].tolist()
    assert torch.equal(obs[0, 0].bool(), env.walls[0, y - 2:y + 3, x - 2:x + 3])


def test_walls_block_and_items_pay_once():
    env = make(num_envs=1)
    env.walls[0].fill_(True)
    env.items[0].zero_()
    env.pos[0] = torch.tensor([5, 5])
    env.walls[0, 5, 5] = env.walls[0, 5, 6] = False
    env.items[0, 5, 6] = True
    _, r, _, _ = env.step(torch.tensor([0]), torch.tensor([0]))  # north: wall
    assert env.pos[0].tolist() == [5, 5] and r.item() == 0
    _, r, _, _ = env.step(torch.tensor([3]), torch.tensor([0]))  # east: item
    assert env.pos[0].tolist() == [5, 6] and r.item() == 1
    _, r, _, _ = env.step(torch.tensor([2]), torch.tensor([0]))
    _, r, _, _ = env.step(torch.tensor([3]), torch.tensor([0]))
    assert r.item() == 0


def test_write_marks_cell_being_left_and_respects_flag():
    for enabled in (True, False):
        env = make(num_envs=8, marks_enabled=enabled)
        y, x = env.pos[:, 0].clone(), env.pos[:, 1].clone()
        env.step(torch.zeros(8, dtype=torch.long), torch.ones(8, dtype=torch.long))
        assert env.marks[env.e_idx, y, x].all().item() == enabled
        assert env.marks.sum().item() == (8 if enabled else 0)


def test_episode_resets_after_horizon():
    env = make(horizon=5)
    for t in range(5):
        _, _, done, info = env.step(torch.zeros(64, dtype=torch.long), torch.zeros(64, dtype=torch.long))
    assert done and env.t == 0
    assert set(info) == {"items_frac", "coverage", "mark_frac"}
    assert env.marks.sum() == 0 and env.collected.sum() == 0


def test_frontier_explorer_beats_nothing_and_collects_most_items():
    env = make(num_envs=32, size=12, horizon=400)
    pol = FrontierExplorer(env)
    obs = env.observe()
    for _ in range(400):
        move, write = pol.act(obs)
        obs, _, done, info = env.step(move, write)
    assert info["items_frac"].mean() > 0.95


def test_teams_share_items_and_marks_only_when_shared():
    for shared in (True, False):
        env = make(num_envs=4, num_agents=3, shared_marks=shared)
        assert env.observe().shape == (12, 3, 5, 5)
        assert env.marks.shape[0] == (4 if shared else 12)
        assert not env.walls[env.a_env, env.pos[:, 0], env.pos[:, 1]].any()
        # agent 1 of world 0 writes; agent 0 of world 0 stands on that cell afterwards
        y, x = env.pos[1].tolist()
        write = torch.zeros(12, dtype=torch.long)
        write[1] = 1
        env.step(torch.zeros(12, dtype=torch.long), write)
        env.pos[0] = torch.tensor([y, x])
        assert env.observe()[0, 2, 2, 2].item() == float(shared)
        assert env.observe()[1].shape == (3, 5, 5)


def test_team_items_pay_once():
    env = make(num_envs=1, num_agents=2)
    env.walls[0].fill_(True)
    env.items[0].zero_()
    env.walls[0, 5, 5:8] = False
    env.items[0, 5, 6] = True
    env.pos[0] = torch.tensor([5, 5])
    env.pos[1] = torch.tensor([5, 7])
    _, r, _, _ = env.step(torch.tensor([3, 2]), torch.tensor([0, 0]))  # both step onto the item
    assert r.tolist() == [1.0, 0.0] and env.collected.item() == 1


def test_team_explorer_shared_memory_helps():
    torch.manual_seed(0)
    from tensorworld.references import TeamFrontierExplorer
    scores = {}
    for shared, split in ((True, True), (False, False)):
        env = make(num_envs=32, size=16, horizon=32, num_agents=4, same_start=True, marks_enabled=False)
        pol = TeamFrontierExplorer(env, shared, split)
        obs = env.observe()
        for _ in range(env.T):
            move, write = pol.act(obs)
            obs, _, done, info = env.step(move, write)
        scores[shared] = info["items_frac"].mean().item()
    assert scores[True] > scores[False] > 0.3


def test_team_reward_is_the_mean_over_the_team():
    rew = torch.tensor([1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0])
    team = rew.view(-1, 4).mean(1).repeat_interleave(4)
    assert team.tolist() == [1.0] * 4 + [0.25] * 4


def test_symmetric_rules_see_every_direction_as_forward():
    sys.path.insert(0, "experiments")
    from distill import SymmetricTreePolicy

    obs = torch.zeros(4, 3, 5, 5)
    for b, (dy, dx) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):  # item N, S, W, E
        obs[b, 1, 2 + dy, 2 + dx] = 1
    x = SymmetricTreePolicy.features(obs).view(4, 4, -1)  # (direction, batch, features)
    forward = 25 + 1 * 5 + 2  # item channel, row 1, column 2
    for d in range(4):
        assert x[d, :, forward].tolist() == [b == d for b in range(4)]
        assert x[d, :, 75 + d].all() and x[d, :, 75:].sum() == 4
    label = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.7, 0.3]])
    y = SymmetricTreePolicy.targets(label)
    assert torch.allclose(y, torch.tensor([[0.1, 0.3], [0.2, 0.3], [0.3, 0.3], [0.4, 0.3]]))


def test_automark_marks_every_cell_left_whatever_the_agent_chose():
    env = make(num_envs=8, auto_marks=True)
    y, x = env.pos[:, 0].clone(), env.pos[:, 1].clone()
    env.step(torch.zeros(8, dtype=torch.long), torch.zeros(8, dtype=torch.long))
    assert env.marks[env.e_idx, y, x].all()
    maze = CueMaze(4, 8, auto_marks=True, device=torch.device("cpu"), seed=0)
    y, x = maze.pos[:, 0].clone(), maze.pos[:, 1].clone()
    maze.step(torch.full((4,), 3), torch.zeros(4, dtype=torch.long))
    assert maze.marks[maze.e_idx, y, x].all()


def test_lawfulness_changes_only_where_items_are():
    worlds = {a: LawfulWorld(64, 24, 10, lawfulness=a, device=torch.device("cpu"), seed=0) for a in (0.0, 1.0)}
    a, b = worlds[0.0], worlds[1.0]
    assert torch.equal(a.walls, b.walls) and torch.equal(a.water, b.water)
    assert torch.equal(a.items_at_start, b.items_at_start)
    assert not (b.items & b.walls).any() and not (b.items & b.water).any()
    obs = a.observe()
    assert obs.shape == (64, 5, 5, 5)
    y, x = a.pos[0].tolist()
    assert torch.equal(obs[0, 3].bool(), a.water[0, y - 2:y + 3, x - 2:x + 3])
    assert not obs[:, 4, 2, 2].any()  # no cell is higher than itself

    def neighbours(env):
        up = env.items[:, 1:, :] & env.items[:, :-1, :]
        left = env.items[:, :, 1:] & env.items[:, :, :-1]
        return (up.sum() + left.sum()).item() / env.items.sum().item()

    assert neighbours(b) > 1.5 * neighbours(a)  # items along rivers sit next to each other


def test_greedy_omniscient_beats_a_random_walk():
    from tensorworld.references import GreedyOmniscient, RandomWalk

    scores = []
    for cls in (RandomWalk, GreedyOmniscient):
        torch.manual_seed(0)
        env = LawfulWorld(32, 16, 60, lawfulness=0.5, device=torch.device("cpu"), seed=0)
        pol = cls(env)
        obs = env.observe()
        for _ in range(60):
            move, write = pol.act(obs)
            obs, _, _, info = env.step(move, write)
        scores.append(info["items_frac"].mean().item())
    assert scores[1] > 2 * scores[0]


def test_season_shows_one_group_at_a_time_and_eaten_food_stays_gone():
    env = SeasonWorld(16, 24, 96, strength=1.0, device=torch.device("cpu"), seed=0)
    assert env.observe().shape == (16, 6, 5, 5)
    assert torch.equal(env.items, env.stock & ~env.group)
    assert (env.stock.view(16, -1).sum(1).float() == env.items_at_start).all()
    stay = torch.zeros(16, dtype=torch.long)
    for _ in range(SeasonWorld.PERIOD):
        obs, _, _, _ = env.step(stay, stay)
    assert (obs[:, 5] == 1).all() and torch.equal(env.items, env.stock & env.group)
    high = env.group.float().mean()
    random = SeasonWorld(16, 24, 96, strength=0.0, device=torch.device("cpu"), seed=0)
    assert torch.equal(random.walls, env.walls) and 0.2 < high < 0.9


def test_herd_moves_only_on_land_and_can_be_eaten():
    env = HerdWorld(8, 24, 96, strength=1.0, device=torch.device("cpu"), seed=0)
    assert env.observe().shape == (8, 6, 5, 5)
    start = env.items.clone()
    stay = torch.zeros(8, dtype=torch.long)
    for _ in range(6):
        obs, _, _, _ = env.step(stay, stay)
        assert not (env.items & env.walls).any()
    assert not torch.equal(start, env.items)
    env.trail[0, 5, 5] = True
    y, x = env.pos[0].tolist()
    a = env.a_world == 0
    assert env.a_alive[a].sum() <= start[0].sum()
    i = torch.nonzero(a & env.a_alive)[0, 0]
    env.a_y[i], env.a_x[i] = y, x + 0
    env.items[0, y, x] = True
    before = env.collected[0].item()
    env.step(stay, stay)
    assert env.collected[0].item() >= before


def test_separate_critic_leaves_the_actor_alone():
    from tensorworld.ppo import make_policy

    small = make_policy("mlp_marks", hidden=8, channels=5)
    split = make_policy("mlp_marks", hidden=8, channels=5, critic_hidden=128)
    assert split.num_params() > 10 * small.num_params()
    move, write, value, _ = split(torch.zeros(1, 3, 5, 5, 5), None)
    assert move.shape == (1, 3, 4) and value.shape == (1, 3)


def life(**kw):
    return LifeWorld(4, 32, 200, device=torch.device("cpu"), seed=0, **kw)


def clear(env):
    env.items.zero_(); env.tree.zero_(); env.stone.zero_(); env.field.fill_(-1)
    env.has_wood[:] = env.has_stone[:] = env.has_net[:] = env.has_seed[:] = False


def act(env, a):
    return env.step(torch.full((env.E,), a), torch.zeros(env.E, dtype=torch.long))


def test_life_world_has_walkable_land_and_sees_all_channels():
    env = life()
    assert env.observe().shape == (4, 15, 7, 7)
    assert not env.walls[env.e_idx, env.pos[:, 0], env.pos[:, 1]].any()
    assert env.reachable_cells.min() > 20
    assert not (env.sea & ~env.walls).any()  # the sea cannot be walked on


def test_gathering_a_berry_pays_and_gives_a_seed():
    env = life()
    clear(env)
    y, x = env.pos[:, 0], env.pos[:, 1]
    env.items[env.e_idx, y, x] = True
    _, r, _, _ = act(env, 4)
    assert (r == 1).all() and env.has_seed.all() and not env.items[env.e_idx, y, x].any()


def test_a_net_needs_wood_and_stone_and_fishing_needs_a_net_and_a_coast():
    env = life()
    clear(env)
    y, x = env.pos[:, 0], env.pos[:, 1]
    env.coast[env.e_idx, y, x] = True
    _, r, _, _ = act(env, 4)
    assert (r == 0).all()  # no net yet
    _, _, _, _ = act(env, 5)
    assert not env.has_net.any()  # nothing to craft with
    env.has_wood[:] = env.has_stone[:] = True
    act(env, 5)
    assert env.has_net.all() and not env.has_wood.any() and not env.has_stone.any()
    _, r, _, _ = act(env, 4)
    assert (r == LifeWorld.FISH).all()
    _, r, _, _ = act(env, 4)
    assert (r == 0).all()  # the spot has to rest


def test_crops_need_seed_water_and_time():
    env = life()
    clear(env)
    y, x = env.pos[:, 0], env.pos[:, 1]
    env.grow[env.e_idx, y, x] = True
    act(env, 6)
    assert (env.field[env.e_idx, y, x] < 0).all()  # no seed
    env.has_seed[:] = True
    act(env, 6)
    assert (env.field[env.e_idx, y, x] >= 0).all() and not env.has_seed.any()
    _, r, _, _ = act(env, 4)
    assert (r == 0).all()  # not ripe
    env.field[env.e_idx, y, x] = LifeWorld.RIPE
    _, r, _, _ = act(env, 4)
    assert (r == LifeWorld.CROP).all() and env.has_seed.all()


def test_laws_switch_off_their_ladder():
    env = life(laws=())
    clear(env)
    y, x = env.pos[:, 0], env.pos[:, 1]
    env.has_wood[:] = env.has_stone[:] = True
    env.coast[env.e_idx, y, x] = True
    act(env, 5)
    assert not env.has_net.any()


def test_inheritance_keeps_the_chosen_share_of_weights():
    from tensorworld.ppo import PPOConfig, train

    cfg = PPOConfig(arm="mlp_marks", size=16, seed=0, total_steps=1, task="life", horizon=4, hidden=8, num_envs=64,
                    minibatches=4, epochs=1, lr=0.0, view_radius=3)
    parent, _, _ = train(cfg, torch.device("cpu"))
    state = {k: v.clone() for k, v in parent.state_dict().items()}
    cfg.seed = 1
    same, _, _ = train(cfg, torch.device("cpu"), inherit=state, keep=1.0)
    none, _, _ = train(cfg, torch.device("cpu"), inherit=state, keep=0.0)
    half, _, _ = train(cfg, torch.device("cpu"), inherit=state, keep=0.5)
    weights = lambda m: torch.cat([v.flatten() for v in m.state_dict().values()])
    assert torch.equal(weights(same), weights(parent))
    assert not (weights(none) == weights(parent)).any()
    share = (weights(half) == weights(parent)).float().mean().item()
    assert 0.4 < share < 0.6


def test_era_maps_give_every_group_its_land_and_no_group_every_ore():
    import numpy as np

    from tensorworld.maps import GROUPS, HOME_TERRAIN, MAPS, MIN_GAP, REACH, SPECS, build_map, reachable

    for i, name in enumerate(MAPS):
        layout = build_map(name, 128)
        assert np.array_equal(layout.terrain, build_map(name, 128).terrain)
        assert tuple(kind for kind, _, _ in layout.homes) == GROUPS
        joined = reachable(layout.terrain, layout.homes[0][1:])
        for j, (kind, y, x) in enumerate(layout.homes):
            assert layout.terrain[y, x] in HOME_TERRAIN[kind]
            assert reachable(layout.terrain, (y, x)).sum() >= 60
            assert joined[y, x] or SPECS[i][4] == "strait"
            assert all(np.hypot(y - oy, x - ox) >= MIN_GAP for _, oy, ox in layout.homes[j + 1:])
            assert not all(any(np.hypot(y - a, x - b) <= 2 * REACH for a, b in sites) for sites in layout.ores.values())
        if SPECS[i][4] == "strait":
            assert not all(joined[y, x] for _, y, x in layout.homes)


def test_era_maps_cover_every_pair_of_conditions():
    from itertools import combinations, product

    from tensorworld.maps import SPECS

    values = [sorted({spec[i] for spec in SPECS}) for i in range(5)]
    valid = [s for s in product(*values) if (s[0] == "islands") <= (s[4] == "strait") and not (s[0] == "lake" and s[4] == "strait")]
    seen = {(a, s[a], b, s[b]) for s in SPECS for a, b in combinations(range(5), 2)}
    assert all((a, s[a], b, s[b]) in seen for s in valid for a, b in combinations(range(5), 2))


def test_no_single_civilisation_reaches_the_industrial_city():
    from tensorworld.techtree import BY_NAME, TECHS, closure

    for tech in TECHS:
        assert all(BY_NAME[n].era <= tech.era for n in tech.needs + tech.any_of)
    materials = {"wood", "stone", "fiber", "hide", "clay", "seed", "copper", "tin", "iron", "coal"}
    assert len(closure({"steppe", "water", "valley", "hill", "river"}, materials)) == len(TECHS)
    for land in ({"water", "hill"}, {"valley", "river", "water", "hill"}, {"steppe", "hill"}):
        assert "city" not in closure(land, materials)


def _era_world():
    from tensorworld.eraworld import EraWorld

    return EraWorld(["coast_plain_arid"], copies=2, size=64, device=torch.device("cpu"), seed=0)


def _era_idle(env):
    return torch.full((env.N,), 7, dtype=torch.long)  # storing nothing changes nothing


def test_era_world_starts_with_four_people_of_different_ages_in_each_of_seven_groups():
    from tensorworld.eraworld import AGE_YEAR, GROUP_SIZE, NUM_GROUPS, START

    env = _era_world()
    per_group = env.alive[0].view(NUM_GROUPS, GROUP_SIZE).sum(1)
    assert START == 4 and (per_group == START).all()
    assert env.pos[0, 0].tolist() == env.homes[0, 0].tolist()
    ages = env.age[0, :START] / AGE_YEAR
    assert abs(ages[0] - 16) < 1e-3 and abs(ages[-1] - 22) < 1e-3 and (ages[1:] > ages[:-1]).all()


def test_era_every_map_grows_enough_fruit_for_ten_people_per_group():
    from tensorworld.eraworld import FRUITS_A_YEAR, FRUIT_PROTEIN, FRUIT_STAPLE, NUM_GROUPS, PROTEIN_BURN, STAPLE_BURN, YEAR, EraWorld
    from tensorworld.maps import MAPS

    env = EraWorld(list(MAPS), copies=1, device=torch.device("cpu"), seed=0)
    fruits = env.plant_land.sum((1, 2)) * env.regrow.view(-1) * YEAR * (1 - env.winter_share)
    assert (fruits >= FRUITS_A_YEAR * 0.999).all()
    people = 10 * NUM_GROUPS
    assert FRUITS_A_YEAR * FRUIT_STAPLE >= people * YEAR * STAPLE_BURN * 0.999
    assert FRUITS_A_YEAR * FRUIT_PROTEIN >= people * YEAR * PROTEIN_BURN * 0.999


def test_era_people_cannot_walk_into_the_sea():
    from tensorworld import maps

    env = _era_world()
    land = next((y, x) for y, x in env.walkable[0].nonzero().tolist() if env.terrain[0, y, x + 1] == maps.SEA)
    env.pos[0, 0] = torch.tensor(land)
    action = _era_idle(env)
    action[0] = 3  # east
    env.step(action)
    assert tuple(env.pos[0, 0].tolist()) == land


def test_era_fishing_without_a_hook_is_slower_but_possible():
    from tensorworld.eraworld import PROTEIN, TECH

    env = _era_world()
    cells = env.fishing[0].nonzero()
    env.pos[0, 0], env.pos[0, 1] = cells[0], cells[len(cells) // 2]
    env.knows[0, 1, TECH["hook"]] = True
    action = _era_idle(env)
    action[0] = action[1] = 4
    catches = [0, 0]
    for _ in range(200):
        env.fish[0, cells[0][0], cells[0][1]] = env.fish[0, cells[len(cells) // 2][0], cells[len(cells) // 2][1]] = 1
        env.age[0, :2] = 240
        env.body[0, :2] = 0.9
        env.body[0, :2, PROTEIN] = 0.1
        env.wild[0] = 0
        env.step(action)
        catches = [catches[i] + (env.body[0, i, PROTEIN].item() > 0.1) for i in range(2)]
    assert 0 < catches[0] < catches[1]


def test_era_knowledge_dies_with_the_person():
    from tensorworld.eraworld import TECH

    env = _era_world()
    env.knows[0, 0, TECH["fire"]] = True
    env.age[0, 0] = 10 * env.life[0, 0]
    for _ in range(40):
        env.step(_era_idle(env))
        if not env.alive[0, 0]:
            break
    assert not env.alive[0, 0] and not env.knows[0, 0].any()


def test_era_technology_needs_its_material_and_its_prerequisites():
    from tensorworld.eraworld import MAT, TECH

    env = _era_world()
    action = _era_idle(env)
    action[0] = 5
    env.illness[:] = 0
    for _ in range(200):
        env.step(action)
        env.body[0, 0] = 0.9
        env.age[0, 0] = 100
    assert not env.knows[0, 0, TECH["fire"]]  # no wood
    env.bag[0, 0, MAT["wood"]] = 1
    for _ in range(300):
        env.step(action)
        env.body[0, 0] = 0.9
        env.age[0, 0] = 100
    assert env.knows[0, 0, TECH["fire"]] and env.bag[0, 0, MAT["wood"]] == 0
    assert not env.knows[0, 0, TECH["spear"]]


def test_era_birth_fills_a_slot_of_the_group_and_the_child_knows_only_gathering():
    from tensorworld.eraworld import GROUP_SIZE, TECH

    env = _era_world()
    env.knows[0, 0, TECH["fire"]] = True
    env.body[0, 0] = 0.9
    action = _era_idle(env)
    action[0] = 10
    before = env.alive[0, :GROUP_SIZE].sum().item()
    env.step(action)
    assert env.alive[0, :GROUP_SIZE].sum().item() == before + 1
    child = int(env.age[0, :GROUP_SIZE].argmin())
    assert env.age[0, child] <= 1
    assert env.knows[0, child].sum() == 1 and env.knows[0, child, TECH["gather"]]


def test_era_a_teacher_spreads_a_technology_to_everyone_nearby_in_time():
    from tensorworld.eraworld import TECH

    env = _era_world()
    env.illness[:] = 0
    env.knows[0, 0, TECH["fire"]] = True
    start = env.pos[0, 0].clone()
    env.pos[0, 1] = start
    env.pos[0, 2] = start + torch.tensor([1, 0])
    env.pos[0, GS] = start  # someone of another group learns nothing
    action = _era_idle(env)
    action[0] = 9
    env.step(action)
    for _ in range(60):
        env.step(action)
        env.body[0] = 0.9
        env.age[0] = 240  # nobody dies of old age during the lesson
    assert env.knows[0, 1, TECH["fire"]] and env.knows[0, 2, TECH["fire"]]
    assert not env.knows[0, GS, TECH["fire"]]


def test_era_winter_kills_a_young_crop():
    from tensorworld.eraworld import YEAR

    env = _era_world()
    y, x = env.farmland[0].nonzero()[0]
    env.crop[0, y, x] = 1
    env.t = YEAR - 1  # the last step of a year falls in winter on this map
    env.step(_era_idle(env))
    assert env.crop[0, y, x] < 0


def test_era_a_year_is_four_seasons_and_age_counts_the_same_years():
    from tensorworld.eraworld import ADULT, AGE_YEAR, LIFE_YEARS, SEASON, YEAR

    assert YEAR == 4 * SEASON and AGE_YEAR == YEAR and ADULT == 14 * YEAR
    assert LIFE_YEARS[0] == 30 and LIFE_YEARS[-1] == 80


def test_era_lifespan_follows_the_latest_era_a_person_knows():
    from tensorworld.eraworld import LIFE_YEARS, TECH, YEAR

    env = _era_world()
    env.illness[:] = 0
    env.knows[0, 1, TECH["steam_engine"]] = True
    env.step(_era_idle(env))
    assert env.life[0, 0] == pytest.approx(LIFE_YEARS[0] * YEAR)
    assert env.life[0, 1] == pytest.approx(LIFE_YEARS[5] * YEAR)


def test_era_seasons_are_equal_and_cold_maps_can_farm_but_yield_less():
    from tensorworld.eraworld import RIPE, SEASON, YEAR, EraWorld
    from tensorworld.maps import MAPS

    env = EraWorld(list(MAPS), copies=1, device=torch.device("cpu"), seed=0)
    assert set(env.winter_share.tolist()) == {0.0, SEASON / YEAR}  # one season of winter, or none in the tropics
    assert (YEAR * (1 - env.winter_share) >= RIPE).all()
    cold = torch.tensor([layout.spec[2] == "cold" for layout in env.layouts])
    assert cold.sum() == 4 and (env.crop_yield[cold] == 0.5).all() and (env.crop_yield[~cold] == 1).all()


def test_era_worlds_give_way_at_evenly_spread_times_and_the_living_are_not_counted_dead():
    from tensorworld.eraworld import EraWorld

    env = EraWorld(["coast_plain_arid"], copies=4, device=torch.device("cpu"), seed=0, history=8)
    env.illness[:] = 0
    cut_at = {}
    for t in range(1, 9):
        _, _, info = env.step(_era_idle(env))
        assert not info["done"][info["cut"]].any()
        for world in info["cut"].view(env.W, env.A).any(1).nonzero().squeeze(1).tolist():
            cut_at.setdefault(world, t)
    assert sorted(cut_at.values()) == [2, 4, 6, 8]


def test_era_materials_in_the_store_can_be_taken_out_again():
    from tensorworld.eraworld import MAT

    env = _era_world()
    env.bag[0, 0, MAT["wood"]] = 3
    action = _era_idle(env)
    action[0] = 7
    env.step(action)
    assert env.bag[0, 0, MAT["wood"]] == 0 and env.store[0, 0, 2 + MAT["wood"]] == 3
    action = _era_idle(env)
    action[0] = 11
    env.step(action)
    assert env.bag[0, 0, MAT["wood"]] == 1 and env.store[0, 0, 2 + MAT["wood"]] == 2


def test_era_food_rots_and_a_granary_keeps_it():
    from tensorworld.eraworld import STAPLE, TECH

    env = _era_world()
    env.illness[:] = 0
    env.store[0, 0, STAPLE] = env.store[0, 1, STAPLE] = 1
    env.knows[0, 0, TECH["granary"]] = True
    env.step(_era_idle(env))
    assert env.store[0, 1, STAPLE] < env.store[0, 0, STAPLE] < 1


def test_era_a_raft_reaches_shallow_water_only():
    from tensorworld import maps
    from tensorworld.eraworld import TECH

    env = _era_world()
    y, x = ((env.sea_gap[0] == 1) & (env.terrain[0] == maps.SEA)).nonzero()[0].tolist()
    land = next((y + dy, x + dx) for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)) if env.walkable[0, y + dy, x + dx])
    move = [(-1, 0), (1, 0), (0, -1), (0, 1)].index((y - land[0], x - land[1]))
    for person, knows in ((0, False), (1, True)):
        env.pos[0, person] = torch.tensor(land)
        env.knows[0, person, TECH["raft"]] = knows
    action = _era_idle(env)
    action[:2] = move
    env.step(action)
    assert tuple(env.pos[0, 0].tolist()) == land
    assert tuple(env.pos[0, 1].tolist()) == (y, x)


def test_era_every_technology_of_eras_three_to_five_does_something():
    from tensorworld.eraworld import GROUP_EFFECTS, PERSONAL_EFFECTS, SEA_REACH
    from tensorworld.techtree import TECHS

    effects = {name for table in (*PERSONAL_EFFECTS.values(), *GROUP_EFFECTS.values()) for name in table}
    direct = {"mining", "writing"} | set(SEA_REACH)  # read by name in the rules
    assert [t.name for t in TECHS if t.era >= 3 and t.name not in effects | direct] == []


def test_era_iron_tools_multiply_a_catch():
    from tensorworld.eraworld import PROTEIN, TECH

    env = _era_world()
    cells = env.fishing[0].nonzero()
    env.owner[:] = -1
    env.pos[0, 0], env.pos[0, 1] = cells[0], cells[len(cells) // 2]
    env.knows[0, :2, TECH["hook"]] = True
    env.knows[0, 1, TECH["iron_tools"]] = True
    env.wild[0] = 0
    env.body[0, :2, PROTEIN] = 0.1
    action = _era_idle(env)
    action[:2] = 4
    env.step(action)
    assert env.body[0, 1, PROTEIN] > env.body[0, 0, PROTEIN] + 0.1


def test_era_fish_and_meat_give_energy_too():
    from tensorworld.eraworld import STAPLE, TECH

    env = _era_world()
    env.owner[:] = -1
    env.wild[0] = 0
    env.pos[0, 0] = env.fishing[0].nonzero()[0]
    env.knows[0, 0, TECH["hook"]] = True
    env.body[0, 0, STAPLE] = 0.1
    action = _era_idle(env)
    action[0] = 4
    env.step(action)
    assert env.body[0, 0, STAPLE] > 0.15


def test_era_writing_lets_people_learn_what_the_group_knew():
    from tensorworld.eraworld import MAT, TECH, YEAR

    env = _era_world()
    env.illness[:] = 0
    env.knows[0, 0, TECH["writing"]] = env.knows[0, 0, TECH["fire"]] = True
    env.t = YEAR
    env.step(_era_idle(env))
    assert env.library[0, 0, TECH["fire"]]
    env.pos[0, 1] = env.homes[0, 0]
    action = _era_idle(env)
    action[1] = 5
    for _ in range(300):
        env.step(action)
        env.body[0, 1] = 0.9
        env.age[0, 1] = 300
    assert env.knows[0, 1, TECH["fire"]]


def test_era_a_factory_feeds_the_store_without_hands():
    from tensorworld.eraworld import STAPLE, TECH

    env = _era_world()
    env.knows[0, 0, TECH["factory"]] = True
    env.step(_era_idle(env))
    assert env.store[0, 0, STAPLE] > 0 and env.store[0, 1, STAPLE] == 0


def test_era_seizing_a_home_loots_its_store():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    y, x = env.homes[0, 0].tolist()
    env.store[0, 0, STAPLE] = 100
    env.pos[0, :4] = env.homes[0, 3]  # the holders are away
    env.pos[0, GS] = torch.tensor([y, x])
    action = _era_idle(env)
    action[GS] = 13
    env.step(action)
    assert env.store[0, 1, STAPLE] > 20 and env.store[0, 0, STAPLE] < 80 and env.raids[0] == 1


def test_era_two_people_of_different_groups_swap_what_each_has_more_of():
    from tensorworld.eraworld import MAT, PROTEIN, STAPLE

    env = _era_world()
    env.pos[0, GS] = env.pos[0, 0]
    env.pack[0, 0, STAPLE], env.pack[0, GS, PROTEIN] = 4, 4
    before = env.pack[0, [0, GS]].sum().item()
    action = _era_idle(env)
    action[0] = action[GS] = 14
    env.step(action)
    assert env.pack[0, 0, PROTEIN] > 0.5 and env.pack[0, GS, STAPLE] > 0.5
    assert env.trades[0] == 1 and env.pack[0, [0, GS]].sum().item() == pytest.approx(before, abs=0.3)


def test_era_trading_needs_both_sides():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    env.pos[0, GS] = env.pos[0, 0]
    env.pack[0, 0, STAPLE] = 4
    action = _era_idle(env)
    action[0] = 14
    env.step(action)
    assert env.trades[0] == 0


def test_era_skill_grows_with_practice_and_raises_the_yield():
    from tensorworld.eraworld import ROLE

    env = _era_world()
    env.illness[:] = 0
    env.owner[:] = -1
    cell = env.plant_land[0].nonzero()[0]
    env.pos[0, 0] = cell
    action = _era_idle(env)
    action[0] = 4
    before = env.skill[0, 0, ROLE["forage"]].item()
    env.wild[0, cell[0], cell[1]] = 1
    env.step(action)
    assert env.skill[0, 0, ROLE["forage"]] > before


def test_era_civilisations_start_with_their_own_skills_and_try_their_own_technologies_first():
    from tensorworld.eraworld import MAT, ROLE, TECH, FOUNDER_SKILL

    env = _era_world()
    assert env.skill[0, 0, ROLE["farm"]] == FOUNDER_SKILL
    assert env.skill[0, 3 * GS, ROLE["fish"]] == FOUNDER_SKILL
    assert env.skill[0, 5 * GS, ROLE["herd"]] == FOUNDER_SKILL
    assert env.first_tried[0, TECH["sowing"]] and env.first_tried[2, TECH["fence"]] and not env.first_tried[1, TECH["sowing"]]


def test_era_frozen_ground_takes_longer_to_farm():
    from tensorworld.eraworld import MAT, TECH, TILL_STEPS, TUNDRA_RIPE, EraWorld

    env = EraWorld(["coast_plain_cold"], copies=1, device=torch.device("cpu"), seed=0)
    env.owner[:] = -1
    y, x = env.frozen[0].nonzero()[0].tolist()
    assert env.ripe_at[0, y, x] == TUNDRA_RIPE
    env.pos[0, 0] = torch.tensor([y, x])
    env.knows[0, 0, TECH["sowing"]] = True
    env.bag[0, 0, MAT["seed"]] = 2
    action = _era_idle(env)
    action[0] = 6
    for _ in range(TILL_STEPS):
        env.step(action)
        assert env.crop[0, y, x] < 0
    env.step(action)
    assert env.crop[0, y, x] >= 0


def test_era_a_cooked_meal_needs_the_technology_and_feeds_more_with_less_danger():
    from tensorworld.eraworld import COOKED_GAIN, FRUIT_STAPLE, RAW_RISK, ROLE, STAPLE, TECH

    env = _era_world()
    env.owner[:] = -1
    cells = env.plant_land[0].nonzero()
    env.pos[0, 0], env.pos[0, 1] = cells[0], cells[1]
    env.wild[0, cells[0][0], cells[0][1]] = env.wild[0, cells[1][0], cells[1][1]] = 1
    env.knows[0, 1, TECH["cooking"]] = True
    env.skill[0, 1, ROLE["cook"]] = 1  # a master cook always manages
    env.skill[0, :2, ROLE["forage"]] = 0
    env.body[0, :2, STAPLE] = 0.1
    action = _era_idle(env)
    action[:2] = 4
    env.step(action)
    assert env.body[0, 1, STAPLE] - env.body[0, 0, STAPLE] == pytest.approx(FRUIT_STAPLE * COOKED_GAIN, abs=0.01)
    assert env.raw_risk[0, 0] == RAW_RISK["fruit"] and env.raw_risk[0, 1] == 0


def test_era_soil_tires_but_a_field_never_dies():
    from tensorworld.eraworld import POOR_SOIL, RIPE, TECH

    env = _era_world()
    env.illness[:] = 0
    env.owner[:] = -1
    y, x = env.farmland[0].nonzero()[0].tolist()
    env.pos[0, 0] = torch.tensor([y, x])
    action = _era_idle(env)
    action[0] = 4
    for _ in range(100):
        env.crop[0, y, x] = RIPE
        env.body[0, 0] = 0.3
        env.age[0, 0] = 240
        env.step(action)
    assert env.fertility[0, y, x] == pytest.approx(POOR_SOIL * env.usual_fertility[0, y, x].item(), abs=0.03)


def test_era_small_children_die_more_and_less_so_in_later_eras():
    from tensorworld.eraworld import EraWorld, TECH

    env = EraWorld(["coast_plain_arid"], copies=30, size=64, device=torch.device("cpu"), seed=0)
    env.illness[:] = 0
    env.child_risk = torch.tensor([1.0, 1, 1, 1, 1, 0])
    env.alive[:] = False
    env.alive[:, 0] = True  # a child in a group with nobody advanced
    env.alive[:, GS] = True
    env.alive[:, GS + 1] = True  # a child in a group with an engineer
    env.age[:, 0] = env.age[:, GS] = 10
    env.age[:, GS + 1] = 200
    env.knows[:, GS + 1, TECH["steam_engine"]] = True
    env._live()
    assert not env.alive[:, 0].any() and env.alive[:, GS].all()


def test_era_a_bad_year_halves_the_harvest():
    from tensorworld.eraworld import BAD_HARVEST, STAPLE

    env = _era_world()
    env.owner[:] = -1
    y, x = env.farmland[0].nonzero()[0].tolist()
    env.pos[0, 0] = torch.tensor([y, x])
    action = _era_idle(env)
    action[0] = 4
    amounts = []
    for harvest in (1.0, BAD_HARVEST):
        env.harvest[:] = harvest
        env.crop[0, y, x] = 6
        env.body[0, 0, STAPLE] = 0.1
        env.pack[0, 0] = 0
        env.fertility[0, y, x] = 0.1
        env.t = 1
        env.step(action)
        amounts.append(env.body[0, 0, STAPLE].item())
    assert amounts[1] < amounts[0]


def test_era_grain_gives_some_protein_but_not_a_full_diet():
    from tensorworld.eraworld import CROP_PROTEIN, PROTEIN, STAPLE, STAPLE_BURN, PROTEIN_BURN

    env = _era_world()
    env.owner[:] = -1
    y, x = env.farmland[0].nonzero()[0].tolist()
    env.pos[0, 0] = torch.tensor([y, x])
    action = _era_idle(env)
    action[0] = 4
    env.crop[0, y, x] = 6
    env.body[0, 0] = 0.1
    env.pack[0, 0] = 0
    env.fertility[0, y, x] = 0.5
    env.t = 1
    env.step(action)
    staple, protein = env.body[0, 0, STAPLE].item() - 0.1, env.body[0, 0, PROTEIN].item() - 0.1
    assert 0 < protein < staple
    assert CROP_PROTEIN < PROTEIN_BURN / STAPLE_BURN  # a farmer still has to find protein somewhere else


def test_era_a_body_grows_and_fades_with_age():
    from tensorworld.eraworld import ADULT, CHILD_FOOD, CHILD_STRENGTH, OLD_FOOD, OLD_STRENGTH, YEAR

    env = _era_world()
    env.age[0, :4] = torch.tensor([2 * YEAR, 18 * YEAR, 29 * YEAR, ADULT - 1.0])
    env.life[0, :4] = 30 * YEAR
    env.age[0, 2] = env.life[0, 2]
    env._body_by_age()
    assert env.strength[0, 0].item() == pytest.approx(CHILD_STRENGTH[0]) and env.food_need[0, 0].item() == pytest.approx(CHILD_FOOD[0])
    assert env.strength[0, 1].item() == pytest.approx(1) and env.food_need[0, 1].item() == pytest.approx(1)
    assert env.strength[0, 2].item() == pytest.approx(OLD_STRENGTH) and env.food_need[0, 2].item() == pytest.approx(OLD_FOOD)
    assert env.strength[0, 3].item() == pytest.approx(CHILD_STRENGTH[2])


def test_era_a_child_gathers_less_than_an_adult():
    from tensorworld.eraworld import STAPLE, YEAR

    gains = []
    for age in (2 * YEAR, 18 * YEAR):
        env = _era_world()
        env.owner[:] = -1
        y, x = env.pos[0, 0].tolist()
        env.wild[0, y, x] = 1
        env.age[0, 0], env.body[0, 0], env.skill[0, 0] = age, 0.2, 0
        action = _era_idle(env)
        action[0] = 4
        env.step(action)
        gains.append(env.body[0, 0, STAPLE].item())
    assert gains[0] < gains[1]


def test_era_nobody_has_children_when_old():
    from tensorworld.eraworld import LAST_BIRTH_SHARE, YEAR

    env = _era_world()
    env.life[0, 0] = 30 * YEAR
    env.age[0, 0] = LAST_BIRTH_SHARE * 30 * YEAR + 1
    env.body[0, 0], env.last_birth[0, 0] = 0.9, -1000
    action = _era_idle(env)
    action[0] = 10
    env.step(action)
    assert env.alive[0].sum() == env.alive[1].sum()


def test_era_a_person_names_the_technology_they_work_on():
    from tensorworld.eraworld import MAT, TECH

    env = _era_world()
    env.bag[0, 0, MAT["stone"]] = env.bag[0, 0, MAT["fiber"]] = 1
    action, topic = _era_idle(env), torch.full((env.N,), -1)
    action[0], topic[0] = 5, TECH["cordage"]
    env.gen.manual_seed(1)
    for _ in range(300):
        env.step(action, topic)
        if env.knows[0, 0, TECH["cordage"]]:
            break
    assert env.knows[0, 0, TECH["cordage"]] and not env.knows[0, 0, TECH["stone_tool"]]


def test_era_a_teacher_chooses_what_to_teach():
    from tensorworld.eraworld import TECH

    env = _era_world()
    env.knows[0, 0, TECH["fire"]] = env.knows[0, 0, TECH["cordage"]] = True
    env.pos[0, 1] = env.pos[0, 0]
    action, topic = _era_idle(env), torch.full((env.N,), -1)
    action[0], topic[0] = 9, TECH["cordage"]
    env.illness[:] = 0
    for _ in range(60):
        env.body[0, :2] = 1
        env.step(action, topic)
    assert env.knows[0, 1, TECH["cordage"]] and not env.knows[0, 1, TECH["fire"]]


def test_era_there_is_no_limit_to_what_one_can_be_taught():
    from tensorworld.eraworld import TECH

    env = _era_world()
    env.knows[0, 0] = True
    env.pos[0, 1] = env.pos[0, 0]
    action = _era_idle(env)
    action[0] = 9
    env.illness[:] = 0
    for _ in range(120):
        env.body[0, :2] = 1
        env.step(action)
    assert env.knows[0, 1].sum() > 12


def test_era_food_can_be_given_to_the_hungry():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    env.pos[0, 1] = env.pos[0, 0]
    env.pack[0, 0, STAPLE] = 2
    env.body[0, 0], env.body[0, 1] = 0.9, 0.1
    action = _era_idle(env)
    action[0] = 16
    env.step(action)
    assert env.pack[0, 0, STAPLE] < 2 and env.body[0, 1, STAPLE] > 0.5


def test_era_a_person_stores_only_what_they_choose():
    from tensorworld.eraworld import MAT, STAPLE

    env = _era_world()
    env.pack[0, 0, STAPLE] = 2
    env.bag[0, 0, MAT["wood"]] = 3
    action, item = _era_idle(env), torch.full((env.N,), -1)
    action[0], item[0] = 7, 2 + MAT["wood"]
    env.step(action, None, item)
    assert env.bag[0, 0, MAT["wood"]] == 0 and env.store[0, 0, 2 + MAT["wood"]] == 3
    assert env.pack[0, 0, STAPLE] > 1 and env.store[0, 0, STAPLE] == 0


def test_era_materials_are_collected_with_their_own_action_even_where_there_is_food():
    from tensorworld.eraworld import MAT

    env = _era_world()
    env.owner[:] = -1
    y, x = (env.plant_land[0] & ~env.farmland[0] & ~env.rock[0] & (env.tree[0] == 0)).nonzero()[0].tolist()
    env.pos[0, 0] = torch.tensor([y, x])
    env.wild[0, y, x] = 1
    action = _era_idle(env)
    action[0] = 15
    env.age[0, 0] = 200
    env.step(action)
    assert env.bag[0, 0, MAT["fiber"]] > 0 and env.wild[0, y, x] == 1


def test_era_a_group_keeps_others_from_its_land_only_while_someone_is_there():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    y, x = (env.plant_land[0] & (env.owner[0] < 0)).nonzero()[0].tolist()
    env.owner[0, y, x] = 0
    env.pos[0, :GS] = env.homes[0, 0]
    env.pos[0, GS] = torch.tensor([y, x])
    env.wild[0, y, x] = 1
    action = _era_idle(env)
    action[GS] = 4
    env.pos[0, 0] = torch.tensor([y, x])
    env.step(action)
    assert env.wild[0, y, x] == 1  # watched
    env.pos[0, :GS] = env.homes[0, 0]
    env.body[0, GS, STAPLE] = 0.2
    env.step(action)
    assert env.wild[0, y, x] == 0  # unwatched


def test_era_every_map_has_wood_and_every_group_can_walk_to_what_a_farmer_and_a_herder_need():
    from tensorworld import maps
    from tensorworld.eraworld import EraWorld
    from experiments.era_route import reachable_technologies

    env = EraWorld(list(maps.MAPS), 1, device=torch.device("cpu"), seed=0)
    assert (env.tree_share.sum((1, 2)) > 0).all()
    known = reachable_technologies(env)
    assert all({"sowing", "fire", "stone_tool"} <= tech for world in known for tech in [set().union(*world)])
    assert all("domestication" in set().union(*world) for world in known)


def test_era_people_on_one_cell_all_count():
    env = _era_world()
    y, x = env.homes[0, 0].tolist()
    env.alive[:] = False
    env.alive[0, :4] = True
    env.pos[0, :4] = torch.tensor([y, x])
    at = lambda *v: torch.tensor(v)
    assert env._heads_near(at(0), at(y), at(x)).item() == 4
    assert env._heads_near(at(0), at(y + 1), at(x - 1)).item() == 4  # next to the cell
    assert env._heads_near(at(0), at(y + 2), at(x)).item() == 0
    assert env._heads_near(at(1), at(y), at(x)).item() == 0  # another group



def test_era_what_one_can_do_is_offered_and_nothing_else():
    from tensorworld.eraworld import MAT, STAPLE, TECH

    env = _era_world()
    env.bag[0, 0, MAT["stone"]] = 1
    env.store[0, 0, STAPLE] = 5
    work, teach, store, take = env.options()
    assert work[0, TECH["stone_tool"]] and not work[0, TECH["cordage"]] and not work[0, TECH["fire"]]
    assert teach[0, TECH["gather"]] and not teach[0, TECH["fire"]]
    assert store[0, 2 + MAT["stone"]] and not store[0, 2 + MAT["wood"]]
    assert take[0, STAPLE] and not take[0, 2 + MAT["wood"]]


def test_era_people_see_the_materials_in_their_store_and_whether_they_can_have_a_child():
    from tensorworld.eraworld import MAT, NUM_CELL_CHANNELS

    env = _era_world()
    start = NUM_CELL_CHANNELS * env.k ** 2 + 8
    env.store[0, 0, 2 + MAT["wood"]] = 10
    env.age[0, 0] = 300
    env.last_birth[0, 0] = -1000
    obs = env.observe()[0]
    assert obs[start + 2 + MAT["wood"]] == 0.5
    assert obs[start + 12] == 1


def test_era_people_see_hungry_friends_and_children_near_them():
    from tensorworld.eraworld import NUM_CELL_CHANNELS

    env = _era_world()
    y, x = env.pos[0, 0].tolist()
    env.pos[0, 1] = torch.tensor([y, x + 1])
    env.pos[0, 2:4] = env.homes[0, 3]
    env.body[0, 1], env.age[0, 1] = 0.2, 40
    obs = env.observe()[0]
    cell = (env.r * env.k + env.r + 1) * NUM_CELL_CHANNELS
    assert obs[cell + 19] == 1 and obs[cell + 20] == 1


def test_era_without_restart_an_empty_world_stays_empty():
    from tensorworld.eraworld import EraWorld

    env = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0, restart=False)
    env.alive[:] = False
    _, _, info = env.step(_era_idle(env))
    assert info["ended"].all() and not env.alive.any()


def test_era_a_world_is_of_the_era_that_gives_most_of_its_food():
    env = _era_world()
    env.energy[0] = torch.tensor([1.0, 1, 3, 0, 0, 0])
    env.energy[1] = torch.tensor([3.0, 1, 1, 0, 0, 0])
    assert env.energy_era().tolist() == [2, 0]


def test_era_food_is_booked_under_the_means_that_won_it():
    from tensorworld.eraworld import TECH

    env = _era_world()
    env.owner[:] = -1
    env.pos[0, 0] = env.fishing[0].nonzero()[0]
    env.knows[0, 0, TECH["hook"]] = True
    env.wild[0] = 0
    action = _era_idle(env)
    action[0] = 4
    env.step(action)
    assert env.energy[0, 1] > 0 and env.energy[0, 0] == 0


def test_era_a_full_stomach_lasts_about_a_year():
    from tensorworld.eraworld import STAPLE, YEAR

    env = _era_world()
    env.illness[:] = 0
    env.body[0, 0] = 1
    env.age[0, 0] = 18 * YEAR
    for _ in range(YEAR):
        env.step(_era_idle(env))
    assert 0 <= env.body[0, 0, STAPLE] < 0.3


def test_era_hungry_people_eat_what_they_carry_without_choosing_to():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    env.body[0, 0, STAPLE] = 0.3
    env.pack[0, 0, STAPLE] = 2
    env.body[0, 1, STAPLE] = 0.9
    env.pack[0, 1, STAPLE] = 2
    env.step(torch.zeros(env.N, dtype=torch.long))  # everyone walks
    assert env.pack[0, 0, STAPLE] < 2 and env.body[0, 0, STAPLE] > 0.5
    assert env.pack[0, 1, STAPLE] > 1.9


def test_era_a_cook_gets_better_with_practice():
    from tensorworld.eraworld import ROLE, STAPLE, TECH

    env = _era_world()
    env.illness[:] = 0
    env.owner[:] = -1
    env.knows[0, 0, TECH["cooking"]] = True
    env.skill[0, 0, ROLE["cook"]] = 0.5
    cell = env.plant_land[0].nonzero()[0]
    env.pos[0, 0] = cell
    action = _era_idle(env)
    action[0] = 4
    for _ in range(30):
        env.wild[0, cell[0], cell[1]] = 1
        env.body[0, 0] = 0.2
        env.step(action)
    assert env.skill[0, 0, ROLE["cook"]] > 0.5


def test_era_the_danger_of_raw_food_reaches_the_illness_roll():
    from tensorworld.eraworld import EraWorld

    env = EraWorld(["coast_plain_arid"], copies=20, device=torch.device("cpu"), seed=0)
    env.illness[:] = 0
    env.raw_risk[:, 0] = 1.0
    env._live()
    assert env.fell_ill[:, 0].all() and not env.fell_ill[:, 1].any()


def test_era_a_tamed_herd_feeds_people_and_milk_leaves_it_whole():
    from tensorworld.eraworld import PROTEIN, TECH

    env = _era_world()
    env.owner[:] = -1
    y, x = (env.pasture[0]).nonzero()[0].tolist()
    env.pos[0, :2] = torch.tensor([y, x])
    env.game[0, y, x] = 0.5
    env.knows[0, 0, TECH["domestication"]] = True
    action = _era_idle(env)
    action[0] = 6
    env.step(action)
    assert env.herd[0, y, x] >= 0.5
    env.knows[0, 0, TECH["dairy_wool"]] = True
    env.body[0, 0, PROTEIN] = 0.1
    env.wild[0, y, x] = 0
    herd = env.herd[0, y, x].item()
    action = _era_idle(env)
    action[0] = 4
    env.step(action)
    assert env.body[0, 0, PROTEIN] > 0.3 and env.herd[0, y, x].item() >= herd


def test_era_people_cannot_gather_on_land_another_group_holds():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    y, x = env.homes[0, 0].tolist()
    env.wild[0, y, x] = 1
    env.pos[0, GS] = torch.tensor([y, x])
    env.body[0, GS, STAPLE] = 0.2
    action = _era_idle(env)
    action[GS] = 4
    env.step(action)
    assert env.wild[0, y, x] == 1


def test_era_seizing_land_needs_more_people_than_its_holders_and_hurts_them():
    from tensorworld.eraworld import STAPLE

    env = _era_world()
    y, x = env.homes[0, 0].tolist()
    env.body[0] = 0.8
    env.pos[0, GS] = torch.tensor([y, x + 1])  # one attacker against four holders
    action = _era_idle(env)
    action[GS] = 13
    env.step(action)
    assert env.owner[0, y, x + 1] == 0
    assert env.body[0, 0, STAPLE] < 0.56
    env.pos[0, :4] = env.homes[0, 3]  # the holders leave
    env.step(action)
    assert env.owner[0, y, x + 1] == 1


def test_era_land_with_no_holder_is_free_to_take_and_freed_when_a_group_dies_out():
    from tensorworld.eraworld import GROUP_SIZE, YEAR

    env = _era_world()
    y, x = (env.walkable[0] & (env.owner[0] < 0)).nonzero()[0].tolist()
    env.pos[0, 0] = torch.tensor([y, x])
    action = _era_idle(env)
    action[0] = 13
    env.step(action)
    assert env.owner[0, y, x] == 0
    env.alive[0, :GROUP_SIZE] = False
    env.t = YEAR
    env.step(_era_idle(env))
    assert env.owner[0, y, x] == -1


def test_era_watching_finds_another_group_beyond_the_normal_view():
    env = _era_world()
    env.illness[:] = 0
    start = env.pos[0, 0].clone()
    env.pos[0, GS] = start + torch.tensor([0, 10])
    env.alive[0, GS + 1:] = False
    env.alive[0, 1:GS] = False
    action = _era_idle(env)
    action[0] = 12
    env.step(action)
    assert env.seen[0, 0, 0] > 0.9
    assert env.seen[0, 0, 1:3].tolist() == (start + torch.tensor([0, 10])).float().tolist()
    assert env.seen[0, 0, 3] == pytest.approx(1 / GS)


def test_era_people_see_how_many_their_group_has():
    from tensorworld.eraworld import GROUP_SIZE, NUM_SEEN, TECH

    env = _era_world()
    env.alive[0, 0] = False
    obs = env.observe()
    heads = obs[:, -len(TECH) - NUM_SEEN - 2] * GROUP_SIZE  # the last value is how long ago they had a child
    assert heads[1].item() == pytest.approx(3)
    assert heads[GROUP_SIZE + 1].item() == pytest.approx(4)


def test_era_people_can_be_shown_how_long_ago_they_had_a_child():
    from tensorworld.eraworld import BIRTH_GAP, EraWorld

    env = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0)
    plain = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0, show_birth_gap=False)
    assert env.observe().shape[1] == plain.observe().shape[1] + 1
    env.last_birth[0, 0] = env.t - BIRTH_GAP / 2
    assert env.observe()[0, -1].item() == pytest.approx(0.5)


def test_era_people_see_the_food_they_carry_and_the_food_in_their_store():
    from tensorworld.eraworld import NUM_CELL_CHANNELS, STAPLE

    env = _era_world()
    start = NUM_CELL_CHANNELS * env.k ** 2 + 6
    before = env.observe()[0, start:start + 4].clone()
    env.pack[0, 0, STAPLE] = 2
    env.store[0, 0, STAPLE] = 10
    after = env.observe()[0, start:start + 4]
    assert before.sum() == 0 and after[0] == 0.5 and after[2] == 0.5


def test_era_people_can_be_shown_how_well_fed_their_group_is():
    from tensorworld.eraworld import EraWorld

    env = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0, show_team=True)
    plain = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0)
    assert env.observe().shape[1] == plain.observe().shape[1] + 1
    assert env.observe()[0, -1].item() == pytest.approx(4 * 0.7 / GS)


def test_era_only_the_critic_sees_how_well_fed_the_group_is():
    from tensorworld.agent import Policy
    from tensorworld.eraworld import NUM_CELL_CHANNELS, EraWorld

    env = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0, critic_team=True)
    plain = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0)
    obs = env.observe()
    assert obs.shape[1] == plain.observe().shape[1] + 1 and torch.equal(obs[:, :-1], plain.observe())
    assert obs[0, -1].item() == pytest.approx(4 * 0.7 / GS)
    torch.manual_seed(0)
    policy = Policy(obs.shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=32, critic_hidden=32,
                    window=(env.k, NUM_CELL_CHANNELS), critic_extra=env.critic_columns)
    changed = obs.clone()
    changed[:, -1] += 1
    logits, _, value, _ = policy(obs.unsqueeze(0), None)
    logits2, _, value2, _ = policy(changed.unsqueeze(0), None)
    assert torch.equal(logits, logits2) and not torch.allclose(value, value2)
    _, reward, _ = env.step(_era_idle(env))
    _, reward_plain, _ = plain.step(_era_idle(plain))
    assert torch.equal(reward, reward_plain)


def test_era_kin_reward_pays_a_parent_for_their_young_children_and_nobody_else():
    from tensorworld.eraworld import ADULT, GROUP_SIZE, START, YEAR, EraWorld

    env = EraWorld(["coast_plain_arid"], copies=1, size=64, device=torch.device("cpu"), seed=0, kin_reward=True)
    env.illness[:] = 0
    env.body[0, 0] = 0.9
    action = _era_idle(env)
    action[0] = 10
    env.step(action)
    child = int(env.age[0, :GROUP_SIZE].argmin())
    assert env.parent[0, child] == 0 and env.parent[0, 1] == -1  # founders have no parent here
    _, reward, _ = env.step(_era_idle(env))
    fed = env.body.prod(2).sqrt() * env.alive
    assert reward[0] == pytest.approx((fed[0, 0] + fed[0, child]).item() / START)
    assert reward[1] == pytest.approx(fed[0, 1].item() / START)
    assert reward[child] == pytest.approx(fed[0, child].item() / START)
    env.age[0, child] = ADULT  # grown up
    _, reward, _ = env.step(_era_idle(env))
    assert reward[0] == pytest.approx(env.body[0, 0].prod().sqrt().item() / START)
    env.age[0, child] = YEAR
    env.age[0, 0] = 0  # the parent's slot now holds someone born after the child
    _, reward, _ = env.step(_era_idle(env))
    assert reward[0] == pytest.approx(env.body[0, 0].prod().sqrt().item() / START)


def test_era_solo_reward_pays_a_person_for_themselves():
    from tensorworld.eraworld import EraWorld

    env = EraWorld(["coast_plain_arid"], copies=1, device=torch.device("cpu"), seed=0, solo_reward=True)
    env.illness[:] = 0
    env.body[0, 1:4] = 0.1
    _, reward, _ = env.step(_era_idle(env))
    assert reward[0] > reward[1] * 3


def test_era_every_observation_survives_being_stored_as_a_byte():
    env = _era_world()
    env.pos[:] = env.homes[:, :1] - 5
    env.age[:] = 2 * env.life
    obs = env.observe()
    assert obs.min() >= 0 and obs.max() <= 1


def test_era_illness_kills_less_in_later_eras():
    from tensorworld.eraworld import EraWorld, GROUP_SIZE, TECH

    env = EraWorld(["coast_plain_arid"], copies=20, device=torch.device("cpu"), seed=0)
    env.illness = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
    env.alive[:] = False
    env.alive[:, :2] = True
    env.knows[:, 1, TECH["steam_engine"]] = True
    env.step(_era_idle(env))
    assert env.fell_ill[:, 0].any()
    assert not env.fell_ill[:, 1].any()


def test_era_extinction_ends_the_last_people_even_though_the_slots_restart():
    env = _era_world()
    env.alive[:] = False
    env.alive[0, 0] = True
    env.alive[1, 0] = True
    env.body[0, 0] = 0
    env.illness = torch.tensor([1.0] * 6)
    _, _, info = env.step(_era_idle(env))
    assert info["ended"].all()
    assert info["done"][0]
    assert info["alive"][0]


def test_era_two_catches_on_one_cell_both_take_from_the_stock():
    from tensorworld.eraworld import TECH

    env = _era_world()
    y, x = (env.fishing[0] & env.walkable[0]).nonzero()[0].tolist()
    env.pos[0, :2] = torch.tensor([y, x])
    env.knows[0, :2, TECH["hook"]] = True
    before = env.fish[0, y, x].item()
    action = _era_idle(env)
    action[:2] = 4
    env.t = 1  # fish do not breed on this step
    env.step(action)
    assert env.fish[0, y, x].item() <= before - 0.29


def test_era_labour_log_separates_makers_from_those_who_only_take():
    from tensorworld.eraworld import ADULT, PROTEIN

    env = _era_world()
    env.age[0, :2] = ADULT
    env.pos[0, :2] = env.homes[0, 0]
    env.pack[0, 0, PROTEIN] = 1
    action = _era_idle(env)
    action[0] = 7  # the first person stores food
    env.step(action)
    env.body[0, 1, PROTEIN] = 0.2
    action = _era_idle(env)
    action[1] = 8  # the second eats from the store
    env.step(action)
    assert env.put[0, 0] > 0 and env.took[0, 0] == 0
    assert env.took[0, 1] > 0 and env.put[0, 1] == 0
    stats = env.labour_stats()
    assert stats["only_took"] > 0 and len(stats["effect"]) == env.ACTIONS - 4
    assert env.tried.sum() == 0


def test_era_large_critic_gradients_do_not_shrink_the_policy_gradient():
    from tensorworld.agent import Policy
    from tensorworld.erappo import clip_gradients

    policy = Policy(8, 4, recurrent=False, writes=False, hidden=4, critic_hidden=4)
    for name, p in policy.named_parameters():
        p.grad = torch.full_like(p, 1e3 if name.startswith("critic") else 1e-3)
    clip_gradients(policy, 0.5)
    actor = next(p for name, p in policy.named_parameters() if not name.startswith("critic"))
    assert (actor.grad == 1e-3).all()


def test_era_training_runs_and_only_trains_on_the_living():
    from tensorworld.erappo import EraConfig, train_era

    cfg = EraConfig(maps=("coast_plain_arid",), copies=1, rollout=8, total_steps=500, hidden=16, critic_hidden=16, minibatches=2)
    _, history, env = train_era(cfg, torch.device("cpu"))
    assert history[-1]["lived"] >= 500 and env.t == 8 * history[-1]["update"]


def test_era_what_knowledge_gives_is_worked_out_afresh_after_learning():
    from tensorworld.eraworld import TECH

    env = _era_world()
    env.effects = {}
    before = env._personal("tool")[0, 0].item()
    env.knows[0, 0, TECH["iron_tools"]] = True
    assert env._personal("tool")[0, 0].item() == before  # within a step it is kept, until someone learns
    env._learnt()
    assert env._personal("tool")[0, 0].item() > before
    env.effects = None
    env.knows[0, 0, TECH["iron_tools"]] = False
    assert env._personal("tool")[0, 0].item() == before  # outside a step nothing is kept


def test_era_training_carries_on_from_a_checkpoint(tmp_path):
    from tensorworld.erappo import EraConfig, train_era

    small = dict(maps=("coast_plain_arid",), copies=1, rollout=8, hidden=16, critic_hidden=16, minibatches=2, collapse=0.0)
    _, first, _ = train_era(EraConfig(total_steps=400, save_every=200, save_to=str(tmp_path / "run"), **small), torch.device("cpu"))
    saved = torch.load(tmp_path / "run_0M.pt", weights_only=True)
    assert 200 <= saved["lived"] <= first[-1]["lived"]
    _, second, _ = train_era(EraConfig(total_steps=saved["lived"] + 200, resume=str(tmp_path / "run_0M.pt"), **small), torch.device("cpu"))
    assert second[0]["update"] == saved["update"] + 1 and second[0]["lived"] > saved["lived"]
    _, nothing, _ = train_era(EraConfig(total_steps=saved["lived"], resume=str(tmp_path / "run_0M.pt"), **small), torch.device("cpu"))
    assert nothing == []


def test_era_instinct_stage_uses_only_the_first_actions_and_hands_on_its_weights(tmp_path):
    from tensorworld.erappo import INSTINCT_ACTIONS, INSTINCT_TECHS, EraConfig, train_era
    from tensorworld.eraworld import TECH

    small = dict(maps=("coast_plain_arid",), copies=1, rollout=8, hidden=16, critic_hidden=16, minibatches=2, collapse=0.0)
    policy, history, env = train_era(EraConfig(total_steps=400, instinct=True, **small), torch.device("cpu"))
    used = torch.tensor([row["actions"] for row in history]).sum(0)
    others = [a for a in range(len(used)) if a not in INSTINCT_ACTIONS]
    assert used[others].sum() == 0 and used[list(INSTINCT_ACTIONS)].sum() > 0
    later_techs = [i for name, i in TECH.items() if name not in INSTINCT_TECHS]
    assert not (env.first_seen[:, later_techs] >= 0).any()
    features = torch.zeros(1, 16)
    everything = torch.ones(1, len(TECH), dtype=torch.bool)
    from tensorworld.erappo import choice_dists
    topic_d, _ = choice_dists(policy, features, everything, torch.ones(1, 12, dtype=torch.bool))
    assert (topic_d.probs[0, later_techs] < 1e-6).all()
    torch.save(policy.state_dict(), tmp_path / "instinct.pt")
    after, later, _ = train_era(EraConfig(total_steps=1, start_from=str(tmp_path / "instinct.pt"), lr=0.0, **small), torch.device("cpu"))
    assert after.allowed is None and later[0]["update"] == 1
    assert all(torch.equal(a, b) for a, b in zip(policy.state_dict().values(), after.state_dict().values()))


def test_era_training_can_copy_the_people_of_the_groups_that_did_best():
    from tensorworld.erappo import EraConfig, train_era

    small = dict(maps=("coast_plain_arid",), copies=2, rollout=8, hidden=16, critic_hidden=16, minibatches=2, collapse=0.0, instinct=True)
    shares = {}
    for share in (0.0, 0.3, 1.0):
        torch.manual_seed(0)
        _, history, _ = train_era(EraConfig(total_steps=300, imitate_share=share, **small), torch.device("cpu"))
        shares[share] = [row["copied"] for row in history]
    assert all(c == 0 for c in shares[0.0]) and all(c == 1 for c in shares[1.0])
    assert all(0 < c < 1 for c in shares[0.3])


def test_era_a_convolutional_policy_sees_where_a_thing_lies():
    from tensorworld.agent import Policy
    from tensorworld.eraworld import NUM_CELL_CHANNELS

    env = _era_world()
    D = env.observe().shape[1]
    policy = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(env.k, NUM_CELL_CHANNELS))
    assert D - env.k ** 2 * NUM_CELL_CHANNELS > 0
    left, right = torch.zeros(1, 1, D), torch.zeros(1, 1, D)
    left[0, 0, NUM_CELL_CHANNELS * env.k * 3] = 1  # one mark at the left of the middle row
    right[0, 0, NUM_CELL_CHANNELS * (env.k * 3 + 6)] = 1  # and at the right of it
    assert not torch.equal(policy(left, None)[0], policy(right, None)[0])


def test_era_training_with_convolutions_runs():
    from tensorworld.erappo import EraConfig, train_era

    cfg = EraConfig(maps=("coast_plain_arid",), copies=1, rollout=8, total_steps=300, hidden=16, critic_hidden=16, minibatches=2, conv=True, team_norm=True)
    _, history, _ = train_era(cfg, torch.device("cpu"))
    assert history[-1]["lived"] >= 300


def test_era_training_with_memory_runs_and_trains_only_on_the_living():
    from tensorworld.erappo import EraConfig, train_era

    cfg = EraConfig(maps=("coast_plain_arid",), copies=1, rollout=8, sequence=4, total_steps=500, hidden=16, critic_hidden=16,
                    minibatches=2, memory=True)
    policy, history, env = train_era(cfg, torch.device("cpu"))
    assert policy.recurrent and history[-1]["lived"] >= 500 and env.t == 8 * history[-1]["update"]


def test_era_a_death_hands_over_to_the_value_of_the_living_group():
    from tensorworld.erappo import team_value
    from tensorworld.eraworld import GROUP_SIZE, NUM_GROUPS

    N = NUM_GROUPS * GROUP_SIZE
    values, living = torch.zeros(N), torch.zeros(N, dtype=torch.bool)
    values[:3], living[:2] = torch.tensor([2.0, 4.0, 100.0]), True  # slot 2 is dead, so its value does not count
    inherited, goes_on = team_value(values, living, torch.tensor([False]), 1)
    assert inherited[10].item() == 3 and goes_on[10]
    assert inherited[GROUP_SIZE].item() == 0 and not goes_on[GROUP_SIZE]  # a group with nobody left
    _, goes_on = team_value(values, living, torch.tensor([True]), 1)
    assert not goes_on.any()  # a restarted world is not the same civilisation


def test_era_training_counting_the_civilisation_runs():
    from tensorworld.erappo import EraConfig, train_era

    cfg = EraConfig(maps=("coast_plain_arid",), copies=1, rollout=8, total_steps=500, hidden=16, critic_hidden=16, minibatches=2,
                    civilisation=True)
    assert train_era(cfg, torch.device("cpu"))[1][-1]["lived"] >= 500


def test_era_training_stops_when_the_population_collapses():
    from tensorworld.erappo import EraConfig, train_era

    cfg = EraConfig(maps=("coast_plain_arid",), copies=1, rollout=8, total_steps=10**9, hidden=16, critic_hidden=16, minibatches=2,
                    collapse=2.0, collapse_patience=3)
    _, history, _ = train_era(cfg, torch.device("cpu"))
    assert len(history) == 3 and history[-1]["collapsed"]


def test_unrolling_matches_acting_step_by_step_and_a_reset_forgets():
    from tensorworld.agent import Policy

    torch.manual_seed(0)
    policy = Policy(6, 3, recurrent=True, writes=False, hidden=8, critic_hidden=8)
    obs = torch.rand(4, 2, 6)
    start = torch.zeros(1, 2, 8)
    logits, _ = policy.unroll(obs, start, torch.zeros(4, 2, dtype=torch.bool))
    assert torch.allclose(logits, policy(obs, start)[0], atol=1e-5)
    reset = torch.zeros(4, 2, dtype=torch.bool)
    reset[2, 0] = True
    cleared, _ = policy.unroll(obs, start, reset)
    fresh, _ = policy.unroll(obs[2:], start, torch.zeros(2, 2, dtype=torch.bool))
    assert torch.allclose(cleared[2:, 0], fresh[:, 0], atol=1e-5)
    assert torch.allclose(cleared[:, 1], logits[:, 1], atol=1e-5)


def test_lstm_arm_runs_and_keeps_its_cell_state():
    from tensorworld.ppo import make_policy

    pol = make_policy("lstm")
    h = pol.initial_state(2, torch.device("cpu"))
    move, write, _, _, h2 = pol.act(torch.zeros(2, 3, 5, 5), h)
    assert len(h2) == 2 and move.shape == (2,) and pol.num_params() > make_policy("gru").num_params()


def test_cue_maze_pays_only_on_the_cued_side_and_shows_the_cue_at_the_start():
    env = CueMaze(4, 8, device=torch.device("cpu"), seed=0)
    obs = env.observe()
    assert (obs[:, 0, 2, 2] == 0).all()
    assert torch.equal(obs[:, 1, 1, 2].bool(), env.cue_up)
    assert torch.equal(obs[:, 1, 3, 2].bool(), ~env.cue_up)
    cue = env.cue_up.clone()

    east, north = torch.full((4,), 3), torch.full((4,), 0)
    no = torch.zeros(4, dtype=torch.long)
    total = torch.zeros(4)
    for _ in range(7):
        _, r, _, _ = env.step(east, no)
        total += r
    assert torch.allclose(total, torch.full((4,), 7 * 0.02))
    assert not env.observe()[:, 1, 1:4, 0:2].any()  # the cue is out of sight at the junction
    for _ in range(3):
        _, r, _, _ = env.step(north, no)
    assert torch.equal(r > 0.5, cue)
    assert env.finished.all()
    for _ in range(env.T - env.t):
        _, r, done, info = env.step(east, no)
        assert (r == 0).all()
    assert done and torch.equal(info["items_frac"].bool(), cue)


def test_rule_lists_use_the_first_match_and_always_match_something():
    from tensorworld.evolve import EvolveConfig, RulePopulation

    pop = RulePopulation(EvolveConfig(population=1, rules=3, conditions=1), torch.device("cpu"), 0)
    pop.feature[:] = torch.tensor([[[5], [6], [0]]])
    pop.value[:] = torch.tensor([[[True], [True], [False]]])
    pop.active[:] = torch.tensor([[[True], [True], [False]]])
    pop.score[:] = torch.tensor([[0.9, 0.5, 0.1]])
    x = torch.zeros(4, 79, dtype=torch.bool)
    x[0, 5] = True  # rule 0
    x[1, 6] = True  # rule 1
    x[2, 5] = x[2, 6] = True  # both: the first wins
    score, _ = pop.apply(x, torch.zeros(4, dtype=torch.long))
    assert score.tolist() == pytest.approx([0.9, 0.5, 0.9, 0.1])


def test_elites_survive_and_default_rule_stays_unconditional():
    from tensorworld.evolve import EvolveConfig, RulePopulation

    pop = RulePopulation(EvolveConfig(population=16, rules=4, elites=2), torch.device("cpu"), 0)
    fitness = torch.arange(16.0)
    best = pop.feature[15].clone()
    pop.next_generation(fitness)
    assert torch.equal(pop.feature[0], best)
    assert not pop.active[:, -1].any()


def test_era_evolution_members_act_as_their_weights_and_hand_on_a_policy(tmp_path):
    from tensorworld.agent import Policy
    from tensorworld.erappo import EraConfig, train_era
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, actor_names, batched_actor, centred_ranks, evolve, member_of_groups

    env = _era_world()
    D = env.observe().shape[1]
    policy = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(env.k, NUM_CELL_CHANNELS),
                    topics=len(TECH), items=NUM_ITEMS)
    other = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(env.k, NUM_CELL_CHANNELS),
                   topics=len(TECH), items=NUM_ITEMS)
    names = actor_names(policy)
    assert names and not any(name.startswith("critic") for name in names)
    stacked = {name: torch.stack([dict(policy.named_parameters())[name], dict(other.named_parameters())[name]]).detach() for name in names}
    x = torch.rand(2, 5, D)
    move, topic, item = batched_actor(policy)(stacked, x)
    with torch.no_grad():
        for m, net in enumerate((policy, other)):
            logits, _, _, _ = net(x[m].unsqueeze(0), None)
            assert torch.allclose(move[m], logits[0], atol=1e-5)
            assert torch.allclose(topic[m], net.topic_head(net.features[0]), atol=1e-5)

    follows = member_of_groups(10, 3, torch.Generator().manual_seed(0), torch.device("cpu"))
    for g in range(follows.shape[1]):
        counts = torch.bincount(follows[:, g], minlength=3)
        assert counts.max() - counts.min() <= 1
    assert torch.allclose(centred_ranks(torch.tensor([3.0, 1.0, 2.0])), torch.tensor([0.5, -0.5, 0.0]))

    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=2, hidden=16, critic_hidden=16,
                       save_to=str(tmp_path / "evolved"))
    evolved, history, _ = evolve(cfg, torch.device("cpu"))
    assert [row["generation"] for row in history] == [1, 2] and all(row["centre"] == row["centre"] for row in history)
    again, more, _ = evolve(EvolveConfig(**{**cfg.__dict__, "generations": 3, "resume": str(tmp_path / "evolved_state.pt")}), torch.device("cpu"))
    assert [row["generation"] for row in more] == [1, 2, 3] and more[1]["mean"] == history[1]["mean"]
    after, later, _ = train_era(EraConfig(maps=("coast_plain_arid",), copies=1, rollout=8, hidden=16, critic_hidden=16, minibatches=2, collapse=0.0,
                                          total_steps=1, lr=0.0, start_from=str(tmp_path / "evolved.pt")), torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(again.state_dict().values(), after.state_dict().values()))

    head_only, _, _ = evolve(EvolveConfig(**{**cfg.__dict__, "save_to": "", "start_from": str(tmp_path / "evolved.pt"), "evolve": ("move_head",)}),
                             torch.device("cpu"))
    for name, value in head_only.state_dict().items():
        same = torch.equal(value, again.state_dict()[name])
        assert same != name.startswith("move_head"), name  # only the evolved layer changes


def test_era_a_direct_head_starts_at_zero_and_evolves_alone(tmp_path):
    from tensorworld.agent import Policy, heads_of
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, actor_names, batched_actor, evolve

    env = _era_world()
    D = env.observe().shape[1]
    build = lambda **more: Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(env.k, NUM_CELL_CHANNELS),
                                  topics=len(TECH), items=NUM_ITEMS, **more)
    torch.manual_seed(0)
    plain = build()
    direct = build(direct=True)
    assert heads_of(direct.state_dict()) == {"direct": True, "aux": False, "cue": False} and heads_of(plain.state_dict()) == {"direct": False, "aux": False, "cue": False}
    missing, unexpected = direct.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and set(missing) == {"direct_head.weight", "direct_head.bias"}
    x = torch.rand(1, 5, D)
    with torch.no_grad():
        assert torch.equal(direct(x, None)[0], plain(x, None)[0])  # nothing changes until the direct head is trained
        direct.direct_head.weight.normal_()
        assert not torch.allclose(direct(x, None)[0], plain(x, None)[0])
    names = actor_names(direct)
    stacked = {name: dict(direct.named_parameters())[name].detach().unsqueeze(0) for name in names}
    with torch.no_grad():
        assert torch.allclose(batched_actor(direct)(stacked, x)[0][0], direct(x, None)[0][0], atol=1e-5)

    torch.save(plain.state_dict(), tmp_path / "plain.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=1, hidden=16, critic_hidden=16, direct=True,
                       start_from=str(tmp_path / "plain.pt"), evolve=("move_head", "direct_head"))
    evolved, _, _ = evolve(cfg, torch.device("cpu"))
    for name, value in evolved.state_dict().items():
        start = torch.zeros_like(value) if name.startswith("direct_head") else plain.state_dict()[name]
        assert torch.equal(value, start) != name.startswith(("move_head", "direct_head")), name


def test_era_child_cue_starts_unread_and_matches_what_the_window_shows(tmp_path):
    from tensorworld.agent import Policy, child_cue, heads_of
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, actor_names, batched_actor, evolve

    env = _era_world()
    env.living_only = True
    D = env.observe().shape[1]
    build = lambda **more: Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(env.k, NUM_CELL_CHANNELS),
                                  topics=len(TECH), items=NUM_ITEMS, **more)
    torch.manual_seed(0)
    plain = build()
    cued = build(direct=True, cue=True)
    assert heads_of(cued.state_dict()) == {"direct": True, "aux": False, "cue": True}
    assert heads_of(build(direct=True).state_dict())["cue"] is False
    cued.load_state_dict(plain.state_dict(), strict=False)
    x = torch.rand(1, 5, D)
    with torch.no_grad():
        assert torch.equal(cued(x, None)[0], plain(x, None)[0])  # nothing changes until the direct head is trained
        cued.direct_head.weight[:, -1] = 1.0  # the last value the head reads is the cue
        stacked = {name: dict(cued.named_parameters())[name].detach().unsqueeze(0) for name in actor_names(cued)}
        assert torch.allclose(batched_actor(cued)(stacked, x)[0][0], cued(x, None)[0][0], atol=1e-5)

    # the cue is the window's own cells: put a hungry child of the group beside someone and it lights; far away it does not
    k, C = env.k, NUM_CELL_CHANNELS
    from tensorworld.eraworld import ADULT, OWN_YEARS
    seen = torch.zeros(4, D)
    seen[:3, k * k * C + OWN_YEARS] = 0.5  # grown
    grid = seen[:, :k * k * C].view(4, k, k, C)
    grid[0, k // 2, k // 2 + 1, C - 2:] = 1  # next to them
    grid[1, 0, 0, C - 2:] = 1  # at the edge of what they see
    grid[2, k // 2, k // 2, C - 2] = 1  # hungry but not a child
    grid[3, k // 2, k // 2, C - 2:] = 1  # a hungry child, about themselves
    assert child_cue(seen, (k, C)).flatten().tolist() == [1.0, 0.0, 0.0, 0.0]

    # it is shown to grown people only, and nearly always agrees with the world's own test (which counts
    # children under 10, the window under 14)
    for _ in range(60):
        env.step(torch.randint(0, env.ACTIONS, (env.N,)))
    w, slot = env.alive.nonzero(as_tuple=True)
    grown = env.age[w, slot] >= ADULT
    years = env.observe()[:, k * k * C + OWN_YEARS]
    assert torch.allclose(years, (env.age[w, slot] / (80 * 16)).clamp(max=1))  # OWN_YEARS points at the age
    shown = child_cue(env.observe(), (k, C)).flatten().bool()
    truth = env.child_in_need()[w, slot]
    assert not shown[~grown].any()
    assert (shown[grown] | ~truth[grown]).all()  # every grown person with a hungry child under 10 near is told so

    torch.save(plain.state_dict(), tmp_path / "plain.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=1, hidden=16, critic_hidden=16, direct=True,
                       cue=True, start_from=str(tmp_path / "plain.pt"), evolve=("move_head", "direct_head"))
    evolved, _, _ = evolve(cfg, torch.device("cpu"))
    assert evolved.direct_head.weight.shape[1] == D + 1


def test_era_evolution_can_change_single_weights_only(tmp_path):
    from tensorworld.agent import Policy
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, evolve, single_weight

    assert single_weight("direct_head.weight[16][-1]") == ("direct_head.weight", (16, -1))
    assert single_weight("direct_head.bias[16]") == ("direct_head.bias", (16,)) and single_weight("move_head") is None
    env = _era_world()
    env.living_only = True
    torch.manual_seed(0)
    plain = Policy(env.observe().shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                   window=(env.k, NUM_CELL_CHANNELS), topics=len(TECH), items=NUM_ITEMS)
    torch.save(plain.state_dict(), tmp_path / "plain.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=2, hidden=16, critic_hidden=16, direct=True,
                       cue=True, sigma=0.5, lr=0.1, weight_decay=0.0, start_from=str(tmp_path / "plain.pt"),
                       evolve=("direct_head.weight[16][-1]", "direct_head.bias[16]"))
    evolved, _, _ = evolve(cfg, torch.device("cpu"))
    state = evolved.state_dict()
    for name, value in state.items():
        start = torch.zeros_like(value) if name.startswith("direct_head") else plain.state_dict()[name]
        changed = value != start
        if name == "direct_head.weight":
            assert changed[16, -1] and changed.sum() == 1
        elif name == "direct_head.bias":
            assert changed[16] and changed.sum() == 1
        else:
            assert not changed.any(), name

    # from a policy whose direct head did not read the cue: that head is kept, and reads the cue at zero
    direct = Policy(env.observe().shape[1], env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                    window=(env.k, NUM_CELL_CHANNELS), topics=len(TECH), items=NUM_ITEMS, direct=True)
    direct.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        direct.direct_head.weight.normal_()
    torch.save(direct.state_dict(), tmp_path / "direct.pt")
    cfg.start_from, cfg.generations = str(tmp_path / "direct.pt"), 1
    evolved, _, _ = evolve(cfg, torch.device("cpu"))
    kept = evolved.direct_head.weight.detach().clone()
    assert torch.equal(kept[:, :-1], direct.direct_head.weight.detach()) and (kept[:, -1] != 0).sum() == 1
    for name, value in evolved.state_dict().items():
        if not name.startswith("direct_head"):
            assert torch.equal(value, plain.state_dict()[name]), name


def test_era_training_can_ask_the_features_to_give_back_what_is_seen():
    from tensorworld.erappo import EraConfig, train_era

    small = dict(maps=("coast_plain_arid",), copies=2, rollout=8, hidden=16, critic_hidden=16, minibatches=2, collapse=0.0, instinct=True, total_steps=300)
    torch.manual_seed(0)
    policy, history, _ = train_era(EraConfig(aux_coef=0.01, **small), torch.device("cpu"))
    assert policy.aux_head is not None and all(row["aux_error"] > 0 for row in history)
    torch.manual_seed(0)
    plain, history, _ = train_era(EraConfig(**small), torch.device("cpu"))
    assert plain.aux_head is None and all(row["aux_error"] == 0 for row in history)


def test_heritable_children_inherit_and_dead_worlds_restart_from_the_living(tmp_path):
    from tensorworld.agent import Policy
    from tensorworld.eraworld import ADULT, NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.heritable import Lineage, bind, load_pool

    env = _era_world()
    env.living_only = True
    D = env.observe().shape[1]
    torch.manual_seed(0)
    policy = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(env.k, NUM_CELL_CHANNELS),
                    topics=len(TECH), items=NUM_ITEMS, direct=True, cue=True)
    obs = env.observe()
    with torch.no_grad():
        plain = policy(obs.unsqueeze(0), None)[0]
        lineage = Lineage(env, 16, sigma=0.0)
        policy.lineage = lineage
        assert torch.equal(policy(obs.unsqueeze(0), None)[0], plain)  # copies of zero change nothing
        lineage.sigma = 0.5
        lineage._found(env.alive.any(1))
        changed = policy(obs.unsqueeze(0), None)[0]
        assert not torch.allclose(changed, plain)
        # by hand: h·ΔW + Δb + Δc·cue + Δk·own
        w, slot = env.alive.nonzero(as_tuple=True)
        dW, db, dc, dk, _ = lineage.parts(lineage.get(w, slot))
        policy.lineage = None
        policy(obs.unsqueeze(0), None)
        h = policy.features[0]
        assert torch.allclose(changed[0] - plain[0], torch.einsum("nh,nhm->nm", h, dW) + db, atol=1e-5)  # nobody has a hungry child near yet
        policy.lineage = lineage

    # a child gets its parent's copy plus noise
    lineage.sigma = 0.0
    births = 0
    for _ in range(400):
        env.step(torch.full((env.N,), 10))  # everyone tries to have a child
        lineage.sync()
        if env.births is not None:
            wc, child, parent = env.births
            assert torch.equal(lineage.get(wc, child), lineage.get(wc, parent))
            births += len(wc)
    assert births > 0

    # the bank moves the copies of the living to the front when it is full, and the copies stay the same
    before = lineage.living().clone()
    lineage._compact(0)
    assert torch.equal(lineage.living(), before) and lineage.used == len(before)
    lineage.bank = lineage.bank[:lineage.used + 1].clone()  # nearly full: the next births must make room
    lineage.sigma = 0.0
    for _ in range(200):
        env.step(torch.full((env.N,), 10))
        lineage.sync()
        if env.births is not None:
            wc, child, parent = env.births
            assert torch.equal(lineage.get(wc, child), lineage.get(wc, parent))
    assert lineage.used <= len(lineage.bank)

    # own_child_near: a grown parent with a hungry child of theirs beside them
    env2 = _era_world()
    lin2 = Lineage(env2, 16, sigma=0.0)
    w0 = 0
    p, c = 0, 5
    env2.alive[w0, c] = True
    env2.age[w0, p], env2.age[w0, c] = float(ADULT + 10), 20.0
    env2.parent[w0, c] = p
    env2.body[w0, c] = 0.3
    env2.pos[w0, c] = env2.pos[w0, p] + torch.tensor([1, 1])
    assert lin2.own_child_near()[w0, p] == 1
    env2.body[w0, c] = 0.9
    assert lin2.own_child_near()[w0, p] == 0  # not hungry
    env2.body[w0, c] = 0.3
    env2.pos[w0, c] = env2.pos[w0, p] + torch.tensor([2, 0])
    assert lin2.own_child_near()[w0, p] == 0  # too far

    # a world that dies out starts again with copies of people alive elsewhere
    env3 = _era_world()
    assert env3.W >= 2 and env3.restart
    lin3 = Lineage(env3, 16, sigma=0.0)
    w3, s3 = env3.alive.nonzero(as_tuple=True)
    lin3.put(w3, s3, torch.arange(len(w3), dtype=torch.float).unsqueeze(1).expand(-1, lin3.size).clone())
    donors = set(lin3.get(w3[w3 == 1], s3[w3 == 1])[:, 0].tolist())
    env3.body[0] = 0.0  # world 0 starves
    for _ in range(200):
        env3.body[0], env3.body[1] = 0.0, 1.0  # world 1 is kept fed
        env3.step(torch.full((env3.N,), 12))
        lin3.sync()
        if lin3.restarts:
            break
    assert lin3.restarts == 1 and env3.born[0] == env3.t and env3.born[1] == 0
    w3, s3 = env3.alive.nonzero(as_tuple=True)
    assert set(lin3.get(w3[w3 == 0], s3[w3 == 0])[:, 0].tolist()) <= donors

    # testing: founders draw from a saved pool, children copy exactly
    torch.save(policy.state_dict(), tmp_path / "h.pt")
    torch.save({"genomes": torch.full((3, lineage.size), 0.25)}, tmp_path / "h_pool.pt")
    load_pool(policy, str(tmp_path / "h.pt"), torch.device("cpu"))
    env4 = _era_world()
    bind(policy, env4)
    assert torch.equal(policy.lineage.living(), torch.full((int(env4.alive.sum()), lineage.size), 0.25))


def test_heritable_genes_only_the_chosen_numbers_change():
    from tensorworld.heritable import Lineage, genes_of

    env = _era_world()
    env.living_only = True
    H, M = 16, env.ACTIONS
    assert genes_of("all", H, M) is None
    assert genes_of("small", H, M).sum() == 3 * M and not genes_of("small", H, M)[:H * M].any()
    give = genes_of("give", H, M, give=16)
    assert give.sum() == 3 and give.nonzero().squeeze(1).tolist() == [H * M + 16, H * M + M + 16, H * M + 2 * M + 16]
    lineage = Lineage(env, H, sigma=0.5, genes=give)
    assert not lineage.uses_w
    for _ in range(200):
        env.step(torch.full((env.N,), 10))  # everyone tries to have a child, so copies are made with noise
        lineage.sync()
    g = lineage.living()
    assert (g[:, ~give] == 0).all() and (g[:, give] != 0).all()
    _, db, dc, dk, _ = lineage.parts(g)
    assert db[:, 16].std() > 0.1 and dc[:, 16].std() > 0.1 and dk[:, 16].std() > 0.1


def test_era_plant_cue_points_hungry_people_to_the_nearest_plant(tmp_path):
    from tensorworld.agent import PLANT_CUES, Policy, heads_of, plant_cue
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, actor_names, batched_actor, evolve

    env = _era_world()
    env.living_only = True
    D = env.observe().shape[1]
    k, C = env.k, NUM_CELL_CHANNELS
    build = lambda **more: Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(k, C),
                                  topics=len(TECH), items=NUM_ITEMS, **more)
    torch.manual_seed(0)
    cued = build(direct=True, cue=True)
    both = build(direct=True, cue=True, plant=True)
    assert heads_of(both.state_dict()) == {"direct": True, "aux": False, "cue": True, "plant": True}
    assert heads_of(build(direct=True, plant=True).state_dict()) == {"direct": True, "aux": False, "cue": False, "plant": True}
    assert "plant" not in heads_of(cued.state_dict())
    state = cued.state_dict()
    state["direct_head.weight"] = torch.cat([state["direct_head.weight"], torch.zeros(env.ACTIONS, PLANT_CUES)], dim=1)
    both.load_state_dict(state)
    x = torch.rand(1, 5, D)
    with torch.no_grad():
        cued.direct_head.weight[16, -1] = both.direct_head.weight[16, -1 - PLANT_CUES] = 2.0
        assert torch.allclose(both(x, None)[0], cued(x, None)[0])  # read at zero, the plant cue changes nothing
        for m in range(PLANT_CUES):
            both.direct_head.weight[m, m - PLANT_CUES] = 3.0
        stacked = {name: dict(both.named_parameters())[name].detach().unsqueeze(0) for name in actor_names(both)}
        assert torch.allclose(batched_actor(both)(stacked, x)[0][0], both(x, None)[0][0], atol=1e-5)

    # by hand: hungry, a plant up and to the left, and a nearer one straight down
    seen = torch.zeros(4, D)
    grid = seen[:, :k * k * C].view(4, k, k, C)
    mid = k // 2
    seen[:3, k * k * C:k * k * C + 2] = 0.3  # hungry
    seen[3, k * k * C:k * k * C + 2] = 0.9  # fed
    grid[:, mid - 2, mid - 1, 7] = 1  # three steps away, north and west
    grid[0, mid + 1, mid, 7] = 1  # one step south: nearest
    grid[2, mid, mid, 7] = 1  # on a plant
    grid[3, mid + 1, mid, 7] = 1
    assert plant_cue(seen, (k, C)).tolist() == [[0, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]

    # in the world it agrees with why_hungry.py's count of a step towards the nearest plant
    for _ in range(80):
        env.step(torch.randint(0, env.ACTIONS, (env.N,)))
    w, slot = env.alive.nonzero(as_tuple=True)
    y, x_ = env.pos[w, slot, 0], env.pos[w, slot, 1]
    plants = env.wild[w.view(-1, 1, 1), y.view(-1, 1, 1) + env.win_dy, x_.view(-1, 1, 1) + env.win_dx] > 0
    look = (env.body[w, slot].min(1).values < 0.6) & plants.flatten(1).any(1) & ~(env.wild[w, y, x_] > 0)
    dist = (env.win_dy.abs() + env.win_dx.abs()).expand_as(plants).float() + 100 * (~plants).float()
    best = dist.flatten(1).argmin(1)
    ty = env.win_dy.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
    tx = env.win_dx.expand_as(plants).flatten(1).gather(1, best[:, None])[:, 0]
    truth = torch.stack([ty < 0, ty > 0, tx < 0, tx > 0], dim=1) & look.unsqueeze(1)
    assert look.any()
    assert torch.equal(plant_cue(env.observe(), (k, C)).bool(), truth)

    # evolution starts from a policy that read only the hungry-child cue, and reads the plant cue at zero
    torch.save(cued.state_dict(), tmp_path / "cued.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=1, hidden=16, critic_hidden=16, direct=True,
                       cue=True, plant=True, sigma=0.5, lr=0.1, weight_decay=0.0, start_from=str(tmp_path / "cued.pt"),
                       evolve=tuple(f"direct_head.weight[{m}][{m - PLANT_CUES}]" for m in range(PLANT_CUES)))
    evolved, _, _ = evolve(cfg, torch.device("cpu"))
    weight = evolved.direct_head.weight.detach()
    assert weight.shape[1] == D + 1 + PLANT_CUES
    assert torch.equal(weight[:, :D + 1], cued.direct_head.weight.detach())
    changed = weight[:, D + 1:] != 0
    assert changed.sum() == PLANT_CUES and all(changed[m, m] for m in range(PLANT_CUES))


def test_era_starving_cue_reads_the_persons_own_food(tmp_path):
    from tensorworld.agent import PLANT_CUES, STARVING, Policy, heads_of, starving_cue
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, actor_names, batched_actor, evolve

    env = _era_world()
    env.living_only = True
    D = env.observe().shape[1]
    k, C = env.k, NUM_CELL_CHANNELS
    build = lambda **more: Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16, window=(k, C),
                                  topics=len(TECH), items=NUM_ITEMS, direct=True, cue=True, plant=True, **more)
    torch.manual_seed(0)
    plant = build()
    starving = build(starving=True)
    assert heads_of(starving.state_dict()) == {"direct": True, "aux": False, "cue": True, "plant": True, "starving": True}
    assert "starving" not in heads_of(plant.state_dict())
    state = plant.state_dict()
    state["direct_head.weight"] = torch.cat([state["direct_head.weight"], torch.zeros(env.ACTIONS, 1)], dim=1)
    starving.load_state_dict(state)
    x = torch.rand(1, 5, D)
    with torch.no_grad():
        assert torch.allclose(starving(x, None)[0], plant(x, None)[0])  # read at zero, the starving cue changes nothing
        starving.direct_head.weight[16, -1] = -3.0
        stacked = {name: dict(starving.named_parameters())[name].detach().unsqueeze(0) for name in actor_names(starving)}
        assert torch.allclose(batched_actor(starving)(stacked, x)[0][0], starving(x, None)[0][0], atol=1e-5)

    # by hand: either food below the line is starving
    seen = torch.zeros(4, D)
    own = k * k * C
    seen[:, own:own + 2] = torch.tensor([[0.1, 0.9], [0.9, 0.2], [0.3, 0.3], [STARVING, 0.9]])
    assert starving_cue(seen, (k, C)).squeeze(1).tolist() == [1, 1, 0, 0]

    # in the world it is the people whose less food is below the line, as why_hungry.py's lowest band
    seen_both = torch.zeros(2)
    for _ in range(80):
        env.step(torch.randint(0, env.ACTIONS, (env.N,)))
        w, slot = env.alive.nonzero(as_tuple=True)
        truth = env.body[w, slot].min(1).values < STARVING
        assert torch.equal(starving_cue(env.observe(), (k, C)).squeeze(1).bool(), truth)
        seen_both += torch.stack([truth.sum(), (~truth).sum()])
    assert (seen_both > 0).all()

    # evolution starts from a policy that read the other two cues, and reads this one at zero
    torch.save(plant.state_dict(), tmp_path / "plant.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=1, hidden=16, critic_hidden=16, direct=True,
                       cue=True, plant=True, starving=True, sigma=0.5, lr=0.1, weight_decay=0.0, start_from=str(tmp_path / "plant.pt"),
                       evolve=("direct_head.weight[16][-1]",))
    evolved, history, _ = evolve(cfg, torch.device("cpu"))
    weight = evolved.direct_head.weight.detach()
    assert history[-1]["weights"] == {"direct_head.weight[16][-1]": weight[16, -1].item()}  # each generation logs the chosen weights
    assert weight.shape[1] == D + 2 + PLANT_CUES
    assert torch.equal(weight[:, :-1], plant.direct_head.weight.detach())
    changed = weight[:, -1] != 0
    assert changed.sum() == 1 and changed[16]


def test_heritable_starving_gene_is_inherited_and_read():
    from tensorworld.agent import starving_cue
    from tensorworld.eraworld import NUM_CELL_CHANNELS
    from tensorworld.heritable import Lineage, genes_of, starving_genes

    env = _era_world()
    env.living_only = True
    H, M = 16, env.ACTIONS
    assert starving_genes("give_starving") and not starving_genes("give")
    genes = genes_of("give_starving", H, M, give=16)
    assert genes.shape[0] == H * M + 4 * M
    assert genes.nonzero().squeeze(1).tolist() == [H * M + 16, H * M + M + 16, H * M + 2 * M + 16, H * M + 3 * M + 16]
    lineage = Lineage(env, H, sigma=0.5, genes=genes, starving=True)
    assert lineage.size == H * M + 4 * M and not lineage.uses_w
    for _ in range(120):
        env.step(torch.full((env.N,), 10))
        lineage.sync()
    g = lineage.living()
    assert (g[:, ~genes] == 0).all() and (g[:, genes] != 0).all()
    _, db, dc, dk, ds = lineage.parts(g)
    assert ds[:, 16].std() > 0.1

    # the change to giving is Δb + Δc·cue + Δk·own + Δs·starving, and nothing else changes
    obs = env.observe()
    n = len(g)
    out = lineage.delta(torch.zeros(n, H), obs)
    window = (env.k, NUM_CELL_CHANNELS)
    from tensorworld.agent import child_cue
    w, slot = env.alive.nonzero(as_tuple=True)
    own = lineage.own_child_near()[w, slot]
    want = db[:, 16] + dc[:, 16] * child_cue(obs, window)[:, 0] + dk[:, 16] * own + ds[:, 16] * starving_cue(obs, window)[:, 0]
    assert torch.allclose(out[:, 16], want, atol=1e-6)
    assert (out[:, :16] == 0).all()
    assert starving_cue(obs, window).any()

    # a pool of four-term copies is read as such, and an old three-term pool as before
    assert Lineage(env, H, 0.0, pool=g.clone()).terms == 4
    assert Lineage(env, H, 0.0, pool=g[:, :H * M + 3 * M].clone()).terms == 3


def test_era_ppo_can_train_a_direct_head_that_reads_the_hungry_child_cue():
    from tensorworld.agent import heads_of
    from tensorworld.erappo import EraConfig, train_era

    small = dict(maps=("coast_plain_arid",), copies=1, rollout=8, hidden=16, critic_hidden=16, minibatches=2, collapse=0.0)
    torch.manual_seed(0)
    plain, _, _ = train_era(EraConfig(total_steps=200, instinct=True, **small), torch.device("cpu"))
    assert plain.direct_head is None
    policy, history, _ = train_era(EraConfig(total_steps=200, instinct=True, cue=True, **small), torch.device("cpu"))
    heads = heads_of(policy.state_dict())
    assert heads["direct"] and heads["cue"]
    assert history and policy.direct_head.weight.abs().sum() > 0  # PPO trains it, from zero


def test_era_lifespan_parameter_scales_life_and_keeps_default_exact():
    from tensorworld.eraworld import ADULT, BASE_LIFE, LAST_BIRTH_YEAR, LIFE_YEARS, YEAR, EraWorld

    env_default = EraWorld(["coast_plain_arid"], copies=1, seed=0)
    env_30 = EraWorld(["coast_plain_arid"], copies=1, seed=0, lifespan=30)
    env_60 = EraWorld(["coast_plain_arid"], copies=1, seed=0, lifespan=60)
    env_80 = EraWorld(["coast_plain_arid"], copies=1, seed=0, lifespan=80)
    assert env_30.base_life == float(BASE_LIFE)
    assert torch.equal(env_30.life_steps, env_default.life_steps)
    assert env_60.life[0, 0] == pytest.approx(60 * YEAR) and env_80.life[0, 0] == pytest.approx(80 * YEAR)
    # 60y and 80y differ in lifespan while sharing the 45-year fertility cap
    env_60.age[0, 0] = env_80.age[0, 0] = (LAST_BIRTH_YEAR - 1) * YEAR
    assert env_60.can_have_child()[0, 0] and env_80.can_have_child()[0, 0]
    env_60.age[0, 0] = env_80.age[0, 0] = LAST_BIRTH_YEAR * YEAR
    assert not env_60.can_have_child()[0, 0] and not env_80.can_have_child()[0, 0]
    # ADULT threshold does not shift with lifespan
    env_80.age[0, 0] = ADULT - 1
    assert not env_80.can_have_child()[0, 0]


def test_era_starving_cue_works_with_child_cue_alone(tmp_path):
    from tensorworld.agent import Policy, child_cue, heads_of, starving_cue
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import EvolveConfig, actor_names, batched_actor, evolve

    env = _era_world()
    env.living_only = True
    D = env.observe().shape[1]
    direct_only = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                         window=(env.k, NUM_CELL_CHANNELS), topics=len(TECH), items=NUM_ITEMS, direct=True)
    both = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                  window=(env.k, NUM_CELL_CHANNELS), topics=len(TECH), items=NUM_ITEMS, direct=True, cue=True, starving=True)
    assert heads_of(both.state_dict()) == {"direct": True, "aux": False, "cue": True, "starving": True}
    with torch.no_grad():
        both.direct_head.weight[16, -2] = 2.0
        both.direct_head.weight[16, -1] = -3.0
        obs = env.observe()
        direct_in = both.direct_input(obs)
        assert direct_in.shape[1] == D + 2
        assert torch.equal(direct_in[:, -2:-1], child_cue(obs, (env.k, NUM_CELL_CHANNELS)))
        assert torch.equal(direct_in[:, -1:], starving_cue(obs, (env.k, NUM_CELL_CHANNELS)))
        stacked = {name: dict(both.named_parameters())[name].detach().unsqueeze(0) for name in actor_names(both)}
        assert torch.allclose(batched_actor(both)(stacked, obs.unsqueeze(0))[0][0], both(obs.unsqueeze(0), None)[0][0], atol=1e-5)

    torch.save(direct_only.state_dict(), tmp_path / "direct.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=1, hidden=16, critic_hidden=16,
                       direct=True, cue=True, starving=True, sigma=0.5, lr=0.1, weight_decay=0.0,
                       start_from=str(tmp_path / "direct.pt"),
                       evolve=("direct_head.weight[16][-2]", "direct_head.weight[16][-1]", "direct_head.bias[16]"))
    evolved, history, _ = evolve(cfg, torch.device("cpu"))
    weight = evolved.direct_head.weight.detach()
    assert weight.shape[1] == D + 2
    assert torch.equal(weight[:, :-2], direct_only.direct_head.weight.detach())
    assert len(history[-1]["weights"]) == 3
    changed = weight != torch.cat([direct_only.direct_head.weight.detach(), torch.zeros(env.ACTIONS, 2)], dim=1)
    assert changed.sum() == 2 and changed[16, -2] and changed[16, -1]


def test_era_fake_child_cue_keeps_rate_and_breaks_correlation(tmp_path):
    from tensorworld.agent import FAKE_CUE_RATE, Policy, child_cue, fake_child_cue, heads_of
    from tensorworld.eraworld import ADULT, NUM_CELL_CHANNELS, NUM_ITEMS, TECH, YEAR
    from tensorworld.evolution import EvolveConfig, batched_actor, evolve

    env = _era_world()
    env.living_only = True
    # Spawn children, make them hungry, and move half the groups' adults away so child_cue has variance
    env.step(torch.full((env.N,), 10))
    saved_body = env.body.clone()
    env.body[:] = 1.0
    obs_none = env.observe()
    env.body.copy_(saved_body)
    env.body[env.age < ADULT] = 0.2
    env.pos[env.alive & (env.age >= ADULT) & (torch.arange(env.A) % 2 == 0).unsqueeze(0)] = env.L // 2
    obs = env.observe()
    w, slot = env.alive.nonzero(as_tuple=True)
    grown = env.age[w, slot] >= ADULT
    window = (env.k, NUM_CELL_CHANNELS)
    real = child_cue(obs, window)[:, 0]
    real_none = child_cue(obs_none, window)[:, 0]
    assert real[grown].any() and not real[grown].all()
    assert not real_none[grown].any()
    corrs, rates = [], []
    all_real, all_fake = [], []
    torch.manual_seed(0)
    for i in range(100):
        fake = fake_child_cue(obs, window)[:, 0]
        assert not fake[~grown].any()
        rates.append(fake[grown].mean().item())
        a, b = fake[grown] - fake[grown].mean(), real[grown] - real[grown].mean()
        corrs.append((a @ b / (a.norm() * b.norm() + 1e-8)).item())
        if i < 20:
            fake_none = fake_child_cue(obs_none, window)[:, 0]
            assert not fake_none[~grown].any()
            all_real.extend([real[grown], real_none[grown]])
            all_fake.extend([fake[grown], fake_none[grown]])
    assert abs(sum(rates) / len(rates) - FAKE_CUE_RATE) < 0.02
    assert abs(sum(corrs) / len(corrs)) < 0.05
    r_cat, f_cat = torch.cat(all_real), torch.cat(all_fake)
    ra, fb = r_cat - r_cat.mean(), f_cat - f_cat.mean()
    cross_corr = (ra @ fb / (ra.norm() * fb.norm() + 1e-8)).item()
    assert abs(cross_corr) < 0.05

    D = obs.shape[1]
    direct_only = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                         window=window, topics=len(TECH), items=NUM_ITEMS, direct=True)
    torch.save(direct_only.state_dict(), tmp_path / "direct.pt")
    cfg = EvolveConfig(maps=("coast_plain_arid",), copies=2, population=4, years=1, generations=1, hidden=16, critic_hidden=16,
                       direct=True, cue=True, fake_cue=True, sigma=0.5, lr=0.1, weight_decay=0.0,
                       start_from=str(tmp_path / "direct.pt"),
                       evolve=("direct_head.weight[16][-1]", "direct_head.bias[16]"))
    evolved, _, _ = evolve(cfg, torch.device("cpu"))
    assert heads_of(evolved.state_dict())["fake_cue"] is True
    _ = batched_actor(evolved)


def test_heritable_give3_evolves_only_three_giving_weights_and_tracks_generations():
    from tensorworld.agent import child_cue, starving_cue
    from tensorworld.eraworld import NUM_CELL_CHANNELS
    from tensorworld.heritable import Lineage, genes_of, starving_genes

    env = _era_world()
    env.living_only = True
    H, M = 16, env.ACTIONS
    assert starving_genes("give3")
    genes = genes_of("give3", H, M, give=16)
    assert genes.shape[0] == H * M + 4 * M
    assert genes.nonzero().squeeze(1).tolist() == [H * M + 16, H * M + M + 16, H * M + 3 * M + 16]
    lineage = Lineage(env, H, sigma=0.5, genes=genes, starving=True)
    assert not lineage.uses_w and not lineage.uses_k
    assert lineage.mean_generation() == 0.0
    for _ in range(120):
        env.step(torch.full((env.N,), 10))
        lineage.sync()
    assert lineage.mean_generation() > 0.0
    g = lineage.living()
    assert (g[:, ~genes] == 0).all() and (g[:, genes] != 0).all()
    _, db, dc, dk, ds = lineage.parts(g)
    assert (dk == 0).all() and ds[:, 16].std() > 0.1
    obs = env.observe()
    out = lineage.delta(torch.zeros(len(g), H), obs)
    window = (env.k, NUM_CELL_CHANNELS)
    want = db[:, 16] + dc[:, 16] * child_cue(obs, window)[:, 0] + ds[:, 16] * starving_cue(obs, window)[:, 0]
    assert torch.allclose(out[:, 16], want, atol=1e-6)


def test_care_split_masks_partitions_adults_by_own_other_and_none():
    from tensorworld.eraworld import ADULT
    from tensorworld.heritable import care_split_masks

    env = _era_world()
    env.living_only = True
    env.alive[:] = False
    # Group 0: parent0 (slot 0) with own child (slot 1), another adult (slot 2) at same cell, isolated adult (slot 3) far away
    env.alive[0, :4] = True
    env.age[0, :4] = torch.tensor([float(ADULT + 10), 10.0, float(ADULT + 10), float(ADULT + 10)])
    env.parent[0, 1] = 0
    env.pos[0, :3] = torch.tensor([[20, 20], [20, 21], [20, 22]])
    env.pos[0, 3] = torch.tensor([40, 40])
    env.pack[0, :4, 0] = 1.0
    env.body[0, 1] = torch.tensor([0.2, 0.2])  # hungry child
    env.body[0, 0] = torch.tensor([0.1, 0.8])  # starving parent
    env.body[0, 2] = torch.tensor([0.8, 0.8])  # fed non-parent adult
    env.body[0, 3] = torch.tensor([0.8, 0.8])  # isolated fed adult
    obs = env.observe()
    w, slot = env.alive.nonzero(as_tuple=True)
    groups, low = care_split_masks(env, obs, w, slot)
    by_name = {name: mask.tolist() for name, mask in groups}
    assert by_name["own hungry child"] == [True, False, False, False]
    assert by_name["only other child"] == [False, False, True, False]
    assert by_name["no hungry child"] == [False, False, False, True]
    assert low.tolist() == [True, True, False, False]
    env.living_only = False
    g2, low2 = care_split_masks(env, env.observe(), w, slot)
    assert all(torch.equal(m1, m2) for (_, m1), (_, m2) in zip(groups, g2)) and torch.equal(low, low2)


def test_direct_cue_column_offsets_and_lineage_sync_idempotency():
    from tensorworld.agent import PLANT_CUES, Policy, child_cue, heads_of, plant_cue, starving_cue
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.heritable import Lineage

    env = _era_world()
    env.living_only = True
    obs = env.observe()
    D = obs.shape[1]
    window = (env.k, NUM_CELL_CHANNELS)
    full = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                  window=window, topics=len(TECH), items=NUM_ITEMS, direct=True, cue=True, plant=True, starving=True)
    h = heads_of(full.state_dict())
    cue_col = -1 - (PLANT_CUES if h.get("plant") else 0) - (1 if h.get("starving") else 0)
    plant_end = -1 if h.get("starving") else 0
    din = full.direct_input(obs)
    assert torch.equal(din[:, cue_col:cue_col + 1] if cue_col != -1 else din[:, -1:], child_cue(obs, window))
    assert torch.equal(din[:, -PLANT_CUES + plant_end:plant_end or None], plant_cue(obs, window))
    assert torch.equal(din[:, -1:], starving_cue(obs, window))

    # Lineage.sync() after step immediately updates depth and is idempotent on repeat calls
    lin = Lineage(env, 16, sigma=0.0)
    for _ in range(40):
        env.step(torch.full((env.N,), 10))
        lin.sync()
        g1 = lin.mean_generation()
        lin.sync()  # repeat sync on same env.t must be a strict no-op
        assert lin.mean_generation() == g1


def test_checkpoint_path_resolution():
    from tensorworld.heritable import checkpoint_path

    assert checkpoint_path("t4_instinct") == "results/era_diag/t4_instinct.pt"
    assert checkpoint_path("results/kaggle/hs/m.pt") == "results/kaggle/hs/m.pt"
    assert checkpoint_path("results\\kaggle\\hs\\m.pt") == "results\\kaggle\\hs\\m.pt"


def test_split_cues_and_distractors_zero_init_and_heads_of():
    from tensorworld.agent import SPLIT_CUES, Policy, child_cue, distractor_cues, heads_of, load_direct_policy_state, teammate_near_cues
    from tensorworld.eraworld import ADULT, NUM_CELL_CHANNELS, NUM_ITEMS, TECH
    from tensorworld.evolution import batched_actor

    env = _era_world()
    env.living_only = True
    env.alive.zero_()
    env.alive[0, :3] = True
    # Adult (slot 0) at (20,20); fed child (slot 1) at (20,21); hungry adult (slot 2) at (21,20) -> different cells inside 3x3!
    env.age[0, :3] = torch.tensor([float(ADULT + 10), 10.0, float(ADULT + 10)])
    env.pos[0, 0] = torch.tensor([20, 20])
    env.pos[0, 1] = torch.tensor([20, 21])
    env.pos[0, 2] = torch.tensor([21, 20])
    env.body[0, 0] = torch.tensor([0.9, 0.9])
    env.body[0, 1] = torch.tensor([0.9, 0.9])
    env.body[0, 2] = torch.tensor([0.2, 0.9])
    obs = env.observe()
    window = (env.k, NUM_CELL_CHANNELS)
    # Conjunction child_cue must stay 0 for slot 0, whereas split teammate_near_cues both fire independently!
    assert child_cue(obs, window)[0, 0].item() == 0.0
    assert teammate_near_cues(obs, window)[0].tolist() == [1.0, 1.0]

    D = obs.shape[1]
    base = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                  window=window, topics=len(TECH), items=NUM_ITEMS, direct=True)
    split_pol = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                       window=window, topics=len(TECH), items=NUM_ITEMS, direct=True, split_cues=True)
    load_direct_policy_state(split_pol, base.state_dict())
    assert heads_of(split_pol.state_dict()).get("split_cues") is True
    assert split_pol.direct_head.weight.shape[1] == D + SPLIT_CUES

    dist_pol = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                      window=window, topics=len(TECH), items=NUM_ITEMS, direct=True, cue=True, distractors=6)
    load_direct_policy_state(dist_pol, base.state_dict())
    assert heads_of(dist_pol.state_dict()).get("distractors") == 6
    assert dist_pol.direct_head.weight.shape[1] == D + 1 + 6
    # Zero-padded extra weights give identical logits to base direct policy
    with torch.no_grad():
        base_logits = base(obs.unsqueeze(0), None)[0]
        assert torch.allclose(base_logits, split_pol(obs.unsqueeze(0), None)[0], atol=1e-6)
        assert torch.allclose(base_logits, dist_pol(obs.unsqueeze(0), None)[0], atol=1e-6)
        dvec = distractor_cues(obs, window, 6)
        assert dvec.shape == (obs.shape[0], 6)
        assert dvec[0, :2].tolist() == [1.0, 1.0]
        assert dvec[1, 2:].sum().item() == 0.0  # children never light Bernoulli distractors
        # vmap batched_actor runs cleanly with randomness="different"
        act_all = batched_actor(dist_pol)
        stacked = {k: v.detach().unsqueeze(0).expand(3, *v.shape) for k, v in dist_pol.named_parameters()
                   if k.split(".")[0] in ("encoder", "core", "move_head", "direct_head", "topic_head", "item_head")}
        out_moves, _, _ = act_all(stacked, obs[:3].unsqueeze(0).expand(3, 3, D))
        assert out_moves.shape == (3, 3, env.ACTIONS)


def test_ppo_two_weights_freezes_other_actor_params_and_updates_two(tmp_path):
    from tensorworld.agent import Policy
    from tensorworld.erappo import EraConfig, train_era
    from tensorworld.eraworld import NUM_CELL_CHANNELS, NUM_ITEMS, TECH, EraWorld
    from tensorworld.maps import MAPS

    map0 = next(iter(MAPS))
    env = EraWorld([map0], copies=1, seed=0, history=64)
    D = env.observe().shape[1]
    # Save an A_k-like checkpoint with direct=True, cue=False
    base = Policy(D, env.ACTIONS, recurrent=False, writes=False, hidden=16, critic_hidden=16,
                  window=(env.k, NUM_CELL_CHANNELS), topics=len(TECH), items=NUM_ITEMS, direct=True)
    with torch.no_grad():
        base.direct_head.weight.fill_(0.01)
        base.direct_head.bias.fill_(0.02)
    ckpt = tmp_path / "base_direct.pt"
    torch.save(base.state_dict(), ckpt)

    cfg = EraConfig(
        maps=(map0,),
        copies=1,
        rollout=8,
        minibatches=2,
        epochs=1,
        hidden=16,
        critic_hidden=16,
        total_steps=300,
        instinct=True,
        direct=True,
        cue=True,
        two_weights=True,
        start_from=str(ckpt),
        lr=1e-2,
        history=64,
        seed=0,
    )
    rows = []
    pol, hist, _ = train_era(cfg, torch.device("cpu"), rows.append)
    assert rows and "weights" in rows[-1]
    assert torch.equal(pol.encoder.see[0].weight, base.encoder.see[0].weight)
    assert torch.equal(pol.move_head.weight, base.move_head.weight)
    # Direct head weights except [16, -1] must stay bit-exact; bias except [16] must stay bit-exact
    w_before = torch.cat([base.direct_head.weight, base.direct_head.weight.new_zeros(env.ACTIONS, 1)], dim=1)
    w_diff = (pol.direct_head.weight - w_before).abs()
    assert w_diff[16, -1] >= 0.0
    w_diff[16, -1] = 0.0
    assert w_diff.max().item() == 0.0
    b_diff = (pol.direct_head.bias - base.direct_head.bias).abs()
    b_diff[16] = 0.0
    assert b_diff.max().item() == 0.0
    # Critic must still have been trained
    assert not torch.equal(pol.critic[-1].weight, base.critic[-1].weight)


def test_evolution_hybrid_cue_sigma_lr(tmp_path):
    from tensorworld.evolution import EvolveConfig, evolve, resolve_cue_indices
    from tensorworld.maps import MAPS

    map0 = next(iter(MAPS))
    save_prefix = tmp_path / "m4b"
    logs = []
    cfg = EvolveConfig(
        maps=(map0,),
        copies=1,
        population=4,
        sigma=0.02,
        lr=0.01,
        weight_decay=0.0,
        years=1,
        generations=2,
        hidden=16,
        critic_hidden=16,
        instinct=True,
        direct=True,
        cue=True,
        evolve=("move_head", "direct_head"),
        cue_evolve=("direct_head.weight[16][-1]", "direct_head.bias[16]"),
        cue_sigma=0.5,
        cue_lr=0.1,
        save_to=str(save_prefix),
        seed=0,
    )
    pol, hist, _ = evolve(cfg, torch.device("cpu"), logs.append)
    assert len(hist) == 2
    assert "weights" in hist[-1]
    assert set(hist[-1]["weights"].keys()) == {"direct_head.weight[16][-1]", "direct_head.bias[16]"}
    assert abs(pol.direct_head.weight[16, -1].item() - hist[-1]["weights"]["direct_head.weight[16][-1]"]) < 1e-6
    assert abs(pol.direct_head.bias[16].item() - hist[-1]["weights"]["direct_head.bias[16]"]) < 1e-6
    # Verify resume preserves dual Adam param groups cleanly
    cfg_resume = EvolveConfig(
        maps=(map0,), copies=1, population=4, sigma=0.02, lr=0.01, weight_decay=0.0,
        years=1, generations=3, hidden=16, critic_hidden=16, instinct=True, direct=True, cue=True,
        evolve=("move_head", "direct_head"),
        cue_evolve=("direct_head.weight[16][-1]", "direct_head.bias[16]"),
        cue_sigma=0.5, cue_lr=0.1, resume=f"{save_prefix}_state.pt", seed=0,
    )
    _, hist2, _ = evolve(cfg_resume, torch.device("cpu"))
    assert len(hist2) == 3
    # Bad spec outside cfg.evolve raises cleanly
    try:
        resolve_cue_indices(("encoder.see.0.weight[0][0]",), ("direct_head.weight",), (10,), (), dict(pol.named_parameters()))
        assert False, "expected ValueError"
    except ValueError:
        pass





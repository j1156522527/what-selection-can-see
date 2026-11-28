"""
Fixed maps for the era world. Five conditions describe a map: its water, relief, climate, ores and
how the land is linked. A bigger map is a bigger region: more rivers and ores, and homes further apart,
with valleys and rivers of the same width. SPECS holds 20 maps in which every pair of conditions appears at least once,
which is the fewest possible since climate and water alone make 5 x 4 pairs. Seven groups start on
land that suits them: two fishing, three farming and two herding. Copper and tin lie far apart, so
no group has every ore within reach.

    layout = build_map("coast_plain_arid")
"""

import heapq
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage

SEA, SHORE, RIVER, VALLEY, STEPPE, FOREST, HILL, MOUNTAIN, DESERT, JUNGLE, TUNDRA = range(11)
GROUPS = ("farm", "farm", "farm", "fish", "fish", "herd", "herd")
HOME_TERRAIN = {"farm": (VALLEY,), "fish": (SHORE,), "herd": (STEPPE, TUNDRA)}
ORE_SITES = {"rich": {"tin": 2, "copper": 3, "iron": 3, "coal": 3}, "normal": {"tin": 1, "copper": 2, "iron": 2, "coal": 2},
             "poor": {"tin": 1, "copper": 1, "iron": 1, "coal": 1}}
SEA_SHARE = {"coast": 0.26, "inland_sea": 0.24, "islands": 0.6, "lake": 0.12}
RIVERS = {"temperate": 3, "arid": 3, "tropical": 4, "cold": 4, "belts": 4}
REACH = 14  # cells a group can work from home
MIN_GAP = 12  # cells between two homes
MARGIN = 3  # homes and ores stay this far from the edge
BASE_SIZE = 64  # REACH and MIN_GAP are for a map of this size and grow with it
Cell = Tuple[int, int]

SPECS: Tuple[Tuple[str, str, str, str, str], ...] = (  # water, relief, climate, ores, link
    ("coast", "plain", "arid", "normal", "open"),
    ("coast", "plain", "cold", "normal", "narrow"),
    ("coast", "plain", "belts", "normal", "strait"),
    ("coast", "divided", "temperate", "rich", "open"),
    ("coast", "basin", "tropical", "poor", "strait"),
    ("inland_sea", "plain", "temperate", "poor", "narrow"),
    ("inland_sea", "divided", "arid", "poor", "strait"),
    ("inland_sea", "divided", "tropical", "normal", "narrow"),
    ("inland_sea", "basin", "cold", "rich", "open"),
    ("inland_sea", "basin", "belts", "normal", "open"),
    ("islands", "plain", "tropical", "rich", "strait"),
    ("islands", "plain", "belts", "rich", "strait"),
    ("islands", "divided", "cold", "poor", "strait"),
    ("islands", "basin", "temperate", "normal", "strait"),
    ("islands", "basin", "arid", "normal", "strait"),
    ("lake", "plain", "temperate", "rich", "open"),
    ("lake", "plain", "tropical", "poor", "open"),
    ("lake", "divided", "belts", "poor", "narrow"),
    ("lake", "basin", "arid", "rich", "narrow"),
    ("lake", "basin", "cold", "normal", "open"),
)
MAPS: Dict[str, int] = {f"{s[0]}_{s[1]}_{s[2]}": i for i, s in enumerate(SPECS)}


@dataclass
class MapLayout:
    name: str
    spec: Tuple[str, str, str, str, str]
    terrain: np.ndarray
    homes: List[Tuple[str, int, int]]
    ores: Dict[str, List[Cell]]


def _bump(y, x, cy, cx, sy, sx):
    return np.exp(-(((y - cy) / sy) ** 2) - ((x - cx) / sx) ** 2)


def _shape(water, relief, link, y, x, rng):
    """Height from the three conditions that shape the land."""
    across = np.hypot(y - 0.5, x - 0.5)
    if water == "coast":
        height = 1.0 - x
    elif water == "islands":
        centres = np.array([(0.24, 0.24), (0.24, 0.76), (0.76, 0.24), (0.76, 0.76), (0.5, 0.5)]) + rng.uniform(-0.04, 0.04, (5, 2))
        height = 1.3 * np.max([_bump(y, x, cy, cx, 0.17, 0.17) for cy, cx in centres], axis=0)
    else:
        height = across
    if relief == "divided":
        height = height + 0.6 * _bump(y, x, 0.5, 0.5, 2.0, 0.09) * (1 - 0.9 * _bump(y, x, 0.3, 0.5, 0.09, 1.0))
    elif relief == "basin":
        height = height + 0.8 * (across / 0.7) ** 4
    if water == "lake" and link == "narrow":
        height = height + 0.6 * _bump(y, x, 0.5, 0.5, 0.04, 2.0) * (1 - _bump(y, x, 0.5, 0.3, 1.0, 0.05))
    elif water in ("coast", "inland_sea") and link != "open":
        gate = 0.0 if link == "strait" else _bump(y, x, 0.5, 0.3 if water == "coast" else 0.12, 1.0, 0.09)
        height = height - 1.6 * _bump(y, x, 0.5, 0.5, 0.05, 2.0) * (1 - gate)
    return height


def _noise(rng, size, sigma):
    field = ndimage.gaussian_filter(rng.standard_normal((size, size)), sigma, mode="reflect")
    return field / field.std()


def _flow(height, land, mountain):
    """Where each land cell drains: the lowest route to the water around the mountains."""
    size = height.shape[0]
    parent = -np.ones((size, size, 2), dtype=int)
    open_cells = land & ~mountain
    shore = ndimage.binary_dilation(~land) & open_cells
    seen = ~open_cells | shore
    heap = [(height[y, x], y, x) for y, x in zip(*np.nonzero(shore))]
    heapq.heapify(heap)
    while heap:
        level, y, x = heapq.heappop(heap)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < size and 0 <= nx < size and not seen[ny, nx]:
                seen[ny, nx] = True
                parent[ny, nx] = (y, x)
                heapq.heappush(heap, (max(level, height[ny, nx]), ny, nx))
    return parent


def _inside(cells, size):
    """Cells away from the edge of the map."""
    return cells[((cells >= MARGIN) & (cells < size - MARGIN)).all(1)]


def _gap(cells, others):
    return np.min([np.hypot(cells[:, 0] - y, cells[:, 1] - x) for y, x in others], axis=0)


def _spread(cells, chosen, count, rng):
    """Pick `count` cells, each as far as possible from everything chosen so far."""
    picked: List[Cell] = []
    for _ in range(count):
        others = chosen + picked
        gap = _gap(cells, others) if others else rng.random(len(cells))
        picked.append(tuple(int(v) for v in cells[int(np.argmax(gap + 0.01 * rng.random(len(cells))))]))
    return picked


def _zones(climate, size, rng):
    """Climate of each cell. `belts` runs from cold to hot along one axis."""
    if climate != "belts":
        return np.full((size, size), climate)
    y = np.mgrid[0:size, 0:size][0] / (size - 1) + 0.03 * _noise(rng, size, size / 8)
    return np.select([y < 0.25, y < 0.55, y < 0.8], ["cold", "temperate", "arid"], "tropical")


def _join(terrain):
    """Land that is meant to be one piece gets a narrow strip of shore to any part that came out cut off."""
    parts, count = ndimage.label((terrain != SEA) & (terrain != MOUNTAIN))
    main = np.argmax(np.bincount(parts.ravel())[1:]) + 1
    _, nearest = ndimage.distance_transform_edt(parts != main, return_indices=True)
    gap = ndimage.distance_transform_edt(parts != main)
    for part in range(1, count + 1):
        if part == main:
            continue
        cells = np.argwhere(parts == part)
        y, x = cells[np.argmin(gap[parts == part])]
        ty, tx = nearest[0, y, x], nearest[1, y, x]
        steps = int(max(abs(ty - y), abs(tx - x))) + 1
        strip = np.zeros(terrain.shape, dtype=bool)
        strip[np.linspace(y, ty, steps).round().astype(int), np.linspace(x, tx, steps).round().astype(int)] = True
        strip = ndimage.binary_dilation(strip, structure=np.ones((3, 3)))
        terrain[strip & ((terrain == SEA) | (terrain == MOUNTAIN))] = SHORE


def build_map(name: str, size: int = 64, seed: int = 0) -> MapLayout:
    index = MAPS[name]
    spec = SPECS[index]
    water, relief, climate, ore_level, link = spec
    rng = np.random.default_rng(seed + 1000 * index)
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    wider = size / BASE_SIZE

    height = _shape(water, relief, link, y, x, rng)
    height = (height - height.min()) / (height.max() - height.min())
    height = height + 0.05 * _noise(rng, size, size / 10) + 0.012 * _noise(rng, size, size / 32)
    if climate != "belts":
        height = np.rot90(height, index % 4)

    land = height >= np.quantile(height, SEA_SHARE[water] + (0.05 if link != "open" and water != "islands" else 0))
    parts, count = ndimage.label(land)
    for part in range(1, count + 1):  # specks of land sink
        if (parts == part).sum() < 40:
            land[parts == part] = False
    lakes, count = ndimage.label(~land)
    for part in range(1, count + 1):  # small ponds dry up
        if (lakes == part).sum() < 12:
            land |= lakes == part

    mountain = land & (height >= np.quantile(height[land], 0.93))
    hill = land & ~mountain & (height >= np.quantile(height[land], 0.79))

    parent = _flow(height + 0.015 * _noise(rng, size, 1.5), land, mountain)
    from_water = ndimage.distance_transform_edt(land)
    draining = parent[..., 0] >= 0
    wells = np.argwhere(draining & (from_water >= np.quantile(from_water[draining], 0.6)))
    river = np.zeros((size, size), dtype=bool)
    for cy, cx in _spread(wells, [], round((RIVERS[climate] + (2 if water == "islands" else 0)) * wider ** 1.5), rng):
        while parent[cy, cx, 0] >= 0:
            river[cy, cx] = True
            cy, cx = int(parent[cy, cx, 0]), int(parent[cy, cx, 1])

    shore = ndimage.binary_dilation(~land, structure=np.ones((3, 3))) & land & ~mountain & ~river
    width = 1.9 if climate == "arid" else 2.9
    valley = land & ~river & ~shore & ~mountain & ~hill & (ndimage.distance_transform_edt(~river) <= width)

    plains = land & ~river & ~shore & ~mountain & ~hill & ~valley
    dryness = ndimage.distance_transform_edt(land & ~river) + 3.0 * _noise(rng, size, size / 12)
    rank = np.zeros((size, size))
    rank[plains] = dryness[plains].argsort().argsort() / max(plains.sum() - 1, 1)  # 0 wettest, 1 driest
    zones = _zones(climate, size, rng)
    terrain = np.full((size, size), FOREST, dtype=np.int8)
    for zone, cut, dry, wet in (("temperate", 0.5, STEPPE, FOREST), ("arid", 0.4, DESERT, STEPPE),
                                ("tropical", 0.7, STEPPE, JUNGLE), ("cold", 0.45, TUNDRA, FOREST)):
        here = plains & (zones == zone)
        terrain[here] = np.where(rank[here] > cut, dry, wet)
    for mask, code in ((~land, SEA), (shore, SHORE), (river, RIVER), (valley, VALLEY), (hill, HILL), (mountain, MOUNTAIN)):
        terrain[mask] = code
    if link != "strait":
        _join(terrain)

    disk = (np.hypot(*np.mgrid[-6:7, -6:7]) <= 6).astype(float)
    homes: List[Tuple[str, int, int]] = []
    for kind in GROUPS:
        wanted = np.isin(terrain, HOME_TERRAIN[kind])
        richness = ndimage.convolve(wanted.astype(float), disk, mode="constant") / disk.sum()
        cells = _inside(np.argwhere(wanted), size)
        apart = MIN_GAP * wider
        gap = _gap(cells, [h[1:] for h in homes]) if homes else np.full(len(cells), 2 * apart)
        if (gap >= apart).any():
            cells, gap = cells[gap >= apart], gap[gap >= apart]
        best = int(np.argmax(richness[cells[:, 0], cells[:, 1]] + np.minimum(gap, 2 * apart) / (2 * apart)))
        homes.append((kind, int(cells[best, 0]), int(cells[best, 1])))

    rock = _inside(np.argwhere(hill | (ndimage.binary_dilation(mountain) & land & ~mountain & ~river)), size)
    ores: Dict[str, List[Cell]] = {}
    used: List[Cell] = []
    for ore, sites in ORE_SITES[ore_level].items():
        cells = rock
        if ore == "tin":  # the far ends of the rock, so that copper can lie well away from it
            order = np.argsort(-np.hypot(*(rock - rock.mean(0)).T))
            cells = rock[order[:max(4, len(rock) // 5)]]
        elif ore == "copper":
            apart = _gap(rock, ores["tin"]) >= 2 * REACH * wider
            cells = rock[apart] if apart.any() else rock[_gap(rock, ores["tin"]) >= REACH * wider]
        ores[ore] = _spread(cells, used, round(sites * wider), rng)
        used = used + ores[ore]
    return MapLayout(name, spec, terrain, homes, ores)


def reachable(terrain: np.ndarray, start: Cell) -> np.ndarray:
    """Cells that can be walked to from `start`. Water and mountains block walking."""
    parts, _ = ndimage.label((terrain != SEA) & (terrain != MOUNTAIN))
    return parts == parts[start]

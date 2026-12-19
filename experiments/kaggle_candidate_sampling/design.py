"""Freeze candidate dictionaries using the original endpoint and index convention."""

from itertools import combinations
from pathlib import Path
import hashlib

import numpy as np

from paper_unified import protocol
from paper_unified.vendor import core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE_CONFIG = ROOT / "paper_results_20261103/shards/M2_all/paper_project/config.frozen.json"
RANDOM_CONFIG = ROOT / "census_baselines/config.json"
FROZEN_CONFIG_SHA = "b4a28ffeff6dc32b358ab1d6c4a414e0f839294ca6247bd5aa8adca14f8fb8f7"
SEEDS = (2026121201, 2026121202, 2026121203, 2026121204)
SETS = ("original", "sample1", "sample2", "sample3", "sample4")
SPLITS = tuple([("M1", str(i)) for i in range(1, 13)] + [("M2", "M1_all")] +
               [("KITTI", str(i)) for i in range(5)])


def pairs():
    positions = list((y, x) for y in range(-3, 4) for x in range(-3, 4))
    return np.array([a + b for a, b in combinations(positions, 2)], dtype="<i2")


def edge_sha(edges):
    return hashlib.sha256(np.ascontiguousarray(edges, dtype="<i2").tobytes()).hexdigest()


def design():
    pool = pairs()
    original = np.column_stack((core.A, core.B))
    by_edge = {tuple(edge): i for i, edge in enumerate(pool)}
    original_ids = [by_edge[tuple(edge)] for edge in original]
    assert edge_sha(original) == core.EDGE_HASH
    seed_list = (core.EDGE_SEED,) + SEEDS
    sets = {}
    for name, seed in zip(SETS, seed_list):
        ids = np.random.default_rng(seed).choice(len(pool), 136, replace=False).tolist()
        if name == "original":
            assert ids == original_ids
        edges = pool[ids]
        sets[name] = {"seed": seed, "pair_indices": ids, "edges": edges.tolist(), "edge_sha256": edge_sha(edges)}
    random_seeds = protocol.read_json(RANDOM_CONFIG)["seeds"]
    assert random_seeds == list(range(101, 121))
    return {
        "study": "census-candidate-sampling-20261212-v1",
        "base_config_sha256": FROZEN_CONFIG_SHA,
        "pool_size": len(pool), "candidate_count": 136, "endpoint_order": "row-major y,x; first endpoint precedes second",
        "sampling": "numpy.default_rng (PCG64).choice(1176, 136, replace=False); draw order retained",
        "sets": sets, "budgets": list(protocol.BUDGETS), "random_seeds": random_seeds,
        "random_paths": {str(seed): np.random.default_rng(seed).permutation(136).tolist() for seed in random_seeds},
    }


def validate(spec):
    pool = pairs()
    assert spec["base_config_sha256"] == FROZEN_CONFIG_SHA
    assert tuple(spec["budgets"]) == protocol.BUDGETS
    assert set(spec["sets"]) == set(SETS)
    distinct = set()
    for name, seed in zip(SETS, (core.EDGE_SEED,) + SEEDS):
        d = spec["sets"][name]
        ids = d["pair_indices"]
        assert len(set(ids)) == 136 and all(0 <= i < 1176 for i in ids)
        assert d["seed"] == seed and pool[ids].tolist() == d["edges"]
        assert d["edge_sha256"] == edge_sha(d["edges"])
        distinct.add(tuple(sorted(ids)))
    assert len(distinct) == len(SETS)
    assert spec["sets"]["original"]["edge_sha256"] == core.EDGE_HASH
    assert spec["random_seeds"] == list(range(101, 121))
    assert set(spec["random_paths"]) == set(map(str, spec["random_seeds"]))
    assert all(sorted(path) == list(range(136)) for path in spec["random_paths"].values())


if __name__ == "__main__":
    path = HERE / "candidate_sets.json"
    frozen = design()
    validate(frozen)
    if path.exists():
        assert protocol.read_json(path) == frozen, "Frozen candidate design differs on this machine"
    else:
        protocol.write_json(path, frozen)
    print(path)

"""Verbatim reuse of the audited GACT implementation from the 2026-10-24 KITTI
five-fold run (final_runner_fold_v3_20261024/ga.py + core.chunked_fitness),
with only the io_utils helpers (canonical_hash/write_json) inlined.

Provenance: files copied unmodified in logic; the KITTI run used exactly this
GA (50 runs x 6000 exact clipped-EPE4 evaluations, population 50, checkpoints
with RNG state) under a config whose forbidden list bans test-scene fitness and
reuse of leaked masks. GA params for M1: population 50, budget 6000, seeds
101/203/307/409/503 (same aggregation as the transport check).
"""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
import numpy as np


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, data):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


# ---- verbatim from ga.py (helpers inlined above) ----

def repair(child, m):
    outside = [v for v in range(m) if v not in set(child)]
    seen = set(); result = []
    for v in child:
        v = int(v)
        if v in seen:
            v = outside.pop()
        seen.add(v); result.append(v)
    return result


def initial(k, seed, m, population, identity):
    masks = [np.random.default_rng(seed+7919*i).choice(m, k, replace=False).tolist() for i in range(population)]
    return {'identity': identity, 'k': k, 'seed': seed, 'm': m, 'population_size': population, 'rng': np.random.default_rng(seed).bit_generator.state, 'evals': 0, 'population': [], 'fits': [], 'pending': masks, 'pending_fits': [None]*population, 'pending_at': 0, 'best': None, 'best_fitness': None, 'history': [{'evals': 0, 'best_fitness': None}], 'fitness_seconds': 0., 'wall_seconds': 0., 'complete': False}


def advance(state, fitness, budget=6000, milestones=(1500, 3000, 6000), checkpoint=None, stop_after=None, notify=None):
    """stop_after simulates interruption at a committed objective count."""
    rng = np.random.default_rng(); rng.bit_generator.state = state['rng']
    started = time.perf_counter(); prior_wall = state['wall_seconds']
    while state['evals'] < budget:
        if state['pending_at'] == len(state['pending']):
            state['population'] = state['pending']; state['fits'] = state['pending_fits']
            children = [list(state['best'])]
            while len(children) < state['population_size']:
                i, j = rng.integers(0, len(state['population']), 2)
                a, b = (state['population'][int(i)], state['population'][int(j)]) if state['fits'][int(i)] <= state['fits'][int(j)] else (state['population'][int(j)], state['population'][int(i)])
                child = np.where(rng.random(state['k']) < .5, a, b).tolist()
                if rng.random() < .25:
                    pos = int(rng.integers(0, state['k']))
                    outside = np.setdiff1d(np.arange(state['m']), child)
                    child[pos] = int(outside[int(rng.integers(0, len(outside)))])
                children.append(repair(child, state['m']))
            state['pending'] = children
            state['pending_fits'] = [state['best_fitness']]+[None]*(len(children)-1)
            state['pending_at'] = 1  # carried elite is not an objective evaluation
        boundary = min([v for v in milestones if v > state['evals']]+[budget])
        if stop_after is not None:
            boundary = min(boundary, stop_after)
        size = min(len(state['pending'])-state['pending_at'], boundary-state['evals'], budget-state['evals'])
        if size <= 0:
            break
        lo = state['pending_at']; hi = lo+size
        t = time.perf_counter()
        values = np.asarray(fitness(state['pending'][lo:hi]), np.float64)
        state['fitness_seconds'] += time.perf_counter()-t
        if values.shape != (size,) or not np.isfinite(values).all():
            raise ValueError('Invalid GA fitness output')
        for offset, value in enumerate(values):
            if state['best_fitness'] is None or value < state['best_fitness']:
                state['best_fitness'] = float(value)
                state['best'] = list(state['pending'][lo+offset])
        state['pending_fits'][lo:hi] = values.tolist()
        state['pending_at'] = hi; state['evals'] += size
        if state['evals'] in milestones:
            state['history'].append({'evals': state['evals'], 'best_fitness': state['best_fitness']})
            if notify:
                notify(state)
        state['rng'] = rng.bit_generator.state
        state['wall_seconds'] = prior_wall+time.perf_counter()-started
        state['complete'] = state['evals'] == budget
        if checkpoint:
            state.pop('state_sha256', None)
            state['state_sha256'] = canonical_hash(state)
            write_json(Path(checkpoint), state)
        if stop_after is not None and state['evals'] >= stop_after:
            return state
    state['complete'] = state['evals'] == budget
    return state


def load_or_initial(path, identity, k, seed, m=136, population=50):
    path = Path(path)
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        digest = state.pop('state_sha256', None)
        if digest != canonical_hash(state):
            raise ValueError('GA checkpoint content checksum mismatch')
        if state['identity'] != identity or (state['k'], state['seed'], state['m'], state['population_size']) != (k, seed, m, population):
            raise ValueError('GA checkpoint configuration/data identity mismatch')
        return state
    return initial(k, seed, m, population, identity)


# ---- verbatim from core.py: chunked_fitness (exact clipped EPE4) ----

def chunked_fitness(costs, valid, truth, masks, weights=None, block=64):
    """Exact clipped EPE4, bounded temporary memory, smallest-disparity ties."""
    n, nd, m = costs.shape
    if not n or valid.shape != (n, nd) or len(truth) != n or not np.all(valid.any(1)):
        raise ValueError('Invalid fitness sample set')
    W = np.zeros((m, len(masks)), np.float32)
    for j, mask in enumerate(masks):
        ids = np.asarray(mask, int)
        if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= m)):
            raise ValueError('Invalid mask')
        W[ids, j] = 1
    weights = np.ones(n, np.float64) if weights is None else np.asarray(weights, np.float64)
    if weights.shape != (n,) or not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Invalid weights')
    sums = np.zeros(len(masks), np.float64)
    for lo in range(0, n, block):
        hi = min(lo+block, n)
        T = np.asarray(costs[lo:hi], np.float32).reshape(-1, m)
        C = (T @ W).reshape(hi-lo, nd, len(masks))
        C[~valid[lo:hi]] = np.inf
        pred = C.argmin(1)
        sums += (np.minimum(np.abs(pred-truth[lo:hi, None]), 4)*weights[lo:hi, None]).sum(0)
    return sums / weights.sum()

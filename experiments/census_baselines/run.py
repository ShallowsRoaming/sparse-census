"""Additional fixed Census baselines with per-scene atomic checkpoints."""
import argparse
import csv
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from paper_unified import engine, protocol
from paper_unified.configure import local_config

CONF = protocol.read_json(HERE / 'config.json')
BUDGETS = CONF['budgets']
SEEDS = CONF['seeds']
CORE = engine.core
OLD = ROOT / 'paper_results_20261103'
OFFICIAL = OLD / 'official_kitti'
DLL = OFFICIAL / 'local_score.dll'
FROZEN = OLD / 'shards/M2_all/paper_project/config.frozen.json'
ORIGINAL = OFFICIAL / 'merged/per_scene_metrics_official_png.csv'
KITTI_ROOT = ROOT / 'e7_kaggle_20261022/kaggle_push/results_indomain/kitti/training'
FOLDS = ROOT / 'final_runner_fold_v3_20261024/protocol_original/reference_folds.csv'


def center_core():
    spec = importlib.util.spec_from_file_location('independent_center_core', CORE.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.M = 48
    module.A = np.zeros((48, 2), dtype=np.int16)
    module.B = np.array([(y,x) for y in range(-3,4) for x in range(-3,4)
                         if (y,x) != (0,0)], dtype=np.int16)
    return module


def atomic_json(path, data):
    temp = path.with_suffix('.partial')
    protocol.write_json(temp, data)
    temp.replace(path)


class OfficialScore:
    def __init__(self):
        # Keep the DLL directory handle open for the program lifetime.
        gcc_dir = Path('D:/msys64/ucrt64/bin')
        self.dll_dir = os.add_dll_directory(str(gcc_dir)) if os.name == 'nt' and gcc_dir.exists() else None
        self.dll = ctypes.CDLL(str(DLL))
        floatptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        longptr = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
        self.score = self.dll.score
        self.score.argtypes = [floatptr, floatptr, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.c_char_p, longptr]
        self.score.restype = ctypes.c_int

    def __call__(self, gt, pred, roundtrip=b''):
        h, w = pred.shape
        out = np.zeros(4, dtype=np.int64)
        rc = self.score(np.ascontiguousarray(np.where(gt > 0, gt, -1), dtype=np.float32),
                        np.ascontiguousarray(pred, dtype=np.float32), w, h, 1,
                        roundtrip, out)
        if rc:
            raise RuntimeError(f'Official scoring failed ({rc})')
        return int(out[0]), int(out[1])


def catalog():
    return {seed: np.random.default_rng(seed).permutation(136).tolist() for seed in SEEDS}


def inputs():
    frozen = protocol.read_json(FROZEN)
    config = local_config(ROOT, KITTI_ROOT, FOLDS)
    assert CORE.EDGE_HASH == frozen['edge_sha256']
    assert BUDGETS == frozen['budgets']
    assert all(n == 256 for n in frozen['dmax'].values())
    for ds, data in config['datasets'].items():
        assert {s['id']: s for s in data['scenes']} == {
            s['id']: s for s in frozen['datasets'][ds]['scenes']}
    return frozen, config


def load_checked(frozen, data, scene, ds):
    for key in ('left', 'right', 'gt'):
        p = protocol.resolve(data, scene, key)
        assert protocol.file_hash(p) == frozen['input_manifest'][f'{ds}/{scene["id"]}/{key}']['sha256'], p
    return engine.load_scene(data, scene, ds)


def smoke_check(center, permutations):
    assert len(SEEDS) == 20 and len(set(SEEDS)) == len(SEEDS)
    assert permutations == catalog()
    for perm in permutations.values():
        assert sorted(perm) == list(range(136))
        prefixes = [set(perm[:k]) for k in BUDGETS]
        assert all(len(s) == k for s,k in zip(prefixes, BUDGETS))
        assert all(a < b for a,b in zip(prefixes, prefixes[1:]))
    assert np.all(center.A == 0) and len(set(map(tuple, center.B))) == 48
    img = np.full((9,9), 7, np.float32)
    img[3,3], img[3,4], img[3,5] = 6, 7, 8
    bits = center.image_bits(img)[3,4]
    np.testing.assert_array_equal(bits, [img[3,4] > img[3+y,4+x] for y,x in center.B])
    assert bits.sum() == 1


def evaluate_scene(args, ds, scene, data, frozen, baseline, permutations, center, official, identity, predict=None):
    predict = packed_wta if predict is None else predict
    name = scene['id']
    directory = args.out / ds
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / f'{name}.json'
    if checkpoint.exists():
        record = protocol.read_json(checkpoint)
        assert record['identity'] == identity
        assert len(record['rows']) == (2 if args.pilot else 141)
        qual = directory / record['qualitative_file']
        assert protocol.file_hash(qual) == record['qualitative_sha256']
        return False
    left, right, gt = load_checked(frozen, data, scene, ds)
    dense = ds == 'KITTI'
    if dense:
        left, right = (np.pad(a, 7, mode='reflect') for a in (left, right))
    rows = []
    qualitative = {}
    start = time.monotonic()
    used_seeds = SEEDS[:1] if args.pilot else SEEDS

    def record(p, method, seed, k):
        if dense:
            p = p[7:-7,7:-7]
            assert np.all((p >= 0) & (p <= np.arange(p.shape[1])))
        metric = engine.metrics(p, gt, ds, 256)
        if dense:
            err, n = official(gt, p)
            assert n == metric['valid_pixels']
            metric['error_pixels'] = err
        assert metric['valid_pixels'] == int(baseline['valid_pixels'])
        assert metric['eval_support_sha256'] == baseline['eval_support_sha256']
        rows.append(dict(dataset=ds, scene_id=name, family_id=scene.get('family', ''),
                         fold_id=scene.get('fold', scene.get('family','M1_all')),
                         method_id=method, seed=seed, K=k, **metric,
                         prediction_sha256=protocol.array_hash(p)))
        if k == CONF['qualitative_k'] and seed in (0, CONF['qualitative_seed']):
            support = np.isfinite(gt) & (gt > 0) if dense else engine.mb_io.omega_all(gt, 256)
            prediction = p.astype(np.float32)
            if dense:
                prediction = np.maximum(prediction, np.float32(1/256))
            abs_error = np.abs(prediction-gt)
            outliers = abs_error > 3
            if dense:
                relative = np.divide(abs_error, gt, out=np.zeros_like(gt), where=support)
                outliers &= relative.astype(np.float64) > .05
            assert (outliers & support).sum() == metric['error_pixels']
            qualitative[f'{method}_prediction'] = p
            qualitative[f'{method}_error'] = np.where(support, abs_error, np.nan)
            qualitative[f'{method}_outlier'] = outliers & support
            qualitative['evaluation_support'] = support

    # Pack the source image bit planes once. A subset mask retains original
    # bit positions, which is equivalent to repacking selected bits contiguously.
    lb = CORE.pack_bits(CORE.image_bits(left), list(range(136)))
    rb = CORE.pack_bits(CORE.image_bits(right), list(range(136)))
    for seed in used_seeds:
        for k in ([48] if args.pilot else BUDGETS):
            word_masks = np.zeros(3, dtype=np.uint64)
            for edge in permutations[seed][:k]:
                word_masks[edge//64] |= np.uint64(1) << np.uint64(edge%64)
            p = predict(lb, rb, word_masks)
            if args.pilot:
                naive = CORE.wta_full_image(left, right, permutations[seed][:k], 256)
                np.testing.assert_array_equal(p, naive)
            record(p, 'Random', seed, k)
    record(center.wta_full_image(left, right, list(range(48)), 256), 'Center48', 0, 48)

    if args.pilot:
        full = CORE.wta_full_image(left, right, permutations[SEEDS[0]], 256)
        np.testing.assert_array_equal(full, predict(
            lb, rb, np.asarray([2**64-1, 2**64-1, 255], np.uint64)))
        if dense:
            full = full[7:-7,7:-7]
            png = os.fsencode(directory / f'{name}_official_probe.png')
            assert official(gt, full) == official(gt, full, png)
            assert official(gt, full) == (int(baseline['error_pixels']), int(baseline['valid_pixels']))
        assert protocol.array_hash(full) == baseline['prediction_sha256']
    qual = directory / f'{name}_K48.npz'
    tmp = directory / f'{name}_K48.partial.npz'
    np.savez_compressed(tmp, **qualitative)
    tmp.replace(qual)
    atomic_json(checkpoint, dict(identity=identity, rows=rows, seconds=time.monotonic()-start,
                                 qualitative_file=qual.name, qualitative_sha256=protocol.file_hash(qual)))
    return True


NATIVE = HERE / 'packed_wta.dll'
Native = None


def packed_wta(lb, rb, masks):
    global Native
    if Native is None:
        Native = ctypes.CDLL(str(NATIVE))
        Native.packed_census_wta.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*2 + [ctypes.c_void_p]
        Native.packed_census_wta.restype = None
    _, h, w = lb.shape
    pred = np.empty((h, w), np.int16)
    Native.packed_census_wta(*(v.ctypes.data for v in (lb, rb, masks)),
                            h, w, pred.ctypes.data)
    return pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--part', type=int, default=0)
    parser.add_argument('--parts', type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.part < args.parts
    args.out.mkdir(parents=True, exist_ok=True)
    frozen, config = inputs()
    center, permutations = center_core(), catalog()
    smoke_check(center, permutations)
    official = OfficialScore()
    identity = protocol.digest(dict(protocol=CONF, permutations=permutations, pilot=args.pilot,
                                    freeze=frozen['config_sha256'], source=protocol.file_hash(Path(__file__)),
                                    core=protocol.file_hash(Path(CORE.__file__)), official=protocol.file_hash(DLL), native=protocol.file_hash(NATIVE)))
    record_path = args.out / f'configuration_{args.part}.json'
    atomic_json(record_path, dict(identity=identity, config=CONF, permutations=permutations,
                                  candidate_edges=np.column_stack((CORE.A,CORE.B)).tolist(),
                                  edge_sha256=CORE.EDGE_HASH, original_config=frozen['config_sha256']))
    with ORIGINAL.open(encoding='utf-8-sig', newline='') as f:
        baselines = {(r['dataset'],r['scene_id']):r for r in csv.DictReader(f)
                     if r['method_id'] == 'Full136'}
    assert len(baselines) == 228
    jobs = [(ds, scene, data) for ds,data in sorted(config['datasets'].items())
            for scene in data['scenes']]
    if args.pilot:
        pilot_names = {'M1':'Adirondack', 'M2':'Backpack', 'KITTI':'000000_10'}
        jobs = [(ds,s,d) for ds,s,d in jobs if s['id'] == pilot_names[ds]]
    jobs = jobs[args.part::args.parts]
    start = time.monotonic()
    executed = 0
    for i,(ds,scene,data) in enumerate(jobs,1):
        fresh = evaluate_scene(args,ds,scene,data,frozen,baselines[ds,scene['id']],
                               permutations,center,official,identity)
        executed += int(fresh)
        elapsed = time.monotonic()-start
        eta = elapsed/executed*(len(jobs)-i) if executed else None
        print(f'{i}/{len(jobs)} {ds}/{scene["id"]} fresh={fresh} elapsed={elapsed:.1f}s eta={eta}', flush=True)


if __name__ == '__main__':
    main()

"""Build qualitative-figure inputs from the reader's verified benchmark data."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
from paper_unified import protocol
from paper_unified.vendor import mb_io

METHODS = {'B': 'B_uniform_far_full', 'C': 'C_ruleM_full', 'D': 'D_ruleM_diag'}


def prepare_visual_inputs(config_path, output):
    config = protocol.read_json(config_path)
    protocol.check_config(config)
    visual = ROOT / 'results/visual_cases'
    meta = protocol.read_json(visual / 'visual_cases.json')
    expected = {}
    with gzip.open(ROOT / 'results/wta/scene_metrics.csv.gz', 'rt', encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['K'] == '64' and row['method_id'] in METHODS.values():
                expected[row['dataset'], row['scene_id'], row['method_id']] = row
    for case in meta['scenes']:
        ds, name = case['dataset'], case['scene']
        data = config['datasets'][ds]
        scene = next(s for s in data['scenes'] if s['id'] == name)
        protocol.verify_scene(config, ds, data, scene)
        with Image.open(protocol.resolve(data, scene, 'left')) as image:
            rgb = np.asarray(image.convert('RGB'))
        gt_path = protocol.resolve(data, scene, 'gt')
        if ds == 'KITTI':
            gt = np.asarray(Image.open(gt_path), dtype=np.float32) / 256
            support = np.isfinite(gt) & (gt > 0)
        else:
            gt = mb_io.read_pfm(gt_path)[0]
            support = mb_io.omega_all(gt, 256)
        x, y, w, h = case['roi']
        crop = np.s_[y:y+h, x:x+w]
        available = np.isfinite(gt) & (gt > 0 if ds == 'KITTI' else gt >= 0)
        if float(gt[support].max()) != case['upper_disparity']:
            raise ValueError(f'Disparity display range changed for {name}')
        arrays = dict(rgb=rgb, gt=gt[crop], support=support[crop], available=available[crop])
        for key, method in METHODS.items():
            row = expected[ds, name, method]
            path = visual / 'predictions' / ds / f'{name}_{method}_K64_S0.npy'
            if protocol.file_hash(path) != row['prediction_file_sha256']:
                raise ValueError(f'Archived prediction changed: {path}')
            pred = np.load(path, allow_pickle=False)
            if protocol.array_hash(pred) != row['prediction_sha256'] or protocol.array_hash(support) != row['eval_support_sha256']:
                raise ValueError(f'Prediction or evaluation support changed: {name}/{method}')
            if ds == 'KITTI':
                estimate = np.maximum(pred.astype(np.float32), np.float32(1/256))
                err = np.abs(gt - estimate)
                ratio = np.divide(err, np.abs(gt), out=np.zeros_like(err), where=support)
                bad = (err > 3) & (ratio.astype(np.float64) > .05)
            else:
                bad = np.abs(pred.astype(np.float64) - gt.astype(np.float64)) > 3
            bad &= support
            counts = int(bad.sum()), int(support.sum())
            if counts != (int(row['error_pixels']), int(row['valid_pixels'])) or not np.isclose(100 * counts[0] / counts[1], case['error_pct'][key], atol=1e-10, rtol=0):
                raise ValueError(f'Archived scene score differs: {name}/{method}')
            arrays['pred_' + key] = pred[crop]
            arrays['bad_' + key] = bad[crop]
        np.savez_compressed(output / f'{name}.npz', **arrays)
        print(f'{ds}/{name}: verified prediction, input and error counts', flush=True)
    shutil.copyfile(visual / 'visual_cases.json', output / 'visual_cases.json')

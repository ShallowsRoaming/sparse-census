"""Middlebury M1/M2 IO, family manifest, and evaluation metrics.

Adapts the frozen E8 census backend (e9_20261025/e8) to Middlebury data.
Core cost/WTA math is NOT modified here: this module only provides IO
(PFM/nocc/paths), the 12-family LOFO manifest, and the Middlebury evaluation
omega sets (legal zero disparity, unlike KITTI's gt>0 convention).
"""
from __future__ import annotations
import hashlib, json, struct
from pathlib import Path
import numpy as np

MARGIN = 7          # same strict interior as e8 (7x7 descriptor + 9x9 agg)
DMAX = 256          # covers official Q ndisp<=200; frozen protocol value

# 12 families / 15 pairs, frozen from the plan v1.1 section 3.1.
# Exposure/lighting variants belong to the SAME family (LOFO holds them out together).
FAMILIES = [
    (1,  ['Adirondack']),
    (2,  ['ArtL']),
    (3,  ['Jadeplant']),
    (4,  ['Motorcycle', 'MotorcycleE']),
    (5,  ['Piano', 'PianoL']),
    (6,  ['Pipes']),
    (7,  ['Playroom']),
    (8,  ['Playtable', 'PlaytableP']),
    (9,  ['Recycle']),
    (10, ['Shelves']),
    (11, ['Teddy']),
    (12, ['Vintage']),
]
ALL_PAIRS = [s for _, members in FAMILIES for s in members]
FAMILY_OF = {s: fid for fid, members in FAMILIES for s in members}
assert len(ALL_PAIRS) == 15 and len(FAMILIES) == 12


def family_pairs(family):
    """Pairs of one family id (int or 'ALL' = all 15)."""
    if family == 'ALL':
        return list(ALL_PAIRS)
    fid = int(family)
    for fid_, members in FAMILIES:
        if fid_ == fid:
            return list(members)
    raise ValueError(f'unknown family {family}')


def fit_pairs(family):
    """Training pairs = all 15 minus the held-out family (M1 LOFO).
    'ALL' (M2 training) uses every pair; nothing is held out."""
    if family == 'ALL':
        return list(ALL_PAIRS)
    held = set(family_pairs(family))
    return [s for s in ALL_PAIRS if s not in held]


def scene_paths(trainingQ_root, scene):
    root = Path(trainingQ_root) / scene
    for f in ('im0.png', 'im1.png', 'disp0GT.pfm', 'mask0nocc.png'):
        if not (root / f).is_file():
            raise FileNotFoundError(f'{root/f}')
    return root


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_pfm(path):
    """Middlebury PFM. Returns (float32 array [h,w], scale_line).

    Empirically verified on MiddEval3 trainingQ: stored samples ARE pixel
    disparities (e.g. Adirondack Q finite range 9.46..63.04); the negative
    scale line only flags little-endian storage. inf marks invalid pixels.
    Rows are stored bottom-up and flipped on read.
    """
    with open(path, 'rb') as f:
        magic = f.readline().strip()
        if magic not in (b'Pf', b'PF'):
            raise ValueError(f'{path}: not a PFM file ({magic})')
        w, h = map(int, f.readline().split())
        scale_line = f.readline().strip()
        scale = float(scale_line)
        dtype = '<f4' if scale < 0 else '>f4'
        data = np.fromfile(f, dtype=dtype)
    if data.size != w * h:
        raise ValueError(f'{path}: expected {w}*{h} samples, got {data.size}')
    arr = np.flipud(data.reshape(h, w)).astype(np.float32)
    if magic == b'PF':
        raise ValueError(f'{path}: color PFM not expected for disparity GT')
    return arr, scale_line


def read_gray(path):
    """Same luminance convention as e8 read_pair: RGB->float32 [.299,.587,.114]."""
    from PIL import Image
    raw = np.asarray(Image.open(path)).astype(np.float32)
    if raw.ndim == 3:
        if raw.shape[2] != 3:
            raise ValueError(f'Expected 3-channel RGB {path}')
        raw = raw @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError(f'Expected grayscale/RGB {path}')
    return raw


def read_nocc(path):
    """mask0nocc.png: 255=non-occluded valid, 128=occluded but GT exists, 0=no GT."""
    from PIL import Image
    m = np.asarray(Image.open(path))
    if m.ndim != 2:
        raise ValueError(f'Expected single-channel nocc mask {path}')
    return m


def omega_all(gt, dmax=DMAX):
    """Method-independent evaluation set: finite GT, legal rounded disparity,
    strict 7-px interior, x >= d0+7 (searchability), legal zero disparity kept."""
    h, w = gt.shape
    yy, xx = np.indices(gt.shape)
    d0 = np.rint(np.where(np.isfinite(gt), gt, -1.0)).astype(np.int32)
    return (np.isfinite(gt) & (d0 >= 0) & (d0 < dmax) &
            (yy >= MARGIN) & (yy < h - MARGIN) & (xx >= MARGIN) & (xx < w - MARGIN) &
            (xx >= d0 + MARGIN))


def mb_metrics(pred, gt, nocc, dmax=DMAX):
    """bad1..bad4 (err>th) and EPE on Omega_all / Omega_nonocc, plus coverage.

    Unpredicted pixels (pred<0) on Omega count as errors with EPE contribution
    dmax (documented, method-independent); coverage is reported separately.
    All rates are ratios in [0,1]; EPE is in pixels.
    """
    gt = np.asarray(gt, dtype=np.float64)
    om_all = omega_all(gt, dmax)
    om_non = om_all & (nocc == 255)
    out = {}
    for tag, om in (('all', om_all), ('nonocc', om_non)):
        n = int(om.sum())
        if n == 0:
            raise ValueError('Empty evaluation omega')
        p = pred[om].astype(np.float64)
        gtv = gt[om]
        err = np.abs(p - gtv)
        miss = p < 0
        out[f'n_{tag}'] = n
        out[f'coverage_{tag}'] = float(np.mean(~miss))
        out[f'bad1_{tag}'] = float(np.mean((err > 1) | miss))
        out[f'bad2_{tag}'] = float(np.mean((err > 2) | miss))
        out[f'bad3_{tag}'] = float(np.mean((err > 3) | miss))
        out[f'bad4_{tag}'] = float(np.mean((err > 4) | miss))
        out[f'epe_{tag}'] = float(np.mean(np.where(miss, float(dmax), err)))
    return out


def dataset_manifest(trainingQ_root):
    """SHA256 of every file used by M1; frozen into configs and audit."""
    root = Path(trainingQ_root)
    man = {}
    for scene in ALL_PAIRS:
        d = scene_paths(root, scene)
        for f in ('im0.png', 'im1.png', 'disp0GT.pfm', 'mask0nocc.png'):
            man[f'{scene}/{f}'] = sha256_file(d / f)
    return man


def json_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

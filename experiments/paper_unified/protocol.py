from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .vendor import core, mb_io

BUDGETS = (8, 16, 24, 32, 48, 64, 96)
METHODS = ('C_ruleM_full', 'D_ruleM_diag', 'A_local_full', 'B_uniform_far_full', 'GACT', 'Full136')
M2_SCENES = ('Backpack', 'Bicycle1', 'Cable', 'Classroom1', 'Couch', 'Flowers', 'Mask', 'Shopvac', 'Sticks', 'Storage', 'Sword1', 'Sword2', 'Umbrella')

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def array_hash(a):
    a = np.ascontiguousarray(a)
    return digest({'dtype': str(a.dtype), 'shape': a.shape, 'bytes': hashlib.sha256(a.tobytes()).hexdigest()})

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def source_manifest():
    root = Path(__file__).parent
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob('*.py'))}

def template():
    return {'status': 'DRAFT', 'protocol_id': 'paper-v8-unified-v1',
            'edge_sha256': core.EDGE_HASH, 'budgets': list(BUDGETS),
            'reference_k': 64, 'anchors': 512, 'sampling_seed': 20261024,
            'lambda_zero': 'error', 'gact_seeds': [101,203,307,409,503],
            'gact_budget': 6000, 'gact_population': 50,
            'gact_fitness': 'clipped_EPE4_training_anchors',
            'training_gt_rounding': 'numpy_rint', 'training_weighting': 'pooled_valid_anchors',
            'dmax': {'M1':256, 'M2':256, 'KITTI':256},
            'kitti_boundary': 'reflect7_before_strict_wta_then_crop',
            'middlebury_support': 'frozen_omega_all',
            'data_conversion_note': 'M2 custom Q: verify source conversion manifest before freezing',
            'datasets': {}}

def check_config(c, frozen=True):
    if frozen and c.get('status') != 'FROZEN': raise ValueError('Config must be explicitly frozen with freeze command')
    if c.get('edge_sha256') != core.EDGE_HASH or c.get('budgets') != list(BUDGETS): raise ValueError('Paper edge dictionary/budgets mismatch')
    if not 1 <= c['reference_k'] <= core.M or c['anchors'] < 2: raise ValueError('Invalid reference K / anchors')
    if c['lambda_zero'] != 'error': raise ValueError('Only explicit fail-loud Rule M corner policy implemented')
    seeds=c['gact_seeds']
    if len(seeds)!=5 or len(set(seeds))!=5 or any(type(s)!=int for s in seeds): raise ValueError('Exactly five distinct integer GA seeds required')
    if c['gact_population']<2 or c['gact_budget']<c['gact_population']: raise ValueError('Invalid GACT budget')
    exact={'gact_fitness':'clipped_EPE4_training_anchors','training_gt_rounding':'numpy_rint',
           'training_weighting':'pooled_valid_anchors','kitti_boundary':'reflect7_before_strict_wta_then_crop',
           'middlebury_support':'frozen_omega_all'}
    for k,v in exact.items():
        if c.get(k)!=v: raise ValueError(f'Unsupported explicit policy {k}')
    if not c['datasets']: raise ValueError('No datasets configured')
    for ds,data in c['datasets'].items():
        if ds not in ('M1','M2','KITTI'): raise ValueError('Unknown dataset')
        if not 5 <= c['dmax'][ds] <= 32767: raise ValueError('Invalid dmax')
        scenes=data['scenes']
        if len({s['id'] for s in scenes})!=len(scenes): raise ValueError('Duplicate scene ID')
        if ds=='M1':
            expected={s:str(f) for f,ss in mb_io.FAMILIES for s in ss}
            if {s['id']:str(s['family']) for s in scenes} != expected: raise ValueError('M1 must use exact 15-scene/12-family map')
        elif ds=='M2':
            if {s['id'] for s in scenes}!=set(M2_SCENES): raise ValueError('M2 must contain exact 13 additional scenes')
            if 'M1' not in c['datasets'] or c['dmax']['M1']!=c['dmax']['M2']: raise ValueError('M2 requires M1 training and unchanged disparity search')
        else:
            if {s['id'] for s in scenes}!={f'{i:06d}_10' for i in range(200)}: raise ValueError('KITTI needs exact 200 first-frame IDs')
            folds={str(s['fold']) for s in scenes}
            if len(folds)!=5 or any(sum(str(s['fold'])==f for s in scenes)!=40 for f in folds): raise ValueError('KITTI requires five fixed folds of 40')
        for s in scenes:
            if not all(isinstance(s.get(k),str) and s[k] for k in ('left','right','gt')): raise ValueError('Scene needs left/right/gt paths')
    if frozen:
        if c.get('source_manifest')!=source_manifest(): raise ValueError('Code changed since protocol freeze; create a new frozen config')
        probe=dict(c); saved=probe.pop('config_sha256', None)
        if saved!=digest(probe): raise ValueError('Config checksum mismatch')

def resolve(data, scene, key):
    return (Path(data['root']) / scene[key]).resolve()

def freeze(c, out):
    if Path(out).exists(): raise FileExistsError('Refusing to overwrite frozen configuration')
    if c.get('status')!='DRAFT' or 'config_sha256' in c: raise ValueError('Freeze requires a fresh DRAFT configuration')
    check_config(c, frozen=False)
    manifest={}
    for ds,data in c['datasets'].items():
        for s in data['scenes']:
            for key in ('left','right','gt'):
                p=resolve(data,s,key)
                manifest[f'{ds}/{s["id"]}/{key}']={'path':str(p),'sha256':file_hash(p)}
    c=dict(c);c['status']='FROZEN';c['source_manifest']=source_manifest();c['input_manifest']=manifest
    c['config_sha256']=digest(c)
    write_json(out,c)
    return c

def split(c, ds, fold):
    data=c['datasets']['M1' if ds=='M2' else ds]
    if ds=='M2':
        if str(fold)!='M1_all': raise ValueError('M2 fold must be M1_all')
        return data, data['scenes'], c['datasets']['M2'], c['datasets']['M2']['scenes']
    field='family' if ds=='M1' else 'fold'
    fit=[s for s in data['scenes'] if str(s[field])!=str(fold)]
    test=[s for s in data['scenes'] if str(s[field])==str(fold)]
    if not fit or not test: raise ValueError('Empty fit or test partition')
    return data,fit,data,test

def verify_scene(c,ds,data,scene):
    for key in ('left','right','gt'):
        ref=c['input_manifest'][f'{ds}/{scene["id"]}/{key}']
        p=resolve(data,scene,key)
        if str(p)!=ref['path'] or file_hash(p)!=ref['sha256']: raise ValueError(f'Input changed: {ds}/{scene["id"]}/{key}')

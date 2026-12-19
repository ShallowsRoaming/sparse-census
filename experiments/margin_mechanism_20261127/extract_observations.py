"""Recover only the original training-anchor margins from the frozen M1 fit."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import os
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_unified.vendor import core, mb_io


ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT.parents[1] / 'configs'
INPUTS = ROOT.parents[1] / 'results/frozen_fits/M2/fold_M1_all'
DATA = Path(os.environ.get('CENSUS_MARGIN_OUTPUT', ROOT.parents[1] / 'runs/margin_mechanism'))
DEFAULT_IMAGES = ROOT.parent / 'middlebury_data/MiddEval3/trainingQ'
STRATA = tuple(f'local_{d:+d}' for d in core.LOCAL_SHIFTS) + tuple(
    f'distant_{lo}_{hi}' for lo, hi in core.BINS)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(name):
    path = CONFIGS/'formal_protocol_frozen.json' if name == 'config.frozen.json' else INPUTS/name
    return json.loads(path.read_text(encoding='utf-8'))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def frozen_inputs():
    config, freeze, mining, paths = (read_json(name) for name in
        ('config.frozen.json', 'freeze.json', 'mining.json', 'paths.json'))
    assert config['config_sha256'] == freeze['config_sha256']
    assert config['config_sha256'] == digest({k:v for k,v in config.items() if k!='config_sha256'})
    assert freeze['freeze_sha256'] == digest({k:v for k,v in freeze.items() if k!='freeze_sha256'})
    for name in ('training_moments.npz', 'mining.json', 'paths.json'):
        assert file_hash(INPUTS/name) == freeze['artifact_hashes'][name], name
    assert digest(paths) == freeze['paths_sha256']
    assert digest(mining['decisions']) == mining['mining_sha256'] == freeze['mining_sha256']
    assert config['edge_sha256'] == core.EDGE_HASH
    coords = np.loadtxt(CONFIGS/'original_candidate_pairs.csv',delimiter=',',skiprows=1,dtype=np.int16)
    np.testing.assert_array_equal(coords[:,0], np.arange(136))
    np.testing.assert_array_equal(coords[:,1:], np.column_stack([core.A,core.B]))
    for name in ('core.py','mb_io.py'):
        assert file_hash(Path(core.__file__).parent/name) == config['source_manifest'][f'vendor/{name}']
    assert freeze['dataset'] == 'M2' and freeze['training_dataset'] == 'M1'
    assert freeze['fold_id'] == 'M1_all' and freeze['frozen_before_test_evaluation']
    assert len(freeze['fit_scene_ids']) == 15
    assert not set(freeze['fit_scene_ids']).intersection(freeze['held_out_scene_ids'])
    return config, freeze, mining, paths


def extract(images):
    config, freeze, mining, _ = frozen_inputs()
    scenes = config['datasets']['M1']['scenes']
    manifest = config['input_manifest']
    assert [s['id'] for s in scenes] == freeze['fit_scene_ids']
    seen = [dict() for _ in scenes]
    scene_index = {s['id']:i for i,s in enumerate(scenes)}
    for name, anchor, g, hard, _ in mining['decisions']:
        key = (anchor,g)
        idx = scene_index[name]
        assert key not in seen[idx]
        seen[idx][key] = hard

    # Columns identify each observation before summing comparison contributions.
    columns = ('scene_index','anchor_index','row','col','reference_disp','competitor_disp')
    chunks, indexes = ([[] for _ in STRATA] for _ in range(2))
    reference = np.asarray(freeze['reference_mask'])
    assert len(reference) == freeze['reference_k'] == 64
    ref_failure_counts = np.zeros(len(STRATA),np.int64)
    all_start = perf_counter()
    dmax = config['dmax']['M1']
    disparities = np.arange(dmax)
    for i, (scene, coverage) in enumerate(zip(scenes,freeze['coverage'])):
        sid = scene['id']
        filenames = {k:images/scene[k] for k in ('left','right','gt')}
        for k,path in filenames.items():
            assert file_hash(path) == manifest[f'M1/{sid}/{k}']['sha256'], (sid,k)
        left, right = (mb_io.read_gray(filenames[k]) for k in ('left','right'))
        gt, _ = mb_io.read_pfm(filenames['gt'])
        assert left.shape == right.shape == gt.shape
        pos = core.deterministic_positions(left.shape,sid,config['sampling_seed'],config['anchors'])
        costs = core.anchor_costs(core.image_bits(left),core.image_bits(right),pos,dmax)
        good, local, d0 = core.margin_tensor(costs,pos,gt[pos[:,0],pos[:,1]])
        assert sid == coverage['scene'] and len(pos) == coverage['sampled'] and len(good) == coverage['local_valid']

        def record(g, anchors, competitor, margins):
            assert np.max(np.abs(margins)) <= 81
            index = np.column_stack([np.full(len(anchors),i),anchors,pos[anchors],d0[anchors],competitor])
            chunks[g].append(margins.astype(np.int8))
            indexes[g].append(index.astype(np.int16))
            ref_failure_counts[g] += np.count_nonzero(margins[:,reference].sum(axis=1)<=0)

        for g,offset in enumerate(core.LOCAL_SHIFTS):
            record(g,good,d0[good]+offset,local[:,g])

        # Recheck the archived competitors and smaller-disparity tie rule.
        eligible = core.allowable_mask(pos[good],dmax)
        abs_offset = np.abs(disparities[None,:]-d0[good,None])
        ref_cost = np.take(costs[good],reference,axis=2).sum(axis=2,dtype=np.int32)
        for b,(low,high) in enumerate(core.BINS):
            valid = eligible & (abs_offset>=low) & (abs_offset<=high)
            have = valid.any(axis=1)
            anchors = good[have]
            indices = [key[0] for key in seen[i] if key[1]==b]
            assert set(indices) == set(anchors.tolist()), (sid,b)
            competitor = np.array([seen[i][(anchor,b)] for anchor in anchors],dtype=np.int32)
            np.testing.assert_array_equal(
                competitor,np.where(valid[have],ref_cost[have],np.iinfo(np.int32).max).argmin(axis=1))
            margins = costs[anchors,competitor].astype(np.int16)-costs[anchors,d0[anchors]]
            record(b+len(core.LOCAL_SHIFTS),anchors,competitor,margins)
        elapsed = perf_counter()-all_start
        print(f'{i+1:2d}/{len(scenes)} {sid:12s} verified, elapsed {elapsed:.1f}s, ETA {elapsed*(len(scenes)-i-1)/(i+1):.1f}s',
              flush=True)

    counts = []
    cov_error, mu_error = [], []
    with np.load(INPUTS/'training_moments.npz',allow_pickle=False) as archive:
        mu = np.concatenate([archive['local_mu'],archive['hard_mu']])
        cov = np.concatenate([archive['local_cov'],archive['hard_cov']])
        for g,groups in enumerate(chunks):
            actual_mu, actual_cov, n = core.estimate_moments(groups)
            counts.append(n)
            np.testing.assert_allclose(actual_mu,mu[g],rtol=0,atol=1e-12)
            np.testing.assert_allclose(actual_cov,cov[g],rtol=0,atol=1e-10)
            mu_error.append(float(np.max(np.abs(actual_mu-mu[g]))))
            cov_error.append(float(np.max(np.abs(actual_cov-cov[g]))))
    assert counts == [mining['local_n']]*6 + mining['far_n']
    failure = ref_failure_counts/counts
    np.testing.assert_allclose(
        [core.LOCAL_WEIGHTS@failure[:6],failure[6:].mean()],[mining['L'],mining['F']],rtol=0,atol=1e-12)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA/'training_margin_observations.npz',
        strata=np.asarray(STRATA),metadata_columns=np.asarray(columns),
        scene_ids=np.asarray(freeze['fit_scene_ids']),
        **{f'margin_{g}':np.concatenate(blocks) for g,blocks in enumerate(chunks)},
        **{f'index_{g}':np.concatenate(blocks) for g,blocks in enumerate(indexes)})
    audit = dict(counts=counts,mean_max_absolute_error=mu_error,covariance_max_absolute_error=cov_error,
                 archived_hard_competitors_replayed=True,
                 config_sha256=config['config_sha256'],freeze_sha256=freeze['freeze_sha256'],
                 observations_sha256=file_hash(DATA/'training_margin_observations.npz'))
    (DATA/'observation_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(f'M1-all restored and matched archived moments in {perf_counter()-all_start:.1f}s',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True,
                        help='MiddEval3/trainingQ containing the frozen M1 images and disparities')
    extract(parser.parse_args().images)

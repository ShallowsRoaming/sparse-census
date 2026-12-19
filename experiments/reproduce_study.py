"""Local entry points for the supplemental studies, using the published frozen fits."""
import argparse
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from local_protocol import load_local_config, ROOT
from paper_unified import engine, protocol
from kaggle_objective_study import study

CONFIGS = ROOT / 'configs'
RESULTS = ROOT / 'results'


def records(name):
    with gzip.open(RESULTS / name, 'rt', encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def export(path, rows):
    if rows:
        with path.open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, sorted({key for row in rows for key in row}))
            writer.writeheader()
            writer.writerows(rows)


class LocalContext(study.Context):
    def __init__(self, config, ds, fold, out, native, scope):
        self.c, self.ds, self.fold, self.native = config, ds, fold, native
        self.out = out
        self.run = RESULTS / 'frozen_fits' / ds / ('fold_' + fold)
        self.f = study.read(self.run / 'freeze.json')
        assert self.f['freeze_sha256'] == protocol.digest({k:v for k,v in self.f.items() if k != 'freeze_sha256'})
        for name, expected in self.f['artifact_hashes'].items():
            assert protocol.file_hash(self.run / name) == expected, name
        _, self.fit, _, self.test = protocol.split(config, ds, fold)
        assert self.f['fit_scene_ids'] == [s['id'] for s in self.fit]
        assert self.f['held_out_scene_ids'] == [s['id'] for s in self.test]
        self.fit_ds = 'M1' if ds == 'M2' else ds
        self.paths = study.read(self.run / 'paths.json')
        self.mining = study.read(self.run / 'mining.json')
        with np.load(self.run / 'training_moments.npz', allow_pickle=False) as z:
            self.mu = np.concatenate([z['local_mu'], z['hard_mu']])
            self.cov = np.concatenate([z['local_cov'], z['hard_cov']])
            reference = study.core.greedy_select(z['local_mu'], z['local_cov'], 64, study.core.LOCAL_WEIGHTS).tolist()
        assert reference == self.f['reference_mask']
        lam = self.f['lambda']
        assert lam == self.mining['lambda']
        self.weights = np.r_[(1-lam)*study.core.LOCAL_WEIGHTS, np.full(3,lam/3)]
        for name, mode in [('C_ruleM_full', 'full'), ('D_ruleM_diag', 'diag')]:
            assert study.core.greedy_select(self.mu, self.cov, 136, self.weights, mode).tolist() == self.paths[name]
        inputs = [Path(__file__), Path(study.__file__), Path(study.HERE/'native.cpp'),
                  RESULTS/'wta/scene_metrics.csv.gz']
        if scope['study'] == 'sensitivity':
            inputs += [ROOT/'experiments/kaggle_sensitivity/sensitivity.py',
                       ROOT/'experiments/kaggle_sensitivity/sensitivity_protocol.json']
        if scope['study'] == 'spatial':
            inputs += [ROOT/'experiments/kaggle_backend_study'/name for name in
                       ('backend.py','backend_native.cpp','generate_native.py','vendor/PROVENANCE.json')]
            inputs += [CONFIGS/'spatial_selected_parameters.json']
        if ds == 'KITTI':
            inputs += sorted(p for p in (study.HERE/'official').rglob('*') if p.is_file())
        self.identity = protocol.digest([scope, config['config_sha256'], self.f['freeze_sha256'],
                                         {p.relative_to(ROOT).as_posix():protocol.file_hash(p) for p in inputs}])
        self.input_checks = {}
        out.mkdir(parents=True, exist_ok=True)
        identity_file = out / 'local_identity.json'
        identity = {'identity': self.identity, 'scope': scope, 'freeze': self.f['freeze_sha256']}
        if identity_file.exists():
            assert study.read(identity_file) == identity
        else:
            study.save(identity_file, identity)

    def load(self, ds, scene):
        data = self.c['datasets'][ds]
        protocol.verify_scene(self.c, ds, data, scene)
        return engine.load_scene(data, scene, ds)

    def cache(self, scene):
        return engine.sample(self.c, self.fit_ds, self.c['datasets'][self.fit_ds], scene, self.out/'anchor_cache')


def baseline_run(args, config, out):
    from census_baselines import run as base
    from kaggle_candidate_sampling.native import Native
    base.smoke_check(base.center_core(), base.catalog())
    expected = {(r['dataset'], r['scene_id']):r for r in records('wta/scene_metrics.csv.gz') if r['method_id']=='Full136'}
    center, permutations = base.center_core(), base.catalog()
    _, _, data, scenes = protocol.split(config, args.dataset, args.fold)
    scenes = scenes[:args.scene_limit]
    with TemporaryDirectory(prefix='census-baseline-') as temp, Native(Path(temp), args.dataset=='KITTI') as native:
        identity = protocol.digest([config['config_sha256'], args.dataset, args.fold, args.pilot,
                                    base.CONF, protocol.file_hash(Path(base.__file__)), protocol.file_hash(Path(__file__)),
                                    protocol.file_hash(ROOT/'experiments/census_baselines/packed_wta.cpp'),
                                    protocol.file_hash(ROOT/'experiments/kaggle_candidate_sampling/native.py'),
                                    protocol.file_hash(RESULTS/'wta/scene_metrics.csv.gz')])
        for index, scene in enumerate(scenes, 1):
            base.evaluate_scene(SimpleNamespace(out=out, pilot=args.pilot), args.dataset, scene, data, config,
                                expected[args.dataset, scene['id']], permutations, center,
                                native.kitti_counts, identity, lambda a,b,m: native.predict(a,b,m,False))
            study.log('BASELINE', index, '/', len(scenes), scene['id'])
        rows = [row for scene in scenes for row in study.read(out/args.dataset/(scene['id']+'.json'))['rows']]
    export(out/'per_scene_metrics.csv', rows)


def objective_run(args, ctx):
    ctx.prepare()
    ctx.consistency()
    paths = {method:ctx.select(method, 8 if args.pilot else 96) for method in study.METHODS}
    study.save(ctx.out/'paths.json', paths)
    if args.pilot:
        study.save(ctx.out/'pilot.json', {'status':'PASS', 'methods':list(paths), 'max_K':8})
        return
    study.save(ctx.out/'selection_certificate.json', {'status':'SELECTION_FROZEN', 'identity':ctx.identity,
                                                       'max_K':96, 'paths_sha256':protocol.digest(paths)})
    baseline = {(r['dataset'],r['scene_id'],int(r['K'])):r for r in records('wta/scene_metrics.csv.gz') if r['method_id']=='C_ruleM_full'}
    ctx.evaluate(paths, baseline)


def sensitivity_run(args, ctx):
    from kaggle_sensitivity import sensitivity
    names = ['Default','L2','N128','R136','Lambda_0.0','Lambda_1.0'] if args.pilot else list(sensitivity.CONFIGS)
    cert = ctx.out/'selection.json'
    if cert.exists():
        selection = study.read(cert)
        assert selection['identity']==ctx.identity and list(selection['paths'])==names
        paths = selection['paths']
    else:
        with TemporaryDirectory(prefix='census-sensitivity-') as temp:
            paths, diagnostics = sensitivity.select(ctx, names, Path(temp))
        study.save(cert, {'identity':ctx.identity,'paths':paths,'diagnostics':diagnostics})
    baseline = {(r['dataset'],r['scene_id'],r['method_id'],int(r['K'])):r for r in records('wta/scene_metrics.csv.gz') if r['method_id'] in ('A_local_full','C_ruleM_full')}
    export(ctx.out/'per_scene_metrics.csv', sensitivity.evaluate(ctx,paths,baseline))


def spatial_run(args, ctx):
    from kaggle_backend_study import backend
    parameters = study.read(CONFIGS/'spatial_selected_parameters.json')[ctx.ds+'/'+ctx.fold]
    assert parameters['original_freeze_sha256']==ctx.f['freeze_sha256']
    solver = {key:value for key,value in parameters['selected'][args.backend].items() if key!='candidate'}
    native = backend.Native(ctx.out/'compiled_backend')
    combinations = [(m,k) for m in ('C_ruleM_full','D_ruleM_diag') for k in study.BUDGETS]+[('Full136',136)]
    if args.pilot:
        combinations = [('C_ruleM_full',8)]
    rows = []
    for scene in ctx.test:
        left,right,gt = ctx.load(ctx.ds,scene)
        dense = ctx.ds=='KITTI'
        lb,rb = (study.core.image_bits(np.pad(x,7,mode='reflect') if dense else x) for x in (left,right))
        for method,k in combinations:
            target = ctx.out / f'{scene["id"]}_{method}_K{k}.json'
            if target.exists():
                row=study.read(target)
                assert row['identity']==ctx.identity and row['solver']==solver
            else:
                edges = list(range(136)) if method=='Full136' else ctx.paths[method][:k]
                cost = native.cost(lb,rb,edges)
                assert np.array_equal(cost.argmin(2),ctx.native.predict_bits(lb,rb,edges,False)[7:-7,7:-7])
                prediction,meta = native.solve(cost,args.backend,**solver)
                prediction = backend.predict_shape(prediction,left.shape,dense)
                metrics = engine.metrics(prediction,gt,ctx.ds,256)
                if dense:
                    bad,n = ctx.native.official_counts(gt,prediction)
                    assert n==metrics['valid_pixels']
                    metrics['error_pixels']=bad
                row=dict(identity=ctx.identity,solver=solver,dataset=ctx.ds,fold=ctx.fold,scene=scene['id'],
                         family=scene.get('family',scene['id']),method=method,K=k,prediction_sha256=protocol.array_hash(prediction),
                         **metrics,**meta)
                study.save(target,row)
                del cost
            rows.append(row)
            study.log('SPATIAL',scene['id'],method,k,len(rows),'/',len(ctx.test)*len(combinations))
    export(ctx.out/'per_scene_metrics.csv',rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',choices=('baselines','objectives','sensitivity','spatial'))
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--dataset',required=True,choices=('M1','M2','KITTI'))
    parser.add_argument('--fold',required=True)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--backend',choices=('SGM','TRWS'),default='SGM')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--scene-limit',type=int)
    args=parser.parse_args()
    if args.scene_limit is not None and args.scene_limit<1:
        parser.error('--scene-limit must be positive')
    config=load_local_config(args.config)
    if args.pilot and args.scene_limit is None:
        args.scene_limit=1
    scope=dict(study=args.study,backend=args.backend,pilot=args.pilot,scene_limit=args.scene_limit)
    out=args.out.resolve()/args.study/args.dataset/('fold_'+args.fold)/protocol.digest(scope)[:12]
    out.mkdir(parents=True,exist_ok=True)
    if args.study=='baselines':
        baseline_run(args,config,out)
    else:
        native=study.Native(out/'compiled',official=args.dataset=='KITTI')
        ctx=LocalContext(config,args.dataset,args.fold,out,native,scope)
        ctx.test=ctx.test[:args.scene_limit]
        {'objectives':objective_run,'sensitivity':sensitivity_run,'spatial':spatial_run}[args.study](args,ctx)
    study.log('COMPLETE',out)


if __name__=='__main__':
    main()

"""OFAT sensitivity study on frozen paper splits."""
import csv
import os
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from study import Context, Native, array_hash, core, digest, engine, log, read, save, sha

HERE = Path(__file__).resolve().parent
SPEC = read(HERE/'sensitivity_protocol.json')
CONFIGS = SPEC['configurations']
DEFAULT = CONFIGS['Default']
KS = SPEC['budgets']


def weights(cfg):
    by_distance = dict(zip(sorted(set(map(abs,cfg['shifts']))), cfg['weights']))
    w = np.asarray([by_distance[abs(d)] for d in cfg['shifts']], dtype=np.float64)
    w /= w.sum()
    assert np.isclose(w.sum(),1)
    return w


def local(z, cfg):
    c,p,gt = (z[k][:cfg['n']] for k in ('costs','positions','gt'))
    d0=np.rint(np.where(np.isfinite(gt),gt,0).astype(np.float64)).astype(np.int32)
    ds=d0[:,None]+np.asarray(cfg['shifts'])
    ref=(np.isfinite(gt)&(gt>0)&(gt<256)&(d0>=0)&(d0<256)&(p[:,1]>=d0+7))
    good=np.flatnonzero(ref & ((ds>=0)&(ds<256)&(p[:,1,None]>=ds+7)).all(axis=1))
    base=c[good,d0[good]].astype(np.float32)
    vals=c[good[:,None],ds[good]].astype(np.float32)-base[:,None]
    return good, vals, d0, int(ref.sum())


def extended(ctx, scene, n, cache):
    old=ctx.cache(scene)
    left,right,gt=ctx.load(ctx.fit_ds,scene)
    p=old['positions']
    assert np.array_equal(p,core.deterministic_positions(left.shape,scene['id'],ctx.c['sampling_seed'],512))
    assert np.array_equal(old['gt'],gt[tuple(p.T)],equal_nan=True)
    if n==512:
        np.savez(cache,**old)
        return
    h,w=left.shape
    yy,xx=np.mgrid[7:h-7,7:w-7]
    flat=(yy*w+xx).ravel()
    used=p[:,0]*w+p[:,1]
    pool=flat[~np.isin(flat,used)]
    key=f'{ctx.c["sampling_seed"]}|{scene["id"]}|OFAT-extension'
    seed=int(hashlib.sha256(key.encode()).hexdigest()[:15],16)
    f=np.random.default_rng(seed).choice(pool,n-len(p),replace=False)
    ext=np.column_stack(np.divmod(f,w)).astype(np.int32)
    all_p=np.concatenate([p,ext])
    assert len(np.unique(all_p,axis=0))==n
    cost=core.anchor_costs(core.image_bits(left),core.image_bits(right),ext,256)
    np.savez(cache,positions=all_p,costs=np.concatenate([old['costs'],cost]),gt=gt[tuple(all_p.T)])


class Moments:
    def __init__(self, groups):
        self.n=np.zeros(groups,np.int64)
        self.s=np.zeros((groups,136))
        self.q=np.zeros((groups,136,136))

    def add(self,j,a):
        a=a.astype(np.float64,copy=False)
        self.n[j]+=len(a)
        self.s[j]+=a.sum(axis=0)
        self.q[j]+=a.T@a

    def results(self):
        assert (self.n>=2).all(),self.n.tolist()
        mu=self.s/self.n[:,None]
        cov=self.q/self.n[:,None,None]-mu[:,:,None]*mu[:,None,:]
        return mu, (cov+cov.transpose(0,2,1))/2


def select(ctx, names, temp):
    t=time.monotonic()
    mats={}
    for name in names:
        cfg=CONFIGS[name]
        key=(cfg['n'],tuple(cfg['shifts']))
        mats.setdefault(key,Moments(6))
    caches=[]
    n=max(CONFIGS[name]['n'] for name in names)
    reference_counts={key:0 for key in mats}
    local_seconds={key:0.0 for key in mats}
    for i,scene in enumerate(ctx.fit,1):
        p=temp/f'{scene["id"]}.npz'
        extended(ctx,scene,n,p)
        caches.append(p)
        with np.load(p) as z:
            resident={k:z[k] for k in z.files}
        for key,m in mats.items():
            stage_start=time.monotonic()
            cfg=dict(n=key[0],shifts=key[1])
            _, values, _, ref=local(resident,cfg)
            reference_counts[key]+=ref
            for j in range(6):
                m.add(j,values[:,j])
            local_seconds[key]+=time.monotonic()-stage_start
        log('ANCHORS',ctx.ds,ctx.fold,i,'/',len(ctx.fit),round(time.monotonic()-t,1))
    local_ready=time.monotonic()
    default_key=(512,tuple(DEFAULT['shifts']))
    archived=np.load(ctx.run/'training_moments.npz')
    for a,b in zip(mats[default_key].results(),(archived['local_mu'],archived['local_cov'])):
        np.testing.assert_allclose(a,b,atol=1e-8)
    shared={}
    settings={}
    for name in names:
        cfg=CONFIGS[name]
        key=(cfg['n'],tuple(cfg['shifts']))
        loc=(key,tuple(cfg['weights']))
        w=weights(cfg)
        if loc not in shared:
            shared[loc]=core.greedy_select(*mats[key].results(),136,w).tolist()
        r=shared[loc][:cfg['reference']]
        if cfg['reference']==136: assert sorted(r)==list(range(136))
        mine_key=(loc,tuple(map(tuple,cfg['bins'])),cfg['reference'])
        settings[name]=(key,w,r,mine_key)
    states={}
    for key,w,r,mine_key in settings.values():
        if mine_key not in states:
            states[mine_key]=dict(moments=Moments(3),L=np.zeros(6,np.int64),F=np.zeros(3,np.int64),
                                  hist=np.zeros((3,256),np.int64), decisions=[], seconds=0.)
    d=np.arange(256)
    for i,p in enumerate(caches,1):
        with np.load(p) as z:
            a={k:z[k] for k in z.files}
        views={key:local(a,dict(n=key[0],shifts=key[1])) for key in mats}
        done=set()
        for name,(key,w,r,mine_key) in settings.items():
            if mine_key in done: continue
            done.add(mine_key)
            cfg=CONFIGS[name]; st=states[mine_key]
            stage_start=time.monotonic()
            good, local_values, d0, _=views[key]
            st['L']+=(local_values[:,:,r].sum(axis=2)<=0).sum(axis=0)
            cost=a['costs']
            # Process bounded anchor blocks, including for reference length 136.
            for lo in range(0,len(good),128):
                ix=good[lo:lo+128]; ref=d0[ix]
                score=cost[ix][:,:,r].sum(axis=2,dtype=np.int32)
                offset=np.abs(d[None,:]-ref[:,None])
                legit=d[None,:]+7<=a['positions'][ix,1,None]
                base=cost[ix,ref].astype(np.int16)
                for j,(lo_d,hi_d) in enumerate(cfg['bins']):
                    valid=legit & (offset>=lo_d)&(offset<=hi_d)
                    keep=valid.any(axis=1)
                    hard=np.where(valid,score,32767).argmin(axis=1)[keep]
                    anchors=ix[keep]
                    delta=cost[anchors,hard].astype(np.int16)-base[keep]
                    st['moments'].add(j,delta)
                    st['F'][j]+=int((delta[:,r].sum(axis=1)<=0).sum())
                    st['hist'][j]+=np.bincount(np.abs(hard-ref[keep]),minlength=256)
                    st['decisions'].extend(zip([p.stem]*len(hard),anchors.tolist(),[j]*len(hard),hard.tolist()))
            st['seconds']+=time.monotonic()-stage_start
        log('MINED',ctx.ds,ctx.fold,i,'/',len(caches),round(time.monotonic()-t,1))
    paths={}; diagnostics={}; moment_arrays={}
    for name,(key,w,r,mine_key) in settings.items():
        cfg=CONFIGS[name]; st=states[mine_key]; m=mats[key]; f=st['moments']
        loc_mu,loc_cov=m.results()
        far_mu,far_cov=f.results()
        moment_arrays[name+'_mu']=np.concatenate([loc_mu,far_mu])
        moment_arrays[name+'_cov']=np.concatenate([loc_cov,far_cov])
        nlocal=int(m.n[0]); L=float(w@(st['L']/nlocal)); F=float(np.mean(st['F']/f.n))
        assert L+F>0
        adaptive=F/(L+F)
        lam=adaptive if cfg['fixed_lambda'] is None else cfg['fixed_lambda']
        if name=='Default':
            assert r==ctx.f['reference_mask']
            assert abs(lam-ctx.f['lambda'])<1e-12
            np.testing.assert_allclose(far_mu,archived['hard_mu'],atol=1e-8)
            np.testing.assert_allclose(far_cov,archived['hard_cov'],atol=1e-8)
            hard=sorted(st['decisions']); archived_hard=sorted(tuple(row[:4]) for row in ctx.mining['decisions'])
            assert hard==archived_hard
        if cfg['fixed_lambda'] is not None or name=='Default':
            mu,cov=ctx.mu,ctx.cov
        else:
            mu,cov=moment_arrays[name+'_mu'],moment_arrays[name+'_cov']
        started=time.monotonic()
        path=core.greedy_select(mu,cov,136,np.r_[(1-lam)*w,np.full(3,lam/3)]).tolist()
        assert sorted(path)==list(range(136))
        took=time.monotonic()-started
        if name=='Default': assert path==ctx.paths['C_ruleM_full']
        if name=='Lambda_0.0': assert path==ctx.paths['A_local_full']
        paths[name]=path
        diagnostics[name]=dict(initial=cfg['n']*len(ctx.fit),reference_valid=reference_counts[key],
                               local_valid=nlocal,far_valid=f.n.tolist(),offset_hist=st['hist'].tolist(),
                               L=L,F=F,bin_failure_rates=(st['F']/f.n).tolist(),adaptive_lambda=adaptive,
                               applied_lambda=lam,reference=r,mine_key=str(mine_key),selection_seconds=took,
                               shared_prepare_and_elapsed_seconds=time.monotonic()-t,
                               local_stage_seconds=local_ready-t,
                               local_fit_seconds=local_seconds[key], hard_fit_seconds=st['seconds'],
                               attributable_training_seconds=local_seconds[key]+st['seconds']+took)
    groups={str(k):v['decisions'] for k,v in states.items()}
    np.savez_compressed(ctx.out/'moments.npz',**moment_arrays)
    import gzip
    with gzip.open(ctx.out/'mining_decisions.json.gz','wt',encoding='utf-8') as f:
        json.dump(groups,f,separators=(',',':'))
    return paths,diagnostics


def evaluate(ctx,paths,baseline):
    all_rows=[]
    for i,scene in enumerate(ctx.test,1):
        name=scene['id']; checkpoint=ctx.out/'scenes'/(name+'.json')
        if checkpoint.exists():
            old=read(checkpoint)
            assert old['identity']==ctx.identity
            all_rows.extend(old['rows'])
            continue
        left,right,gt=ctx.load(ctx.ds,scene)
        dense=ctx.ds=='KITTI'
        if dense:
            left,right=(np.pad(x,7,mode='reflect') for x in (left,right))
        lb,rb=core.image_bits(left),core.image_bits(right)
        ref=baseline[ctx.ds,name,'C_ruleM_full',64]
        p=ctx.native.predict_bits(lb,rb,paths['Default'][:64],dense)
        assert array_hash(p)==ref['prediction_sha256']
        if dense:
            assert ctx.native.official_counts(gt,p,str(ctx.out/'png_probe.png').encode())==(int(ref['error_pixels']),int(ref['valid_pixels']))
        rows=[]; computed={}
        for cfg,path in paths.items():
            for k in KS:
                key=tuple(sorted(path[:k]))
                mask_hash=array_hash(np.array(key,np.int16))
                old_method={'Default':'C_ruleM_full','Lambda_0.0':'A_local_full'}.get(cfg)
                if old_method:
                    b=baseline[ctx.ds,name,old_method,k]
                    assert b['mask_sha256']==mask_hash
                    metrics={x:b[x] for x in ('error_pixels','valid_pixels','metric_bad3_pct','metric_epe_px','eval_support_sha256','prediction_sha256')}
                else:
                    if key not in computed:
                        p=ctx.native.predict_bits(lb,rb,list(key),dense)
                        metrics=engine.metrics(p,gt,ctx.ds,256)
                        if dense:
                            metrics['error_pixels'],n=ctx.native.official_counts(gt,p)
                            assert n==metrics['valid_pixels']
                        metrics['prediction_sha256']=array_hash(p)
                        computed[key]=metrics
                    metrics=computed[key]
                assert int(metrics['valid_pixels'])==int(ref['valid_pixels'])
                assert metrics['eval_support_sha256']==ref['eval_support_sha256']
                rows.append(dict(dataset=ctx.ds,fold_id=ctx.fold,scene_id=name,
                                 family_id=scene.get('family',''),configuration=cfg,K=k,
                                 mask_sha256=mask_hash,reused_archive=bool(old_method),**metrics))
        save(checkpoint,dict(identity=ctx.identity,rows=rows))
        all_rows.extend(rows)
        log('EVALUATED',ctx.ds,ctx.fold,i,'/',len(ctx.test),name,len(rows),'rows')
    return all_rows


def main():
    job=json.loads(os.environ['SENS_JOB'])
    work=Path(os.environ.get('SENS_WORK','/kaggle/working'))
    ctx=Context(job['dataset'],job['fold'],os.environ.get('SENS_INPUT','/kaggle/input'),
                work/'sensitivity_results',Native(work/'compiled'))
    ctx.identity=digest([ctx.identity,SPEC,sha(Path(__file__)),job['mode']])
    names=list(CONFIGS) if job['mode']=='formal' else ['Default','L2','N128','R136','Lambda_0.0','Lambda_1.0']
    cert=ctx.out/'selection.json'
    if cert.exists():
        selection=read(cert)
        assert selection['identity']==ctx.identity
        paths=selection['paths']
    else:
        with tempfile.TemporaryDirectory(prefix='sensitivity_cache_') as tmp:
            paths, diagnostics=select(ctx,names,Path(tmp))
        save(cert,dict(identity=ctx.identity,paths=paths,diagnostics=diagnostics))
    baseline={}
    with (HERE/'baseline_CA.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            baseline[r['dataset'],r['scene_id'],r['method_id'],int(r['K'])]=r
    if job['mode']=='preflight':
        ctx.test=ctx.test[:1]
    rows=evaluate(ctx,paths,baseline)
    assert len(rows)==len(ctx.test)*len(names)*len(KS)
    with (ctx.out/'per_scene_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(ctx.out/'shard_certificate.json',dict(status='SENSITIVITY_SHARD_COMPLETE',
         mode=job['mode'],dataset=ctx.ds,fold=ctx.fold,rows=len(rows),configurations=len(paths),
         identity=ctx.identity, metrics_sha256=sha(ctx.out/'per_scene_metrics.csv'),
         selection_sha256=sha(cert), source_sha256=sha(Path(__file__))))
    log('COMPLETE',job,len(rows))


if __name__=='__main__':
    main()

from __future__ import annotations
import csv
import os
import platform
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from .vendor import core, ga, mb_io
from .protocol import (BUDGETS, digest, array_hash, file_hash, write_json, read_json,
                       resolve, split, verify_scene, check_config)

def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S')+' '+message, flush=True)

def environment():
    import scipy
    return {'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
            'platform':platform.platform(),'processor':platform.processor(),
            'thread_settings':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}}

def load_scene(data,scene,ds):
    left=mb_io.read_gray(resolve(data,scene,'left'));right=mb_io.read_gray(resolve(data,scene,'right'))
    p=resolve(data,scene,'gt')
    if ds=='KITTI':
        raw=np.asarray(Image.open(p))
        if raw.ndim!=2 or raw.dtype.itemsize<2: raise ValueError('Expected KITTI 16bit disparity PNG')
        gt=raw.astype(np.float32)/256.
    else: gt,_=mb_io.read_pfm(p)
    if left.shape!=right.shape or left.shape!=gt.shape: raise ValueError('Image / GT shape mismatch')
    return left,right,gt

def sample(c,ds,data,scene,cache):
    verify_scene(c,ds,data,scene)
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    identity=digest({'config':c['config_sha256'],'dataset':ds,'scene':scene['id']})
    p=cache/(identity+'.npz')
    stamp=cache/(identity+'.json')
    if p.exists() and stamp.exists():
        if file_hash(p)!=read_json(stamp)['sha256']: raise ValueError('Sample cache checksum mismatch')
        with np.load(p,allow_pickle=False) as z: return {k:z[k] for k in z.files}
    left,right,gt=load_scene(data,scene,ds)
    pos=core.deterministic_positions(left.shape,scene['id'],c['sampling_seed'],c['anchors'])
    costs=core.anchor_costs(core.image_bits(left),core.image_bits(right),pos,c['dmax'][ds])
    out={'positions':pos,'costs':costs,'gt':gt[pos[:,0],pos[:,1]]}
    tmp=p.with_name(p.stem+'.partial.npz');np.savez_compressed(tmp,**out);tmp.replace(p)
    write_json(stamp,{'sha256':file_hash(p),'identity':identity})
    log(f'cached {ds}/{scene["id"]}: {len(pos)} anchors')
    return out

def local_statistics(samples):
    chunks=[[] for _ in core.LOCAL_SHIFTS];coverage=[]
    for name,z in samples:
        good,local,_=core.margin_tensor(z['costs'],z['positions'],z['gt'])
        for j in range(6): chunks[j].append(local[:,j])
        coverage.append({'scene':name,'sampled':len(z['gt']),'local_valid':len(good)})
    parts=[core.estimate_moments(a) for a in chunks]
    return np.stack([a[0] for a in parts]),np.stack([a[1] for a in parts]),coverage

def mine(samples,reference,seed,fold):
    holders={k:[[] for _ in core.BINS] for k in ('hard','uniform')}
    Lcounts=np.zeros(6,np.int64);local_n=0;Fcounts=np.zeros(3,np.int64);far_n=np.zeros(3,np.int64)
    decisions=[]
    for name,z in samples:
        cost,pos=z['costs'],z['positions']
        good,local,d0=core.margin_tensor(cost,pos,z['gt'])
        local_n+=len(good);Lcounts+=(local[:,:,reference].sum(2)<=0).sum(0)
        rng=np.random.default_rng(int(digest([seed,str(fold),name,'uniform'])[:15],16))
        ds=np.arange(cost.shape[1])
        for b,(lo,hi) in enumerate(core.BINS):
            for ai in good:
                candidates=np.flatnonzero((np.abs(ds-d0[ai])>=lo)&(np.abs(ds-d0[ai])<=hi)&(ds+core.MARGIN<=pos[ai,1]))
                if not len(candidates): continue
                base=cost[ai,d0[ai]].astype(np.float64)
                hd=int(candidates[np.argmin(cost[ai,candidates][:,reference].sum(1,dtype=np.int32))])
                ud=int(rng.choice(candidates))
                zh=cost[ai,hd].astype(np.float64)-base
                holders['hard'][b].append(zh);holders['uniform'][b].append(cost[ai,ud].astype(np.float64)-base)
                far_n[b]+=1;Fcounts[b]+=zh[reference].sum()<=0
                decisions.append([name,int(ai),b,hd,ud])
    if local_n<2 or np.any(far_n<2): raise ValueError('Insufficient local/far samples; do not silently omit a stratum')
    L=float(core.LOCAL_WEIGHTS@(Lcounts/local_n));F=float(np.mean(Fcounts/far_n))
    if L+F<=0: raise ValueError('Rule M undefined: L+F=0; frozen fail-loud policy')
    out={}
    for method,groups in holders.items():
        parts=[core.estimate_moments([np.asarray(g)]) for g in groups]
        out[method]=(np.stack([a[0] for a in parts]),np.stack([a[1] for a in parts]))
    return out,{'L':L,'F':F,'lambda':F/(L+F),'local_n':local_n,'far_n':far_n.tolist(),
                'mining_sha256':digest(decisions),'decisions':decisions}

def learned_paths(mu,cov,far,lam):
    w=np.r_[(1-lam)*core.LOCAL_WEIGHTS,np.full(3,lam/3)]
    cm=np.concatenate([mu,far['hard'][0]]);cc=np.concatenate([cov,far['hard'][1]])
    bm=np.concatenate([mu,far['uniform'][0]]);bc=np.concatenate([cov,far['uniform'][1]])
    return {'C_ruleM_full':core.greedy_select(cm,cc,136,w,'full').tolist(),
            'D_ruleM_diag':core.greedy_select(cm,cc,136,w,'diag').tolist(),
            'A_local_full':core.greedy_select(mu,cov,136,core.LOCAL_WEIGHTS,'full').tolist(),
            'B_uniform_far_full':core.greedy_select(bm,bc,136,w,'full').tolist()}

def train(c,ds,fold,out):
    check_config(c);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'freeze.json').exists():
        return load_freeze(c,ds,fold,out)
    data,fit,_,test=split(c,ds,fold);fit_ds='M1' if ds=='M2' else ds
    fit_manifest={s['id']:{k:c['input_manifest'][f'{fit_ds}/{s["id"]}/{k}'] for k in ('left','right','gt')} for s in fit}
    identity=digest({'config':c['config_sha256'],'dataset':ds,'fold':str(fold),'fit_manifest':fit_manifest})
    identity_path=out/'training_identity.json'
    if identity_path.exists() and read_json(identity_path)['identity']!=identity: raise ValueError('Run directory belongs to different data/config/fold')
    write_json(identity_path,{'identity':identity})
    started=time.perf_counter()
    # Samples are materialized one scene at a time. Reopen checked caches in each pass.
    def samples():
        for s in fit: yield s['id'],sample(c,fit_ds,data,s,out/'cache')
    mu,cov,coverage=local_statistics(samples())
    reference=core.greedy_select(mu,cov,c['reference_k'],core.LOCAL_WEIGHTS)
    far,mining=mine(samples(),reference,c['sampling_seed'],fold)
    prep_seconds=time.perf_counter()-started
    t=time.perf_counter();paths=learned_paths(mu,cov,far,mining['lambda']);selection_seconds=time.perf_counter()-t
    np.savez_compressed(out/'training_moments.npz',local_mu=mu,local_cov=cov,
                        hard_mu=far['hard'][0],hard_cov=far['hard'][1],
                        uniform_mu=far['uniform'][0],uniform_cov=far['uniform'][1])
    write_json(out/'mining.json',mining)
    write_json(out/'paths.json',paths)
    masks=[]
    for method,path in paths.items():
        ks=range(1,137) if method=='C_ruleM_full' else BUDGETS
        for k in ks: masks.append({'method':method,'K':k,'seed':0,'edges':path[:k]})
    # Supervised GACT uses the same six-offset-valid training anchors.
    cs=[];vs=[];gs=[]
    for _,z in samples():
        good,_,_=core.margin_tensor(z['costs'],z['positions'],z['gt'])
        cs.append(z['costs'][good]);vs.append(core.allowable_mask(z['positions'][good],c['dmax'][fit_ds]));gs.append(z['gt'][good])
    costs=np.concatenate(cs);valid=np.concatenate(vs);truth=np.concatenate(gs).astype(np.float64)
    ga_log=[]
    for k in BUDGETS:
        for seed in c['gact_seeds']:
            checkpoint=out/f'ga_K{k}_seed{seed}.json'
            token=digest([identity,k,seed,'clipped_EPE4'])
            state=ga.load_or_initial(checkpoint,token,k,seed,136,c['gact_population'])
            t=time.perf_counter()
            state=ga.advance(state,lambda masks:ga.chunked_fitness(costs,valid,truth,masks),
                             budget=c['gact_budget'],checkpoint=checkpoint)
            if not state['complete']: raise ValueError('Incomplete GACT search')
            masks.append({'method':'GACT','K':k,'seed':seed,'edges':state['best']})
            ga_log.append({'K':k,'seed':seed,'evals':state['evals'],'fitness':state['best_fitness'],
                           'wall_seconds':state['wall_seconds'],'this_call_seconds':time.perf_counter()-t})
            log(f'{ds} fold={fold} GA K={k} seed={seed} complete')
    masks.append({'method':'Full136','K':136,'seed':0,'edges':list(range(136))})
    for m in masks: m['mask_sha256']=array_hash(np.asarray(sorted(m['edges']),dtype=np.int16))
    write_json(out/'masks.json',masks)
    audit={'dataset':ds,'fold_id':str(fold),'identity':identity,'config_sha256':c['config_sha256'],
           'training_dataset':fit_ds,'fit_scene_ids':[s['id'] for s in fit],
           'held_out_scene_ids':[s['id'] for s in test], 'training_manifest_sha256':digest(fit_manifest),
           'reference_k':c['reference_k'],'reference_mask':reference.tolist(),
           'lambda':mining['lambda'],'mining_sha256':mining['mining_sha256'],'coverage':coverage,
           'paths_sha256':digest(paths),'masks_sha256':digest(masks),
           'prep_seconds':prep_seconds,'path_selection_seconds':selection_seconds,'gact':ga_log,
           'frozen_before_test_evaluation':True,
           'environment':environment(),
           'artifact_hashes':{name:file_hash(out/name) for name in ('training_moments.npz','mining.json','paths.json','masks.json')}}
    audit['freeze_sha256']=digest(audit);write_json(out/'freeze.json',audit)
    log(f'{ds}/{fold}: all training artifacts frozen before test evaluation')
    return audit

def load_freeze(c,ds,fold,out):
    f=read_json(Path(out)/'freeze.json');tmp=dict(f);h=tmp.pop('freeze_sha256')
    if h!=digest(tmp) or f['config_sha256']!=c['config_sha256'] or f['dataset']!=ds or f['fold_id']!=str(fold): raise ValueError('Freeze checksum/config/partition mismatch')
    for n,h in f['artifact_hashes'].items():
        if file_hash(Path(out)/n)!=h: raise ValueError(f'Training artifact changed: {n}')
    data,fit,_,_=split(c,ds,fold)
    for scene in fit:verify_scene(c,'M1' if ds=='M2' else ds,data,scene)
    return f

def independent_prediction(left,right,edges,dmax,dense):
    if dense:
        left=np.pad(left,7,mode='reflect');right=np.pad(right,7,mode='reflect')
        return core.wta_full_image(left,right,edges,dmax)[7:-7,7:-7]
    return core.wta_full_image(left,right,edges,dmax)

def prefix_predictions(left,right,path,ks,dmax,dense=False,tile_rows=24):
    """Exact integer edge-cost accumulation; bound best-cost memory by row tile.

    Returns K,H,W int16. The output may be a large array; row tiles bound the
    additional working volume. No GT is consulted. Disparity ties retain first.
    """
    if left.shape!=right.shape: raise ValueError('Stereo shapes differ')
    if sorted(path)!=list(range(136)): raise ValueError('Expected complete edge permutation')
    ks=sorted(set(ks))
    if not ks or min(ks)<1 or max(ks)>136 or tile_rows<1: raise ValueError('Invalid prefix budgets/tile')
    if dense:
        left=np.pad(left,7,mode='reflect');right=np.pad(right,7,mode='reflect')
    lb=core.image_bits(left);rb=core.image_bits(right);h,w=left.shape
    result=np.full((len(ks),h,w),-1,np.int16)
    at={k:i for i,k in enumerate(ks)}
    for y0 in range(7,h-7,tile_rows):
        y1=min(h-7,y0+tile_rows);rows=y1-y0
        best=np.full((len(ks),rows,w),np.iinfo(np.int32).max,np.int32)
        pp=np.full((len(ks),rows,w),-1,np.int16)
        for d in range(min(dmax,w-7)):
            if d+7>=w-7: continue
            cumulative=np.zeros((rows,w),np.int32)
            for k,e in enumerate(path[:max(ks)],1):
                xor=np.zeros((rows+8,w),np.uint8)
                xor[:,d:]=lb[y0-4:y1+4,d:,e]^rb[y0-4:y1+4,:w-d,e]
                aggregated=np.rint(uniform_filter(xor.astype(np.float32),size=9,mode='constant')*81).astype(np.int32)[4:-4]
                cumulative+=aggregated
                if k in at:
                    idx=at[k];lo=d+7;hi=w-7
                    improve=cumulative[:,lo:hi]<best[idx,:,lo:hi]
                    best[idx,:,lo:hi][improve]=cumulative[:,lo:hi][improve]
                    pp[idx,:,lo:hi][improve]=d
        result[:,y0:y1]=pp
        log(f'prefix rows {y0}:{y1}/{h-7}, {len(ks)} budgets')
    return result[:,7:-7,7:-7] if dense else result

def metrics(pred,gt,ds,dmax):
    if pred.shape!=gt.shape: raise ValueError('Prediction/GT shape mismatch')
    if ds=='KITTI': support=np.isfinite(gt)&(gt>0)
    else: support=mb_io.omega_all(gt,dmax)
    n=int(support.sum())
    if not n: raise ValueError('Empty evaluation support')
    if not np.isfinite(pred).all() or (pred[support]<0).any(): raise ValueError('Missing prediction on fixed GT support')
    err=np.abs(pred[support].astype(np.float64)-gt[support].astype(np.float64))
    bad=(err>3)&(err>.05*gt[support]) if ds=='KITTI' else err>3
    return {'metric_bad3_pct':100*float(np.mean(bad)) if ds!='KITTI' else '',
            'metric_epe_px':float(np.mean(err)) if ds!='KITTI' else '',
            'error_pixels':int(bad.sum()),'valid_pixels':n,'eval_support_sha256':array_hash(support)}

def evaluate(c,ds,fold,out,smoke=False,tile_rows=24,scene_limit=None):
    check_config(c);out=Path(out);freeze=load_freeze(c,ds,fold,out)
    _,_,data,test=split(c,ds,fold)
    if scene_limit is not None:
        if not smoke: raise ValueError('scene_limit only allowed in smoke mode')
        test=test[:scene_limit]
    masks=read_json(out/'masks.json');paths=read_json(out/'paths.json')
    if smoke: masks=[m for m in masks if (m['method']=='C_ruleM_full' and m['K'] in (1,8,64,136)) or m['method']=='Full136']
    target=out/('smoke_evaluation' if smoke else 'evaluation');target.mkdir(exist_ok=True)
    for scene in test:
        p=target/(scene['id']+'.json')
        if p.exists():
            previous=read_json(p)
            if previous['freeze_sha256']!=freeze['freeze_sha256'] or previous['smoke']!=smoke: raise ValueError('Evaluation checkpoint identity mismatch')
            if any(file_hash(target/r['prediction_file'])!=r['prediction_file_sha256'] for r in previous['rows']): raise ValueError('Saved prediction changed')
            verify_scene(c,ds,data,scene)
            log(f'reusing completed evaluation {ds}/{scene["id"]}')
            continue
        verify_scene(c,ds,data,scene);left,right,gt=load_scene(data,scene,ds)
        dense=ds=='KITTI';dmax=c['dmax'][ds]
        cs=[m for m in masks if m['method']=='C_ruleM_full'];ks=[m['K'] for m in cs]
        t=time.perf_counter();preds=prefix_predictions(left,right,paths['C_ruleM_full'],ks,dmax,dense,tile_rows)
        prefix_seconds=time.perf_counter()-t
        rows=[];c136=preds[ks.index(136)]
        # Cross-check two budgets with independent packed Hamming backend in every scene.
        for k in (ks[0],136):
            expected=independent_prediction(left,right,paths['C_ruleM_full'][:k],dmax,dense)
            if not np.array_equal(preds[ks.index(k)],expected): raise ValueError(f'Incremental/independent mismatch at K{k}')
        for m in masks:
            t=time.perf_counter()
            if m['method']=='C_ruleM_full': pred=preds[ks.index(m['K'])];elapsed=''
            else: pred=independent_prediction(left,right,m['edges'],dmax,dense);elapsed=time.perf_counter()-t
            if m['method']=='Full136' and not np.array_equal(c136,pred): raise ValueError('C K136 != Full136 prediction')
            name=f'{scene["id"]}_{m["method"]}_K{m["K"]}_S{m["seed"]}.npy'
            np.save(target/name,pred,allow_pickle=False)
            row={'protocol_id':c['protocol_id'],'run_id':freeze['identity'],'dataset':ds,'fold_id':str(fold),
                 'scene_id':scene['id'],'family_id':str(scene.get('family','')),'method_id':m['method'],
                 'K':m['K'],'seed':m['seed'],'status':'ok',**metrics(pred,gt,ds,dmax),
                 'mask_sha256':m['mask_sha256'],'path_sha256':digest(paths[m['method']]) if m['method'] in paths else '',
                 'config_sha256':c['config_sha256'],'training_manifest_sha256':freeze['training_manifest_sha256'],
                 'freeze_sha256':freeze['freeze_sha256'],'prediction_file':name,
                 'prediction_sha256':array_hash(pred),'prediction_file_sha256':file_hash(target/name),
                 'individual_inference_seconds':elapsed}
            rows.append(row)
        write_json(p,{'freeze_sha256':freeze['freeze_sha256'],'smoke':smoke,'rows':rows,
                      'prefix_batch_seconds':prefix_seconds,'prefix_budget_count':len(ks),'environment':environment()})
        log(f'{ds}/{scene["id"]} saved {len(rows)} records')
    return target

def export_rows(run_dirs,out,smoke=False):
    rows=[]
    for run in run_dirs:
        folder=Path(run)/('smoke_evaluation' if smoke else 'evaluation')
        for p in sorted(folder.glob('*.json')):
            record=read_json(p)
            if record['smoke']!=smoke: raise ValueError('Mixed smoke/formal records')
            rows.extend(record['rows'])
    if not rows: raise ValueError('No completed scene records')
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows

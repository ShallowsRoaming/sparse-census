"""E8: non-centric Census, fixed 136 edges, 9x9 aggregated Hamming.

This is an independent, explicit reimplementation of the archived reference
algorithm (seed 20261020, NumPy Generator.choice) with regression tests.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter

M = 136
CENSUS_RADIUS = 3
AGG_RADIUS = 4
MARGIN = CENSUS_RADIUS + AGG_RADIUS
LOCAL_SHIFTS = (-4,-2,-1,1,2,4)
LOCAL_WEIGHTS = np.array([.5,.8,1.,1.,.8,.5],dtype=np.float64)
LOCAL_WEIGHTS /= LOCAL_WEIGHTS.sum()
BINS = ((9,16),(17,32),(33,255))
EDGE_SEED = 20261020
MAX_DISP = 256


def make_edges():
    coords = np.array([(y,x) for y in range(-3,4) for x in range(-3,4)],dtype=np.int16)
    pairs = np.array([(i,j) for i in range(49) for j in range(i+1,49)],dtype=np.int16)
    ids = np.random.default_rng(EDGE_SEED).choice(len(pairs),size=M,replace=False)
    return coords[pairs[ids,0]],coords[pairs[ids,1]]

A,B=make_edges()
EDGE_HASH=hashlib.sha256(np.concatenate((A,B),axis=1).astype(np.int16).tobytes()).hexdigest()


def image_bits(image):
    if image.ndim!=2:raise ValueError('Expected grayscale image')
    h,w=image.shape
    p=np.pad(image,3,mode='reflect')
    out=np.empty((h,w,M),dtype=np.uint8)
    for i in range(M):
        ay,ax=A[i];by,bx=B[i]
        out[:,:,i]=(p[3+ay:3+ay+h,3+ax:3+ax+w] > p[3+by:3+by+h,3+bx:3+bx+w])
    return out


def deterministic_positions(shape,scene,seed,n):
    """Geometry-only sampled coordinates, stable regardless of GT or method."""
    h,w=shape
    if h<=2*MARGIN or w<=2*MARGIN:raise ValueError('Image too small for strict interior')
    yy,xx=np.mgrid[MARGIN:h-MARGIN,MARGIN:w-MARGIN]
    positions=np.column_stack((yy.ravel(),xx.ravel())).astype(np.int32)
    hashseed=int(hashlib.sha256((str(seed)+'|'+scene).encode()).hexdigest()[:15],16)
    rng=np.random.default_rng(hashseed)
    return positions[rng.choice(len(positions),size=min(n,len(positions)),replace=False)]


def allowable_mask(positions,dmax=MAX_DISP):
    d=np.arange(dmax,dtype=np.int32)[None,:]
    return positions[:,1,None]>=d+MARGIN


def anchor_costs(left_bits,right_bits,positions,dmax=MAX_DISP):
    """Exact 9x9 SUM of per-edge XOR at every anchor/hypothesis.

    Returns uint8 [anchors, disparities, 136], max value 81. For invalid
    disparities, values are incidental and must ALWAYS be masked by allowable_mask.
    """
    pos=np.asarray(positions,dtype=np.int32)
    h,w,m=left_bits.shape
    if left_bits.shape!=right_bits.shape or m!=M:raise ValueError('Bit shape mismatch')
    if not len(pos):return np.empty((0,dmax,M),dtype=np.uint8)
    if not (np.all((pos[:,0]>=MARGIN)&(pos[:,0]<h-MARGIN)&
                   (pos[:,1]>=MARGIN)&(pos[:,1]<w-MARGIN))):
        raise ValueError('Anchor outside strict 7-pixel interior')
    ys=pos[:,0,None]
    xs=pos[:,1,None]
    disparities=np.arange(dmax,dtype=np.int32)[None,:]
    costs=np.zeros((len(pos),dmax,M),dtype=np.uint8)
    # Chunk on disparity axis: caps advanced-indexed temporary memory.
    for lo in range(0,dmax,32):
        hi=min(dmax,lo+32)
        xr=xs-disparities[:,lo:hi]
        sub=costs[:,lo:hi,:]
        for dy in range(-AGG_RADIUS,AGG_RADIUS+1):
            for dx in range(-AGG_RADIUS,AGG_RADIUS+1):
                lb=left_bits[pos[:,0]+dy,pos[:,1]+dx,:][:,None,:]
                # Clamp only geometrically invalid disparities; they will be masked.
                xrc=np.clip(xr+dx,0,w-1)
                rb=right_bits[ys+dy,xrc,:]
                sub+=(lb^rb)
    return costs


def margin_tensor(costs,positions,gt):
    """GT-valid anchors with all six original offsets geometrically legal.

    Convention: candidate disparity = round(gt) + shift.
    This represents the same symmetric six-disparity set as the old source's
    right-image x-gt+shift, with the sign of the offset reversed.
    """
    gt=np.asarray(gt,dtype=np.float64)
    d0=np.rint(np.where(np.isfinite(gt),gt,0)).astype(np.int32)
    ds=d0[:,None]+np.array(LOCAL_SHIFTS,dtype=np.int32)[None,:]
    maxd=costs.shape[1]
    valid=(np.isfinite(gt)&(gt>0)&(gt<maxd))
    valid &= (d0>=0)&(d0<maxd)&(positions[:,1]>=d0+MARGIN)
    valid &= np.all((ds>=0)&(ds<maxd)&(positions[:,1,None]>=ds+MARGIN),axis=1)
    good=np.flatnonzero(valid)
    if not len(good):return good,np.empty((0,6,M),dtype=np.float32),d0
    base=costs[good,d0[good],:].astype(np.float32)
    other=costs[good[:,None],ds[good],:].astype(np.float32)
    return good,other-base[:,None,:],d0


def estimate_moments(chunks):
    """Streaming population moment estimator; each group is [N,136]."""
    s=np.zeros(M,dtype=np.float64);q=np.zeros((M,M),dtype=np.float64);n=0
    for a in chunks:
        z=np.asarray(a,dtype=np.float64)
        if z.ndim!=2 or z.shape[1]!=M:raise ValueError('Expected [N,136]')
        n+=len(z);s+=z.sum(axis=0);q+=z.T@z
    if n<2:raise ValueError('At least 2 samples needed to estimate moments')
    mu=s/n
    cov=q/n-np.outer(mu,mu)
    cov=(cov+cov.T)/2
    return mu,cov,n


def cantelli_proxy(mu,cov,mask,weights):
    mask=np.asarray(mask,dtype=np.int32)
    mm=mu[:,mask].sum(axis=1)
    vv=np.maximum(cov[:,mask][:,:,mask].sum(axis=(1,2)),0.)
    risk=np.ones(len(mm),dtype=np.float64)
    den=vv+mm*mm
    np.divide(vv,den,out=risk,where=(mm>0)&(den>1e-15))
    return float(np.asarray(weights)@risk)


def greedy_select(mu,cov,k,weights,mode='full'):
    """Same greedy update/tie rule as archived Fullcov; arbitrary risk strata."""
    mu=np.asarray(mu,dtype=np.float64)
    cov=np.asarray(cov,dtype=np.float64)
    weights=np.asarray(weights,dtype=np.float64)
    if not (mu.shape==(len(weights),M) and cov.shape==(len(weights),M,M)):
        raise ValueError('Bad moment/weight shapes')
    if not 1<=k<=M:raise ValueError('Invalid budget')
    if mode not in ('full','diag'):raise ValueError(mode)
    used=np.zeros(M,bool);selected=[]
    m=np.zeros(len(weights));v=np.zeros(len(weights))
    for _ in range(k):
        available=np.flatnonzero(~used)
        mm=m[:,None]+mu[:,available]
        vv=v[:,None]+cov[:,available,available]
        if selected and mode=='full':vv+=2*cov[:,available][:,:,selected].sum(-1)
        vv=np.maximum(vv,0.)
        b=np.ones_like(mm);den=vv+mm*mm
        np.divide(vv,den,out=b,where=(mm>0)&(den>1e-15))
        scores=weights@b
        idx=int(np.argmin(scores))
        edge=int(available[idx]);selected.append(edge);used[edge]=True
        m=mm[:,idx];v=vv[:,idx]
    return np.asarray(selected,dtype=np.int16)


def pack_bits(bits,ids):
    ids=np.asarray(ids,dtype=np.int32)
    h,w,_=bits.shape
    out=np.zeros(((len(ids)+63)//64,h,w),dtype=np.uint64)
    for j,edge in enumerate(ids):out[j//64]|=bits[:,:,edge].astype(np.uint64)<<np.uint64(j%64)
    return out


def _bitcount(arr):
    if hasattr(np,'bitwise_count'):return np.bitwise_count(arr)
    # Alternative for older NumPy with explicit byte lookup.
    u=np.asarray(arr,dtype=np.uint64)
    table=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1).astype(np.uint8)
    return table[u.view(np.uint8).reshape(u.shape+(8,))].sum(-1).astype(np.uint8)


def wta_full_image(left,right,mask,dmax=MAX_DISP):
    """Strict '<' tie-breaking yields smallest disparity. 9x9 constant zero pad."""
    if left.shape!=right.shape:raise ValueError('Image pair shape mismatch')
    lb=pack_bits(image_bits(left),mask);rb=pack_bits(image_bits(right),mask)
    h,w=left.shape
    best=np.full((h,w),np.iinfo(np.int32).max,dtype=np.int32)
    pred=np.full((h,w),-1,dtype=np.int16)
    for d in range(min(dmax,w-MARGIN)):
        mismatch=np.zeros((h,w),dtype=np.uint16)
        for word in range(len(lb)):
            if d:mismatch[:,d:]+=_bitcount(lb[word,:,d:]^rb[word,:,:w-d]).astype(np.uint16)
            else:mismatch+=_bitcount(lb[word]^rb[word]).astype(np.uint16)
        summed=np.rint(uniform_filter(mismatch.astype(np.float32),size=9,mode='constant')*81).astype(np.int32)
        eligible=np.zeros((h,w),dtype=bool)
        if d+MARGIN<w-MARGIN:eligible[MARGIN:h-MARGIN,d+MARGIN:w-MARGIN]=True
        improve=eligible&(summed<best)
        best[improve]=summed[improve];pred[improve]=d
    return pred


def predict_anchor_costs(costs,positions,mask):
    c=costs[:,:,np.asarray(mask,dtype=np.int32)].sum(axis=-1,dtype=np.int32)
    c[~allowable_mask(positions,c.shape[1])]=np.iinfo(np.int32).max
    return np.argmin(c,axis=1).astype(np.int16)


def eval_metrics(pred,gt,positions=None,dmax=MAX_DISP):
    gt=np.asarray(gt,dtype=np.float64)
    pred=np.asarray(pred)
    d0=np.rint(np.where(np.isfinite(gt),gt,0)).astype(np.int32)
    valid=np.isfinite(gt)&(gt>0)&(gt<MAX_DISP)&(pred>=0)
    valid &= (d0>=0)&(d0<dmax)
    if positions is not None:
        pos=np.asarray(positions)
        if pos.shape!=(gt.size,2):raise ValueError('Expected one (y,x) per evaluation anchor')
        valid &= (pos[:,1]>=d0+MARGIN)
    if valid.sum()==0:raise ValueError('No valid evaluation pixels')
    delta=np.abs(pred[valid].astype(np.float64)-gt[valid])
    ref=gt[valid]
    return {'n':int(len(delta)),'d1_roi':float(np.mean((delta>3)&((delta/ref)>.05))),
            'bad1':float(np.mean(delta>1)),'bad2':float(np.mean(delta>2)),
            'bad3':float(np.mean(delta>3)),'bad4':float(np.mean(delta>4)),
            'mae':float(np.mean(delta)),'clipped_epe4':float(np.mean(np.minimum(delta,4.)))}


def write_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf-8')

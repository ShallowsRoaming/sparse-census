"""Small real-input probe. Outputs are engineering evidence, never paper rows."""
import time
from pathlib import Path
import numpy as np
from .engine import load_scene,metrics,prefix_predictions,independent_prediction
from .vendor import core
from .protocol import write_json,resolve,file_hash,array_hash

def probe(c,ds,scene_id,out):
    data=c['datasets'][ds];scene=next(s for s in data['scenes'] if s['id']==scene_id)
    t=time.perf_counter();left,right,gt=load_scene(data,scene,ds)
    count=min(8,c['anchors']);pos=core.deterministic_positions(left.shape,scene_id,c['sampling_seed'],count)
    lb=core.image_bits(left);rb=core.image_bits(right)
    costs=core.anchor_costs(lb,rb,pos,c['dmax'][ds])
    good,local,d0=core.margin_tensor(costs,pos,gt[pos[:,0],pos[:,1]])
    # Real-image crop exercises exact prefix/packed matching, not official scene metrics.
    a=left[:min(24,left.shape[0]),:min(80,left.shape[1])]
    b=right[:a.shape[0],:a.shape[1]]
    ks=[1,63,64,65,127,128,129,136];dmax=min(16,c['dmax'][ds])
    for dense in (False,True):
        pp=prefix_predictions(a,b,list(range(136)),ks,dmax,dense,tile_rows=5)
        for i,k in enumerate(ks):
            if not np.array_equal(pp[i],independent_prediction(a,b,list(range(k)),dmax,dense)): raise ValueError('Real crop backend mismatch')
    result={'status':'ENGINEERING_PASS','dataset':ds,'scene':scene_id,'image_shape':list(left.shape),
            'anchors':len(pos),'six_offset_valid_anchors':len(good),'dmax':c['dmax'][ds],
            'cost_shape':list(costs.shape),'max_single_edge_cost':int(costs.max()),
            'word_boundary_K':ks,'strict_and_dense_crop_backends_equal':True,
            'elapsed_seconds':time.perf_counter()-t,
            'inputs':{k:file_hash(resolve(data,scene,k)) for k in ('left','right','gt')},
            'note':'Real input / small crop engineering check only; no masks trained, no paper performance claim.'}
    write_json(out,result);return result

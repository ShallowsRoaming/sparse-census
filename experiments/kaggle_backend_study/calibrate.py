"""Training-only, per-outer-split calibration on a common Full136 reference."""
import os,json,time
from pathlib import Path
import numpy as np
from backend import Native,PeakMemory,core,save,sha,log,predict_shape,HERE
import study as original
from paper_unified import engine
from paper_unified.protocol import array_hash,digest

def choose_scenes(fit):
 s=sorted(fit,key=lambda x:x['id']);assert len(s)>=2
 a=s[0];other=[x for x in s[1:] if x.get('family',x['id'])!=a.get('family',a['id'])]
 assert other
 return [a,other[len(other)//2]]

def aggregate(rows,ds):
 if ds=='KITTI':return 100*sum(r['error_pixels'] for r in rows)/sum(r['valid_pixels'] for r in rows)
 groups={}
 for r in rows:groups.setdefault(r['family'],[]).append(r['metric_bad3_pct'])
 return float(np.mean([np.mean(x) for x in groups.values()]))

def main():
 job=json.loads(os.environ['BACKEND_JOB']);ds,fold=job['dataset'],str(job['fold'])
 work=Path('/kaggle/working');out=work/'calibration';out.mkdir(exist_ok=True)
 protocol=json.loads((HERE/'calibration_protocol.json').read_text());start=time.monotonic();mem=PeakMemory()
 native=Native(work/'compiled_backends');ref=original.Native(work/'compiled_reference')
 ctx=original.Context(ds,fold,Path('/kaggle/input'),out,ref)
 assert core.greedy_select(ctx.mu,ctx.cov,136,ctx.weights,'diag').tolist()==ctx.paths['D_ruleM_diag']
 scenes=choose_scenes(ctx.fit);assert not ({s['id'] for s in scenes}&{s['id'] for s in ctx.test})
 rows=[];total=len(scenes)*len(protocol['candidates'])*2
 save(out/'selection_plan.json',{'dataset':ds,'fold':fold,'fit_dataset':ctx.fit_ds,'scenes':scenes,'protocol_sha256':sha(HERE/'calibration_protocol.json'),'total':total})
 for scene in scenes:
  left,right,gt=ctx.load(ctx.fit_ds,scene);dense=ctx.fit_ds=='KITTI'
  ll=np.pad(left,7,mode='reflect') if dense else left;rr=np.pad(right,7,mode='reflect') if dense else right
  lb,rb=core.image_bits(ll),core.image_bits(rr);c=native.cost(lb,rb,list(range(136)))
  assert np.array_equal(c.argmin(2),ref.predict_bits(lb,rb,list(range(136)),False)[7:-7,7:-7])
  for ci,params in enumerate(protocol['candidates']):
   for backend in ['SGM','TRWS']:
    tag=f'{scene["id"]}_p{ci}_{backend}';log('CALIBRATION_START',tag)
    p,meta=native.solve(c,backend,**params,**protocol['solver_parameters'])
    assert np.all(p>=0) and np.all(p<=np.minimum(255,np.arange(c.shape[1]))[None,:])
    p=predict_shape(p,left.shape,dense)
    if dense:
     bad,n=ref.official_counts(gt,p,str(out/(tag+'.png')).encode());metrics={'error_pixels':bad,'valid_pixels':n}
    else:metrics=engine.metrics(p,gt,ctx.fit_ds,256)
    row={'scene':scene['id'],'family':scene.get('family',scene['id']),'backend':backend,'candidate':ci,'prediction_sha256':array_hash(p),**metrics,**meta}
    rows.append(row);save(out/(tag+'.json'),row)
    elapsed=time.monotonic()-start
    save(out/'progress.json',{'completed':len(rows),'total':total,'elapsed_seconds':elapsed,'ETA_seconds':elapsed/len(rows)*(total-len(rows)),'rows':rows})
    log('CALIBRATION_SCORED',tag,len(rows),'/',total,'elapsed',round(elapsed),'ETA',round(elapsed/len(rows)*(total-len(rows))))
  del c,lb,rb
 selected={};scores={}
 for backend in ['SGM','TRWS']:
  scores[backend]=[aggregate([r for r in rows if r['backend']==backend and r['candidate']==i],ctx.fit_ds) for i in range(len(protocol['candidates']))]
  winner=min(range(len(protocol['candidates'])),key=lambda i:(scores[backend][i],i))
  selected[backend]={'candidate':winner,**protocol['candidates'][winner],**protocol['solver_parameters']}
 save(work/'calibration_certificate.json',{'status':'BACKEND_CALIBRATION_COMPLETE','dataset':ds,'fold':fold,'fit_dataset':ctx.fit_ds,'scenes':[s['id'] for s in scenes],'rows':rows,'scores_pct':scores,'selected':selected,'scope':'Training-only Full136 reference; same selected parameters for every method and budget within backend and split','protocol_sha256':sha(HERE/'calibration_protocol.json'),'code_sha256':json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())['code_sha256'],'original_freeze_sha256':ctx.f['freeze_sha256'],'input_checks':ctx.input_checks,'peak_RSS_bytes':mem.finish()})
 log('CALIBRATION_COMPLETE',ds,fold,selected)

if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback
  save('/kaggle/working/calibration_error.json',{'status':'FAILED','traceback':traceback.format_exc()});raise

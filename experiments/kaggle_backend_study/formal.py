"""Frozen held-out backend transfer, one cost volume at a time."""
import os,json,time,shutil
from pathlib import Path
import numpy as np
from backend import Native,PeakMemory,core,save,sha,log,predict_shape,HERE
import study as original
from paper_unified import engine
from paper_unified.protocol import array_hash,digest

def combinations(protocol):
 return [(m,k) for m in protocol['methods'] for k in protocol['budgets']]+[('Full136',136)]

def expected_keys(job,protocol):
 return {(s,m,k) for s in job['scenes'] for m,k in combinations(protocol)}

def validate_records(rows,job,protocol):
 actual=[(r['scene'],r['method'],r['K']) for r in rows]
 assert len(actual)==len(set(actual)),'Duplicate prediction records'
 assert set(actual)<=expected_keys(job,protocol)
 for r in rows:
  assert r['dataset']==job['dataset'] and str(r['fold'])==str(job['fold']) and r['backend']==job['backend']
  assert r['cost_WTA_verified'] and r['valid_pixels']>0 and 0<=r['error_pixels']<=r['valid_pixels']
 return len(actual)==len(expected_keys(job,protocol))

def run():
 job=json.loads(os.environ['BACKEND_JOB']);ds,fold=job['dataset'],str(job['fold']);backend=job['backend']
 protocol=json.loads((HERE/'formal_protocol.json').read_text());manifest=json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())
 params=json.loads((HERE/'calibrated_parameters.json').read_text())[ds+'/'+fold]
 solver={k:v for k,v in params['selected'][backend].items() if k!='candidate'}
 work=Path('/kaggle/working');out=work/'formal_output';out.mkdir(exist_ok=True);inputs=Path('/kaggle/input')
 start=time.monotonic();mem=PeakMemory();native=Native(work/'compiled_backends');ref=original.Native(work/'compiled_reference')
 ctx=original.Context(ds,fold,inputs,out,ref)
 assert ctx.f['freeze_sha256']==params['original_freeze_sha256']
 assert core.greedy_select(ctx.mu,ctx.cov,136,ctx.weights,'diag').tolist()==ctx.paths['D_ruleM_diag']
 test={s['id']:s for s in ctx.test};assert len(job['scenes'])==len(set(job['scenes'])) and set(job['scenes'])<=set(test)
 assert not (set(job['scenes'])&{s['id'] for s in ctx.fit})
 identity=digest({'job':job,'protocol_sha256':sha(HERE/'formal_protocol.json'),'code_sha256':manifest['code_sha256'],'parameters':params,'freeze':ctx.f['freeze_sha256']})
 rows=[];reused=0
 # Only records from the identical logical job and release are reusable.
 for prior in inputs.rglob('formal_progress.json'):
  z=json.loads(prior.read_text())
  if z.get('identity')!=identity:continue
  validate_records(z['rows'],job,protocol)
  if len(z['rows'])<=len(rows):continue
  for r in z['rows']:
   p=prior.parent/r['prediction_file'];assert p.is_file() and sha(p)==r['prediction_file_sha256']
   a=np.load(p,allow_pickle=False);assert array_hash(a)==r['prediction_sha256']
   shutil.copy2(p,work/r['prediction_file'])
   if r.get('png_file'):
    png=prior.parent/r['png_file'];assert sha(png)==r['png_sha256'];shutil.copy2(png,work/r['png_file'])
  rows=z['rows'];reused=len(rows);ctx.input_checks.update(z.get('input_checks',{}))
 done={(r['scene'],r['method'],r['K']) for r in rows};total=len(expected_keys(job,protocol))
 save(work/'formal_job_identity.json',{'identity':identity,'job':job,'solver':solver,'parameters':params,'protocol_sha256':sha(HERE/'formal_protocol.json'),'code_sha256':manifest['code_sha256'],'original_freeze_sha256':ctx.f['freeze_sha256']})
 def progress(status):
  elapsed=time.monotonic()-start;n=len(rows)-reused
  save(work/'formal_progress.json',{'identity':identity,'job':job,'status':status,'completed':len(rows),'total':total,'reused':reused,'elapsed_seconds':elapsed,'ETA_seconds':elapsed/n*(total-len(rows)) if n else None,'rows':rows,'input_checks':ctx.input_checks})
 def certificate(status):
  save(work/'formal_certificate.json',{'status':status,'identity':identity,'job':job,'code_sha256':manifest['code_sha256'],'protocol_sha256':sha(HERE/'formal_protocol.json'),'calibration_certificate_sha256':params['certificate_sha256'],'original_freeze_sha256':ctx.f['freeze_sha256'],'records':len(rows),'expected':total,'rows':rows,'input_checks':ctx.input_checks,'peak_RSS_bytes':mem.finish(),'elapsed_seconds':time.monotonic()-start,'reused':reused})
 progress('RUNNING')
 for sid in job['scenes']:
  if all((sid,m,k) in done for m,k in combinations(protocol)):continue
  scene=test[sid];left,right,gt=ctx.load(ds,scene);dense=ds=='KITTI'
  lb=core.image_bits(np.pad(left,7,mode='reflect') if dense else left)
  rb=core.image_bits(np.pad(right,7,mode='reflect') if dense else right)
  for method,k in combinations(protocol):
   if (sid,method,k) in done:continue
   if time.monotonic()-start>protocol['soft_stop_seconds']:
    progress('PARTIAL_TIME_BUDGET');certificate('BACKEND_FORMAL_PARTIAL');return
   edges=list(range(136)) if method=='Full136' else ctx.paths[method][:k]
   tag=f'{sid}_{method}_K{k}_{backend}';log('FORMAL_BUILD_COST',ds,fold,tag)
   t=time.monotonic();c=native.cost(lb,rb,edges);cost_seconds=time.monotonic()-t
   assert np.array_equal(c.argmin(2),ref.predict_bits(lb,rb,edges,False)[7:-7,7:-7])
   log('FORMAL_SOLVE',tag,'shape',c.shape,'cost_seconds',round(cost_seconds,2))
   pp,meta=native.solve(c,backend,**solver)
   assert np.all(pp>=0) and np.all(pp<=np.minimum(255,np.arange(c.shape[1]))[None,:])
   p=predict_shape(pp,left.shape,dense);predfile=out/(tag+'.npy');np.save(predfile,p,allow_pickle=False)
   extra={}
   if dense:
    png=out/(tag+'.png');bad,n=ref.official_counts(gt,p,str(png).encode())
    support=np.isfinite(gt)&(gt>0);assert int(support.sum())==n
    metrics={'error_pixels':bad,'valid_pixels':n,'D1_pct':100*bad/n,'eval_support_sha256':array_hash(support)}
    extra={'png_file':png.relative_to(work).as_posix(),'png_sha256':sha(png)}
   else:metrics=engine.metrics(p,gt,ds,256)
   row={'dataset':ds,'fold':fold,'family':scene.get('family',sid),'scene':sid,'method':method,'K':k,'backend':backend,'scope':'frozen_heldout_evaluation','mask_sha256':digest(edges),'prediction_file':predfile.relative_to(work).as_posix(),'prediction_file_sha256':sha(predfile),'prediction_sha256':array_hash(p),'cost_WTA_verified':True,'cost_seconds':cost_seconds,'shape':list(p.shape),**metrics,**meta,**extra}
   rows.append(row);done.add((sid,method,k));save(out/(tag+'.json'),row);progress('RUNNING')
   n=len(rows)-reused;elapsed=time.monotonic()-start
   log('FORMAL_SCORED',ds,fold,tag,len(rows),'/',total,'elapsed',round(elapsed),'ETA',round(elapsed/n*(total-len(rows))))
   del c,pp,p
  del lb,rb
 assert validate_records(rows,job,protocol)
 progress('COMPLETE');certificate('BACKEND_FORMAL_COMPLETE');log('FORMAL_COMPLETE',ds,fold,backend,len(rows))

if __name__=='__main__':
 try:run()
 except BaseException:
  import traceback
  save('/kaggle/working/formal_error.json',{'status':'FAILED','traceback':traceback.format_exc()});raise

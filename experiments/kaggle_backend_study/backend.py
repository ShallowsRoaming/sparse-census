"""One-volume-at-a-time SGM/TRW-S inference, preserving the original cost domain."""
import os
for k,v in {'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}.items():os.environ[k]=v
import ctypes,sys,subprocess,time,json,hashlib,threading
from pathlib import Path
import numpy as np
import psutil
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'objective_support'))
from paper_unified.vendor import core
from generate_native import generate
from native_tools import compiler_path, compiler_output, compiler_environment

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ptr(a):return ctypes.c_void_p(a.ctypes.data)
def log(*x):print(time.strftime('%Y-%m-%d %H:%M:%S'),*x,flush=True)
def save(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(obj,indent=2),encoding='utf-8');q.replace(p)

class PeakMemory:
 def __init__(self):
  self.peak=0;self.stop=threading.Event();self.t=threading.Thread(target=self.sample,daemon=True);self.t.start()
 def sample(self):
  proc=psutil.Process()
  while not self.stop.is_set():
   self.peak=max(self.peak,proc.memory_info().rss);self.stop.wait(.1)
 def finish(self):self.stop.set();self.t.join();return self.peak

class Native:
 def __init__(self,out):
  out=Path(out);out.mkdir(parents=True,exist_ok=True);generate()
  win=sys.platform=='win32';compiler=compiler_path()
  if win:self.dllpath=os.add_dll_directory(str(Path(compiler).parent))
  p=out/('backends.dll' if win else 'backends.so')
  cmd=[compiler,'-std=c++11','-O3','-march=native','-fopenmp','-fpermissive','-shared','-Ivendor/TRW_S-v1.3','-Iderived','derived/backend_amalgamated.cpp','-o',compiler_output(p,HERE)]
  if not win:cmd.insert(1,'-fPIC')
  run=subprocess.run(cmd,cwd=HERE,env=compiler_environment(compiler),capture_output=True,text=True,encoding='utf-8',errors='replace');(out/'compile.log').write_text(run.stdout+run.stderr,encoding='utf-8')
  if run.returncode:raise RuntimeError(run.stderr[-5000:])
  self.lib=ctypes.CDLL(str(p));P=ctypes.c_void_p;I=ctypes.c_int;F=ctypes.c_float;D=ctypes.c_double
  for n,args in {'sgm_transform':[P,I,D,D,P],'build_unary':[P,P,I,I,I,I,I,F,P],'solve_sgm':[P,I,I,I,D,D,I,P,P],'solve_trws':[P,I,I,I,D,D,I,I,D,P,P],'evaluate_energy':[P,P,I,I,I,D,D,I]}.items():getattr(self.lib,n).argtypes=args
  self.lib.solve_sgm.restype=I;self.lib.solve_trws.restype=I;self.lib.evaluate_energy.restype=D
  self.lib.sgm_transform.restype=None;self.lib.build_unary.restype=None
 def cost(self,lb,rb,edges,dmax=256):
  ll=core.pack_bits(lb,edges);rr=core.pack_bits(rb,edges);_,h,w=ll.shape
  c=np.empty((h-14,w-14,dmax),np.float32)
  self.lib.build_unary(ptr(ll),ptr(rr),ll.shape[0],h,w,dmax,len(edges),np.float32(10000),ptr(c));return c
 def solve(self,c,method,p1=.02,p2=.12,diagonal=True,maxiter=20,eps=-1.):
  c=np.ascontiguousarray(c,np.float32);h,w,d=c.shape;pred=np.empty((h,w),np.int16);info=np.zeros(4,np.float64);t=time.monotonic()
  if method=='SGM':rc=self.lib.solve_sgm(ptr(c),h,w,d,p1,p2,int(diagonal),ptr(pred),ptr(info))
  elif method=='TRWS':rc=self.lib.solve_trws(ptr(c),h,w,d,p1,p2,int(diagonal),maxiter,eps,ptr(pred),ptr(info))
  else:raise ValueError(method)
  if rc:raise RuntimeError(f'{method} native status {rc}')
  meta={'backend':method,'seconds':time.monotonic()-t,'p1':p1,'p2':p2,'neighbor_count':8 if diagonal else 4,'energy':float(info[0])}
  if method=='TRWS':
   assert abs(info[0]-info[3])<=1e-7*max(1,abs(info[0])),(info[0],info[3])
   assert info[1]<=info[0]+1e-7*max(1,abs(info[0]))
   meta.update(lower_bound=float(info[1]),iterations=int(info[2]),gap=float(info[0]-info[1]),maxiter=maxiter,eps=eps)
  return pred,meta

def predict_shape(pred,shape,dense):
 if dense:assert pred.shape==shape;return pred
 assert pred.shape==(shape[0]-14,shape[1]-14)
 p=np.full(shape,-1,np.int16);p[7:-7,7:-7]=pred;return p

def preflight(job):
 import study as original
 from paper_unified import engine
 from paper_unified.protocol import array_hash,digest
 work=Path(os.environ.get('BACKEND_WORK','/kaggle/working'));inputs=Path(os.environ.get('BACKEND_INPUT','/kaggle/input'))
 runroot=work/'backend_preflight';runroot.mkdir(parents=True,exist_ok=True);mem=PeakMemory();native=Native(work/'compiled_backends');ref=original.Native(work/'compiled_reference')
 config=json.loads((HERE/'preflight_protocol.json').read_text());records=[]
 save(runroot/'environment.json',{'job':job,'config':config,'ram_bytes':psutil.virtual_memory().total,'cpu_count':psutil.cpu_count(),'python':sys.version,'numpy':np.__version__})
 for ds,fold in [('M1','1'),('KITTI','0')]:
  ctx=original.Context(ds,fold,inputs,runroot/ds,ref)
  assert core.greedy_select(ctx.mu,ctx.cov,136,ctx.weights,'diag').tolist()==ctx.paths['D_ruleM_diag']
  scene=ctx.fit[0];assert scene['id'] not in {s['id'] for s in ctx.test};dense=ds=='KITTI'
  log('PREFLIGHT_SCENE',ds,scene['id'],'TRAINING_ONLY')
  left,right,gt=ctx.load(ds,scene);ll=np.pad(left,7,mode='reflect') if dense else left;rr=np.pad(right,7,mode='reflect') if dense else right
  lb=core.image_bits(ll);rb=core.image_bits(rr)
  for method in ['C_ruleM_full','D_ruleM_diag','Full136']:
   k=136 if method=='Full136' else 64;edges=list(range(136)) if method=='Full136' else ctx.paths[method][:k]
   tag=f'{ds}_{scene["id"]}_{method}_K{k}';t=time.monotonic();log('BUILD_COST',tag)
   c=native.cost(lb,rb,edges);cost_seconds=time.monotonic()-t;log('COST_READY',tag,'shape',c.shape,'bytes',c.nbytes,'seconds',round(cost_seconds,2))
   # Verify the entire compact WTA map, including every original legal candidate domain.
   pred0=c.argmin(2).astype(np.int16);expected=ref.predict_bits(lb,rb,edges,False)[7:-7,7:-7]
   assert np.array_equal(pred0,expected),'Cost volume does not reproduce original WTA'
   maxd=np.minimum(255,np.arange(c.shape[1]))[None,:]
   for backend in ['SGM','TRWS']:
    log('SOLVE_START',tag,backend);pp,meta=native.solve(c,backend,**config['solver_parameters'])
    assert np.all(pp<=maxd) and np.all(pp>=0),'Solver selected illegal disparity'
    p=predict_shape(pp,left.shape,dense);name=tag+'_'+backend;np.save(runroot/(name+'.npy'),p,allow_pickle=False)
    if dense:
     bad,n=ref.official_counts(gt,p,str(runroot/(name+'.png')).encode());metrics={'error_pixels':bad,'valid_pixels':n,'D1_pct':100*bad/n}
    else:metrics=engine.metrics(p,gt,ds,256)
    row={'dataset':ds,'scene':scene['id'],'scope':'training_resource_preflight','method':method,'K':k,'prediction_sha256':array_hash(p),'prediction_file_sha256':sha(runroot/(name+'.npy')),'cost_WTA_verified':True,'cost_seconds':cost_seconds,'peak_RSS_bytes_so_far':mem.peak,**meta,**metrics}
    records.append(row);save(runroot/(name+'.json'),row);save(runroot/'progress.json',{'completed':len(records),'total':12,'records':records});log('SOLVE_SCORED',name,'seconds',round(meta['seconds'],2),'RSS_GiB',round(mem.peak/2**30,3),'energy',meta['energy'])
   del c
  del lb,rb,ctx
 peak=mem.finish();save(work/'backend_preflight_certificate.json',{'status':'BACKEND_RESOURCE_PREFLIGHT_PASS','records':len(records),'expected':12,'peak_RSS_bytes':peak,'scope':'Two fixed training-only full scenes; C,D K64 and Full136; no outer evaluation or parameter selection from outcomes','protocol_sha256':sha(HERE/'preflight_protocol.json'),'code_sha256':json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())['code_sha256'],'measurements':records})
 log('BACKEND_PREFLIGHT_COMPLETE',len(records),'peak_GiB',round(peak/2**30,3))

if __name__=='__main__':
 try:preflight(json.loads(os.environ.get('BACKEND_JOB','{}')))
 except BaseException:
  import traceback
  save(Path(os.environ.get('BACKEND_WORK','/kaggle/working'))/'backend_error.json',{'status':'FAILED','traceback':traceback.format_exc()});raise

"""Frozen five-objective study. New code lives outside the unchanged paper backend."""
import os
for _k,_v in {'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'2','NUMEXPR_NUM_THREADS':'1'}.items():os.environ[_k]=_v
import ctypes,csv,hashlib,json,sys,time,subprocess,platform,traceback,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE))
from paper_unified.vendor import core,mb_io
from paper_unified import engine
from paper_unified.protocol import digest,array_hash,source_manifest,split
from native_tools import compiler_path, compiler_output, compiler_environment
METHODS=('C0','MHUB','EPH','FH','WTA01');BUDGETS=(8,16,24,32,48,64,96)
START=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial');q.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8');q.replace(p)
def log(*x):print(time.strftime('%Y-%m-%d %H:%M:%S'),*x,flush=True)
def ptr(a):return ctypes.c_void_p(a.ctypes.data)

class Native:
 def __init__(self,root,official=True):
  root=Path(root);root.mkdir(parents=True,exist_ok=True)
  win=sys.platform=='win32';compiler=compiler_path()
  if win:self.dllpath=os.add_dll_directory(str(Path(compiler).parent))
  self.path=root/('objective_native.dll' if win else 'objective_native.so')
  cmd=[compiler,'-std=c++17','-O3','-march=native','-fopenmp','-shared','native.cpp','-o',compiler_output(self.path,HERE)]
  if not win:cmd.insert(1,'-fPIC')
  p=subprocess.run(cmd,cwd=HERE,env=compiler_environment(compiler),capture_output=True,text=True,encoding='utf-8',errors='replace');(root/'native_compile.log').write_text(p.stdout+p.stderr)
  if p.returncode:raise RuntimeError(p.stderr[-2000:])
  self.lib=ctypes.CDLL(str(self.path));P=ctypes.c_void_p;I=ctypes.c_int;L=ctypes.c_int64
  signatures={'pair_scores':[P,P,P,L,P,I,I,P],'full_scores':[P,P,P,P,L,P,I,I,I,P],'update_full':[P,P,L,I],'selected_metrics':[P,P,P,L,I,I,P],'kitti_errors':[P,L,P],'wta_packed':[P,P,I,I,I,I,P]}
  for name,args in signatures.items():getattr(self.lib,name).argtypes=args;getattr(self.lib,name).restype=None
  self.official=None
  if official:
   tools=HERE/'official';self.official_path=root/('official.dll' if win else 'official.so')
   if not (tools/'official_adapter.cpp').is_file():raise FileNotFoundError('Run prepare_dependencies.py with the original KITTI development kit and png++ headers first.')
   cmd=[compiler,'-std=c++11','-O3','-shared','-Iofficial/cpp','-Iofficial/include','official/official_adapter.cpp','-lpng','-o',compiler_output(self.official_path,HERE)]
   if not win:cmd.insert(1,'-fPIC')
   if win:cmd.insert(1,'-D__STDC_LIB_EXT1__=1')
   p=subprocess.run(cmd,cwd=HERE,env=compiler_environment(compiler),capture_output=True,text=True,encoding='utf-8',errors='replace');(root/'official_compile.log').write_text(p.stdout+p.stderr)
   if p.returncode:raise RuntimeError(p.stderr[-2000:])
   self.official=ctypes.CDLL(str(self.official_path));self.official.score.argtypes=[P,P,I,I,I,ctypes.c_char_p,P];self.official.score.restype=I
   prov=read(tools/'PROVENANCE.json');assert sha(tools/'official_adapter.cpp')==prov['adapter_sha256'];assert sha(tools/'cpp/evaluate_scene_flow.cpp')==prov['official_cpp_sha256']
 def official_counts(self,gt,pred,roundtrip=b''):
  g=np.ascontiguousarray(np.where(gt>0,gt,-1),np.float32);p=np.ascontiguousarray(pred,np.float32);out=np.zeros(4,np.int64)
  if self.official.score(ptr(g),ptr(p),p.shape[1],p.shape[0],1,roundtrip,ptr(out)):raise RuntimeError('Official scoring failed')
  return int(out[0]),int(out[1])
 def errors(self,gt,ds):
  gt=np.ascontiguousarray(gt,np.float32);out=np.empty((len(gt),256),np.uint8)
  if ds=='KITTI':self.lib.kitti_errors(ptr(gt),len(gt),ptr(out))
  else:out[:]=(np.abs(np.arange(256,dtype=np.float64)[None,:]-gt.astype(np.float64)[:,None])>3)
  return out
 def verify_errors(self,gt,errors):
  for lo in range(0,len(gt),128):
   gg=np.repeat(gt[lo:lo+128,None],256,axis=1);pp=np.repeat(np.arange(256,dtype=np.float32)[None,:],len(gg),axis=0)
   bad,n=self.official_counts(gg,pp);assert bad==int(errors[lo:lo+len(gg)].sum()) and n==gg.size
  # Independent numpy float32 division checks every flag, not merely totals.
  estimate=np.maximum(np.arange(256,dtype=np.float32),np.float32(1/256));delta=np.abs(gt[:,None]-estimate);ratio=delta/np.abs(gt[:,None]);assert np.array_equal(errors,(delta>3)&(ratio.astype(np.float64)>.05))
 def predict_bits(self,lb,rb,edges,dense):
  left=core.pack_bits(lb,edges);right=core.pack_bits(rb,edges);_,h,w=left.shape;p=np.empty((h,w),np.int16)
  self.lib.wta_packed(ptr(left),ptr(right),left.shape[0],h,w,256,ptr(p))
  return p[7:-7,7:-7].copy() if dense else p

def patch_border(left,right,positions,costs):
 """Only add candidates missing from raw training cache; original legal costs unchanged."""
 x=positions[:,1];a,d=np.where((np.arange(256)[None,:]>x[:,None]-7)&(np.arange(256)[None,:]<=x[:,None]))
 if not len(a):return 0
 lb=core.image_bits(np.pad(left,7,mode='reflect'));rb=core.image_bits(np.pad(right,7,mode='reflect'));pp=positions[a]+7
 values=np.zeros((len(a),136),np.uint8)
 for dy in range(-4,5):
  for dx in range(-4,5):values+=lb[pp[:,0]+dy,pp[:,1]+dx]^rb[pp[:,0]+dy,pp[:,1]-d+dx]
 costs[a,d]=values
 return len(a)

class Context:
 def __init__(self,ds,fold,input_root,out,native):
  self.ds=ds;self.fold=str(fold);self.native=native;self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.inputs=Path(input_root)
  matches=list(self.inputs.rglob(f'runs/{ds}/fold_{fold}/freeze.json'))
  if len(matches)!=1:raise RuntimeError(f'Need exact original frozen split, found {matches}')
  self.run=matches[0].parent;self.project=self.run.parents[2];self.c=read(self.project/'config.frozen.json');self.f=read(matches[0]);f=dict(self.f);saved=f.pop('freeze_sha256');assert digest(f)==saved
  c=dict(self.c);saved=c.pop('config_sha256');assert digest(c)==saved
  snapshot=read(HERE/'BASELINE_INDEX.json')[ds+'/'+self.fold]
  assert self.c['config_sha256']==snapshot['original_config_sha256'] and self.f['freeze_sha256']==snapshot['freeze_sha256'],'Mounted baseline differs from frozen study snapshot'
  assert self.c['source_manifest']==source_manifest(),'Original backend source changed'
  for n,h in self.f['artifact_hashes'].items():assert sha(self.run/n)==h
  _,self.fit,_,self.test=split(self.c,ds,fold)
  assert self.f['fit_scene_ids']==[s['id'] for s in self.fit] and self.f['held_out_scene_ids']==[s['id'] for s in self.test]
  self.fit_ds='M1' if ds=='M2' else ds
  self.paths=read(self.run/'paths.json');assert digest(self.paths)==self.f['paths_sha256'];self.mining=read(self.run/'mining.json');assert digest(self.mining['decisions'])==self.f['mining_sha256']
  z=np.load(self.run/'training_moments.npz');self.mu=np.concatenate([z['local_mu'],z['hard_mu']]);self.cov=np.concatenate([z['local_cov'],z['hard_cov']]);lam=self.f['lambda'];assert lam==self.mining['lambda']
  self.weights=np.r_[(1-lam)*core.LOCAL_WEIGHTS,np.full(3,lam/3)]
  rebuilt=core.greedy_select(self.mu,self.cov,136,self.weights,'full').tolist();assert rebuilt==self.paths['C_ruleM_full'],'C0 path reconstruction mismatch'
  reference=core.greedy_select(z['local_mu'],z['local_cov'],64,core.LOCAL_WEIGHTS).tolist();assert reference==self.f['reference_mask']
  self.identity=digest({'study':read(HERE/'study_protocol.json'),'dataset':ds,'fold':self.fold,'original_freeze':self.f['freeze_sha256'],'code':read(HERE/'PAYLOAD_MANIFEST.json')['code_sha256']})
  self.raw_roots={}
  self.input_checks={}
  save(self.out/'baseline_identity.json',{'study_identity':self.identity,'source_run':str(self.run),'original_freeze':self.f,'C0_path_sha256':digest(rebuilt)})
 def root(self,ds):
  if ds in self.raw_roots:return self.raw_roots[ds]
  if ds in ('M1','M2'):
   candidates=[self.project/'data'/ds,HERE/'raw'/ds]
   candidates=[p for p in candidates if p.is_dir()]
   if not candidates:
    archives=list(self.inputs.rglob('paper_payload.bin'));assert len(archives)==1
    target=HERE/'raw';target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archives[0]) as z:
     for name in z.namelist():
      if name.startswith('data/'+ds+'/'):
       rel=Path(name).relative_to('data');dest=target/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
    candidates=[target/ds]
  else:
   candidates=sorted({p.parent.parent for p in self.inputs.rglob('image_2/000000_10.png') if (p.parent.parent/'disp_occ_0').is_dir()})
  if not candidates:raise RuntimeError('Raw data unavailable '+ds)
  self.raw_roots[ds]=candidates[0];return candidates[0]
 def load(self,ds,scene):
  root=self.root(ds)
  for key in ('left','right','gt'):
   p=root/scene[key];expected=self.c['input_manifest'][f'{ds}/{scene["id"]}/{key}']['sha256'];assert sha(p)==expected,(ds,scene['id'],key);self.input_checks[f'{ds}/{scene["id"]}/{key}']=expected
  left=mb_io.read_gray(root/scene['left']);right=mb_io.read_gray(root/scene['right'])
  gt=np.asarray(Image.open(root/scene['gt']),np.float32)/256 if ds=='KITTI' else mb_io.read_pfm(root/scene['gt'])[0]
  assert left.shape==right.shape==gt.shape
  return left,right,gt
 def cache(self,scene):
  key=digest({'config':self.c['config_sha256'],'dataset':self.fit_ds,'scene':scene['id']});p=self.run/'cache'/(key+'.npz');stamp=self.run/'cache'/(key+'.json');assert p.is_file() and sha(p)==read(stamp)['sha256']
  with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
 def prepare(self):
  directory=self.out/'derived';directory.mkdir(exist_ok=True);meta=directory/'prepared.json'
  if meta.exists():
   record=read(meta);assert record['identity']==self.identity
   for name,h in record['hashes'].items():assert sha(directory/name)==h
   self.meta=record
  else:
   n=self.mining['local_n'];counts=np.r_[np.repeat(n,6),self.mining['far_n']].astype(int);offsets=np.r_[0,np.cumsum(counts)]
   arrays={'costs':((n,136,256),'uint8'),'errors':((n,256),'uint8'),'maxd':((n,),'int16'),'gt':((n,),'float32'),'positions':((n,2),'int32'),'pair':((int(offsets[-1]),136),'int8'),'groups':((int(offsets[-1]),),'uint8')}
   mm={name:np.lib.format.open_memmap(directory/(name+'.npy'),mode='w+',dtype=dtype,shape=shape) for name,(shape,dtype) in arrays.items()}
   for g in range(9):mm['groups'][offsets[g]:offsets[g+1]]=g
   decisions={s['id']:[] for s in self.fit}
   for scene,ai,g,hd,ud in self.mining['decisions']:decisions[scene].append((ai,g,hd))
   cursor=0;farpos=offsets[6:9].copy();scenes=[];extended=0
   for scene in self.fit:
    z=self.cache(scene);left,right,gt=self.load(self.fit_ds,scene);assert np.array_equal(z['positions'],core.deterministic_positions(left.shape,scene['id'],self.c['sampling_seed'],512));assert np.array_equal(z['gt'],gt[z['positions'][:,0],z['positions'][:,1]],equal_nan=True)
    good,local,d0=core.margin_tensor(z['costs'],z['positions'],z['gt']);m=len(good);pp=z['positions'][good];cc=z['costs'][good].copy()
    for j in range(6):mm['pair'][offsets[j]+cursor:offsets[j]+cursor+m]=local[:,j].astype(np.int8)
    for ai,g,hd in decisions[scene['id']]:
     delta=z['costs'][ai,hd].astype(np.int16)-z['costs'][ai,d0[ai]].astype(np.int16);mm['pair'][farpos[g]]=delta.astype(np.int8);farpos[g]+=1
    if self.fit_ds=='KITTI':extended+=patch_border(left,right,pp,cc)
    errors=self.native.errors(z['gt'][good],self.fit_ds)
    if self.fit_ds=='KITTI':self.native.verify_errors(z['gt'][good],errors)
    sl=slice(cursor,cursor+m);mm['costs'][sl]=cc.transpose(0,2,1);mm['errors'][sl]=errors;mm['maxd'][sl]=np.minimum(255,pp[:,1]-(0 if self.fit_ds=='KITTI' else 7));mm['gt'][sl]=z['gt'][good];mm['positions'][sl]=pp
    assert np.all(np.any((errors==0)&(np.arange(256)[None,:]<=mm['maxd'][sl,None]),axis=1))
    scenes.append({'id':scene['id'],'start':cursor,'stop':cursor+m});cursor+=m;log('PREPARED',self.ds,self.fold,scene['id'],cursor,'/',n)
   assert cursor==n and np.array_equal(farpos,offsets[7:10])
   for a in mm.values():a.flush()
   # Verify every stratum's moments against original frozen statistics.
   for g in range(9):
    a=mm['pair'][offsets[g]:offsets[g+1]].astype(np.float64);mu,cov,_=core.estimate_moments([a]);assert np.allclose(mu,self.mu[g],rtol=0,atol=1e-12);assert np.allclose(cov,self.cov[g],rtol=0,atol=1e-9)
   record={'identity':self.identity,'N':n,'counts':counts.tolist(),'offsets':offsets.tolist(),'scenes':scenes,'extended_pairs':extended,'input_checks':self.input_checks,'hashes':{name+'.npy':sha(directory/(name+'.npy')) for name in arrays}}
   save(meta,record);self.meta=record;del mm
  self.arr={n:np.load(directory/(n+'.npy'),mmap_mode='r') for n in ('costs','errors','maxd','gt','positions','pair','groups')};self.counts=np.array(self.meta['counts']);self.offsets=np.array(self.meta['offsets']);self.N=self.meta['N']
 def consistency(self):
  scene=self.fit[0];left,right,gt=self.load(self.fit_ds,scene);cache=self.cache(scene);good,_,_=core.margin_tensor(cache['costs'],cache['positions'],cache['gt']);pp=cache['positions'][good];block=self.arr['costs'][:len(good)]
  if self.fit_ds=='KITTI':
   # Direct padded single-edge cost recomputation probes every disparity on fixed anchors.
   direct=core.anchor_costs(core.image_bits(np.pad(left,7,mode='reflect')),core.image_bits(np.pad(right,7,mode='reflect')),pp[:3]+7,256);valid=core.allowable_mask(pp[:3]+7);assert np.array_equal(block[:3].transpose(0,2,1)[valid],direct[valid])
  checked=[]
  for k in (1,64):
   edges=self.paths['C_ruleM_full'][:k];cost=block[:,edges,:].sum(1,dtype=np.int16);valid=np.arange(256)[None,:]<=self.arr['maxd'][:len(good),None];pred=np.argmin(np.where(valid,cost,32767),axis=1)
   ref=engine.independent_prediction(left,right,edges,256,self.fit_ds=='KITTI');assert np.array_equal(pred,ref[pp[:,0],pp[:,1]])
   ll=np.pad(left,7,mode='reflect') if self.fit_ds=='KITTI' else left;rr=np.pad(right,7,mode='reflect') if self.fit_ds=='KITTI' else right
   native=self.native.predict_bits(core.image_bits(ll),core.image_bits(rr),edges,self.fit_ds=='KITTI');assert np.array_equal(native,ref);checked.append({'K':k,'full_prediction_sha256':array_hash(ref),'anchors':len(good)})
  save(self.out/'consistency.json',{'status':'PASS','training_scene':scene['id'],'checks':checked,'all_original_moments_verified':True,'full_error_table_official_counts_verified':self.fit_ds=='KITTI'})
 def cross(self,paircur,fullcur,k):
  empirical=[];fails=[]
  for lo,hi in zip(self.offsets[:-1],self.offsets[1:]):
   a=paircur[lo:hi].astype(np.int32);empirical.append(float(np.maximum(81*k-100*a,0).sum(dtype=np.int64))/(100*81*k*len(a)));fails.append(float((a<=0).mean()))
  selected=self._selected;mm=self.mu[:,selected].sum(1);vv=np.maximum(self.cov[:,selected][:,:,selected].sum((1,2)),0.);risk=np.ones(9);np.divide(vv,vv+mm*mm,out=risk,where=(mm>0)&(vv+mm*mm>1e-15));aa=.01-mm/(81*k);upper=(aa+np.sqrt(aa*aa+vv/(81*k)**2))/2
  assert np.all(np.array(empirical)<=upper+1e-10);assert np.all(np.array(fails)<=risk+1e-10)
  metrics=np.zeros(3,np.int64);self.native.lib.selected_metrics(ptr(fullcur),ptr(self.arr['errors']),ptr(self.arr['maxd']),self.N,81*k,100,ptr(metrics))
  return {'C0':float(self.weights@risk),'MHUB':float(self.weights@upper),'EPH':float(self.weights@np.array(empirical)),'pair_error':float(self.weights@np.array(fails)),'bound_slack':float(self.weights@(upper-empirical)),'FH':float(metrics[1])/(100*81*k*self.N),'WTA01':float(metrics[0])/self.N,'WTA_errors':int(metrics[0]),'N':self.N,'correct_bad_min_ties':int(metrics[2])}
 def select(self,method,maxk):
  ck=self.out/(method+'_checkpoint.json');trace=[];selected=[]
  if ck.exists():
   prev=read(ck);assert prev['identity']==self.identity and prev['method']==method;selected=prev['selected'];trace=prev['trace']
  paircur=np.zeros(len(self.arr['pair']),np.int16);fullcur=np.zeros((self.N,256),np.int16);used=np.zeros(136,np.uint8)
  for e in selected:paircur+=self.arr['pair'][:,e];self.native.lib.update_full(ptr(self.arr['costs']),ptr(fullcur),self.N,e);used[e]=1
  moment_m=np.zeros(9);moment_v=np.zeros(9);prior_edges=[]
  for e in selected:
   moment_m=moment_m+self.mu[:,e];moment_v=moment_v+self.cov[:,e,e]
   if prior_edges:moment_v+=2*self.cov[:,e,prior_edges].sum(-1)
   prior_edges.append(e)
  t=time.monotonic()
  for k in range(len(selected)+1,maxk+1):
   available=np.flatnonzero(~used.astype(bool));scores=np.full(136,np.inf)
   if method in ('C0','MHUB'):
    m=moment_m;v=moment_v
    mm=m[:,None]+self.mu[:,available];vv=v[:,None]+self.cov[:,available,available]
    if selected:vv+=2*self.cov[:,available][:,:,selected].sum(-1)
    if method=='MHUB':assert np.min(vv)>-1e-6
    vv=np.maximum(vv,0.)
    if method=='C0':
     b=np.ones_like(mm);np.divide(vv,vv+mm*mm,out=b,where=(mm>0)&(vv+mm*mm>1e-15));ss=self.weights@b
    else:
     a=.01-mm/(81*k);ss=self.weights@((a+np.sqrt(a*a+vv/(81*k)**2))/2)
    scores[available]=ss
   elif method=='EPH':
    sums=np.zeros((9,136),np.int64);self.native.lib.pair_scores(ptr(self.arr['pair']),ptr(paircur),ptr(self.arr['groups']),len(paircur),ptr(used),81*k,100,ptr(sums));scores[available]=(self.weights@(sums/(self.counts[:,None]*100*81*k))) [available]
   else:
    sums=np.zeros(136,np.int64);self.native.lib.full_scores(ptr(self.arr['costs']),ptr(fullcur),ptr(self.arr['errors']),ptr(self.arr['maxd']),self.N,ptr(used),81*k,100,0 if method=='WTA01' else 1,ptr(sums));scores[available]=sums[available]/(self.N*(1 if method=='WTA01' else 100*81*k))
   edge=int(np.argmin(scores));value=float(scores[edge]);assert np.isfinite(value)
   if method=='C0':assert edge==self.paths['C_ruleM_full'][k-1],(k,edge,self.paths['C_ruleM_full'][k-1])
   best=scores[available];ties=int((best==value).sum());larger=best[best>value];gap=float(larger.min()-value) if len(larger) else None
   moment_m=moment_m+self.mu[:,edge];moment_v=moment_v+self.cov[:,edge,edge]
   if selected:moment_v+=2*self.cov[:,edge,selected].sum(-1)
   selected.append(edge);used[edge]=1;paircur+=self.arr['pair'][:,edge];self.native.lib.update_full(ptr(self.arr['costs']),ptr(fullcur),self.N,edge);self._selected=selected
   row={'K':k,'edge':edge,'objective':value,'best_ties':ties,'next_score_gap':gap,'selection_elapsed_seconds':time.monotonic()-t}
   if k in BUDGETS:row['cross']=self.cross(paircur,fullcur,k)
   trace.append(row);save(ck,{'identity':self.identity,'method':method,'selected':selected,'trace':trace,'complete_to_K':k,'max_K':maxk})
   if k%8==0 or k==1:log('SELECT',self.ds,self.fold,method,'K',k,'score',value,'ties',ties,'elapsed',round(time.monotonic()-t,1))
  return {'method':method,'path':selected,'path_sha256':digest(selected),'trace':trace}
 def heldout_diagnostic(self,scene,paths):
  left,right,gt=self.load(self.ds,scene);pp=core.deterministic_positions(left.shape,scene['id'],self.c['sampling_seed'],512);raw=core.anchor_costs(core.image_bits(left),core.image_bits(right),pp,256);good,_,_=core.margin_tensor(raw,pp,gt[pp[:,0],pp[:,1]]);pp=pp[good];cc=raw[good].copy()
  if self.ds=='KITTI':patch_border(left,right,pp,cc)
  error=self.native.errors(gt[pp[:,0],pp[:,1]],self.ds);maxd=np.minimum(255,pp[:,1]-(0 if self.ds=='KITTI' else 7));valid=np.arange(256)[None,:]<=maxd[:,None];result={}
  for method,item in paths.items():
   cost=cc[:,:,item['path'][:64]].sum(2,dtype=np.int16);pred=np.argmin(np.where(valid,cost,32767),1);bad=int(error[np.arange(len(good)),pred].sum());result[method]={'K':64,'errors':bad,'anchors':len(good),'rate':bad/len(good)}
  return result
 def evaluate(self,paths,baseline=None):
  frozen=self.out/'selection_certificate.json';assert frozen.exists() and read(frozen)['status']=='SELECTION_FROZEN'
  base=baseline if baseline is not None else {(r['dataset'],r['scene_id'],int(r['K'])):r for r in csv.DictReader((HERE/'baseline_C0.csv').open(encoding='utf-8-sig'))};rows=[]
  ev=self.out/'evaluation';ev.mkdir(exist_ok=True)
  for scene in self.test:
   target=ev/(scene['id']+'.json')
   if target.exists():
    prior=read(target);assert prior['study_identity']==self.identity
    for r in prior['rows']:
     if r.get('prediction_file'):assert sha(ev/r['prediction_file'])==r['prediction_file_sha256']
    rows.extend(prior['rows']);continue
   left,right,gt=self.load(self.ds,scene);dense=self.ds=='KITTI';lb=core.image_bits(np.pad(left,7,mode='reflect') if dense else left);rb=core.image_bits(np.pad(right,7,mode='reflect') if dense else right)
   # Every scene checks the new integer implementation against archived C0 K64.
   c0=self.native.predict_bits(lb,rb,paths['C0']['path'][:64],dense);ref=base[(self.ds,scene['id'],64)];assert array_hash(c0)==ref['prediction_sha256'],('C0 prediction mismatch',self.ds,scene['id'])
   scene_rows=[]
   for method in METHODS:
    for k in BUDGETS:
     edges=paths[method]['path'][:k];r={'study_identity':self.identity,'dataset':self.ds,'fold_id':self.fold,'scene_id':scene['id'],'family_id':str(scene.get('family','')),'method_id':method,'K':k,'mask_sha256':array_hash(np.array(sorted(edges),np.int16)),'path_sha256':paths[method]['path_sha256'],'gamma':.01 if method in ('MHUB','EPH','FH') else None,'original_freeze_sha256':self.f['freeze_sha256'],'status':'ok'}
     if method=='C0':
      b=base[(self.ds,scene['id'],k)];assert b['freeze_sha256']==self.f['freeze_sha256'] and b['mask_sha256']==r['mask_sha256'];r.update({q:b[q] for q in ('error_pixels','valid_pixels','metric_bad3_pct','metric_epe_px','eval_support_sha256','prediction_sha256')});r['reused_baseline']=True;r['baseline_record_sha256']=digest(b)
     else:
      pred=self.native.predict_bits(lb,rb,edges,dense);name=f'{scene["id"]}_{method}_K{k}.npy';np.save(ev/name,pred,allow_pickle=False)
      if dense:
       bad,n=self.native.official_counts(gt,pred,str(ev/(scene['id']+'_'+method+'_roundtrip.png')).encode() if k==64 else b'');metrics={'error_pixels':bad,'valid_pixels':n,'metric_bad3_pct':'','metric_epe_px':'','eval_support_sha256':array_hash(np.isfinite(gt)&(gt>0))}
      else:metrics=engine.metrics(pred,gt,self.ds,256)
      r.update(metrics);r.update(prediction_file=name,prediction_file_sha256=sha(ev/name),prediction_sha256=array_hash(pred),reused_baseline=False)
     scene_rows.append(r)
   del lb,rb
   diagnostic=self.heldout_diagnostic(scene,paths);save(target,{'study_identity':self.identity,'rows':scene_rows,'matched_heldout_anchor_diagnostic':diagnostic,'C0_K64_full_image_hash_verified':True});rows.extend(scene_rows);log('EVALUATED',self.ds,self.fold,scene['id'],'rows',len(rows),'/',35*len(self.test))
   with (self.out/'per_scene_metrics.csv').open('w',newline='',encoding='utf-8') as f:
    fields=sorted({q for r in rows for q in r});w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
  assert len(rows)==35*len(self.test)
  save(self.out/'shard_certificate.json',{'status':'OBJECTIVE_SHARD_COMPLETE','study_identity':self.identity,'dataset':self.ds,'fold':self.fold,'scenes':len(self.test),'rows':len(rows),'new_predictions':28*len(self.test),'reused_C0':7*len(self.test),'metrics_sha256':sha(self.out/'per_scene_metrics.csv'),'selection_certificate_sha256':sha(frozen),'inputs':self.input_checks})

def run_job(job):
 work=Path(os.environ.get('OBJECTIVE_WORK','/kaggle/working'));inputs=Path(os.environ.get('OBJECTIVE_INPUT','/kaggle/input'));native=Native(work/'compiled')
 save(work/'study_environment.json',{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'job':job,'protocol':read(HERE/'study_protocol.json')})
 jobs=[('M1','1'),('KITTI','0')] if job['mode']=='preflight' else [(job['dataset'],str(job['fold']))]
 reports=[]
 for ds,fold in jobs:
  out=work/'objective_results'/ds/('fold_'+fold);ctx=Context(ds,fold,inputs,out,native);ctx.prepare();ctx.consistency();maxk=64 if job['mode']=='preflight' else 96;paths={}
  for method in METHODS:paths[method]=ctx.select(method,maxk)
  save(out/'paths.json',paths);certificate={'status':'SELECTION_FROZEN','study_identity':ctx.identity,'max_K':maxk,'methods':list(METHODS),'path_sha256s':{m:x['path_sha256'] for m,x in paths.items()},'paths_file_sha256':sha(out/'paths.json'),'frozen_before_heldout_loading':True};save(out/'selection_certificate.json',certificate)
  if job['mode']=='formal':ctx.evaluate(paths)
  else:reports.append({'dataset':ds,'fold':fold,'status':'PASS','N':ctx.N,'max_K':maxk,'methods':list(paths),'path_sha256s':certificate['path_sha256s'],'extended_pairs':ctx.meta['extended_pairs'],'elapsed_seconds':time.monotonic()-START})
  del ctx
 if job['mode']=='preflight':save(work/'preflight_certificate.json',{'status':'OBJECTIVE_PREFLIGHT_PASS','jobs':reports,'elapsed_seconds':time.monotonic()-START,'scope':'All fit scenes, original anchors and statistics, five paths to K64, official metric table, original/native matching checks; no held-out scene evaluation.'})
 log('JOB_COMPLETE',job,'elapsed',round(time.monotonic()-START,1))

if __name__=='__main__':
 try:run_job(json.loads(os.environ['OBJECTIVE_JOB']))
 except BaseException:
  work=Path(os.environ.get('OBJECTIVE_WORK','/kaggle/working'));save(work/'objective_error.json',{'status':'FAILED','error':traceback.format_exc()});raise

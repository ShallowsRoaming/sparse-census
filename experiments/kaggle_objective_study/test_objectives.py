import unittest,sys,ctypes
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT.parent))
from study import Native,ptr,patch_border
from paper_unified.vendor import core

class Objectives(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.n=Native(ROOT/'local_compiled',official=False);cls.rng=np.random.default_rng(20261031)
 def test_pair_integer_hinge(self):
  rng=self.rng;z=rng.integers(-81,82,(71,136),dtype=np.int8);cur=rng.integers(-300,301,71,dtype=np.int16);groups=rng.integers(0,9,71,dtype=np.uint8);used=np.zeros(136,np.uint8);used[[2,5]]=1;out=np.zeros((9,136),np.int64)
  self.n.lib.pair_scores(ptr(z),ptr(cur),ptr(groups),len(cur),ptr(used),81*32,100,ptr(out))
  expected=np.stack([np.maximum(81*32-100*(cur[groups==g,None].astype(np.int32)+z[groups==g].astype(np.int32)),0).sum(0,dtype=np.int64) for g in range(9)]);expected[:,used.astype(bool)]=0
  np.testing.assert_array_equal(out,expected)
 def test_full_objectives_and_updates(self):
  rng=self.rng;n=13;cost=rng.integers(0,82,(n,136,256),dtype=np.uint8);current=rng.integers(0,1000,(n,256),dtype=np.int16);error=(np.abs(np.arange(256)[None,:]-rng.uniform(10,40,n)[:,None])>3).astype(np.uint8);maxd=np.full(n,255,np.int16);maxd[0]=23;used=np.zeros(136,np.uint8);used[[4,6]]=1
  for mode in (0,1):
   out=np.zeros(136,np.int64);self.n.lib.full_scores(ptr(cost),ptr(current),ptr(error),ptr(maxd),n,ptr(used),81*64,100,mode,ptr(out));expected=[]
   for e in range(136):
    total=0
    if not used[e]:
     for i in range(n):
      cc=current[i,:maxd[i]+1].astype(np.int32)+cost[i,e,:maxd[i]+1];ee=error[i,:maxd[i]+1].astype(bool)
      if mode==0:total+=int(ee[np.argmin(cc)])
      else:total+=max(0,81*64-100*(cc[ee].min()-cc[~ee].min()))
    expected.append(total)
   np.testing.assert_array_equal(out,expected)
  before=current.copy();self.n.lib.update_full(ptr(cost),ptr(current),n,17);np.testing.assert_array_equal(current,before+cost[:,17].astype(np.int16))
 def test_full_wta_tie_smallest_disparity(self):
  c=np.zeros((2,136,256),np.uint8);cur=np.zeros((2,256),np.int16);err=np.zeros((2,256),np.uint8);err[:,0]=1;maxd=np.full(2,10,np.int16);used=np.zeros(136,np.uint8);out=np.zeros(136,np.int64)
  self.n.lib.full_scores(ptr(c),ptr(cur),ptr(err),ptr(maxd),2,ptr(used),81,100,0,ptr(out));np.testing.assert_array_equal(out,np.full(136,2))
 def test_integer_matcher_matches_original(self):
  rng=self.rng;l=rng.integers(0,256,(25,53)).astype(np.float32);r=rng.integers(0,256,(25,53)).astype(np.float32)
  for dense in (False,True):
   ll=np.pad(l,7,mode='reflect') if dense else l;rr=np.pad(r,7,mode='reflect') if dense else r;lb=core.image_bits(ll);rb=core.image_bits(rr)
   for k in (1,16,64,96,136):
    edges=rng.choice(136,k,replace=False);got=self.n.predict_bits(lb,rb,edges,dense);ref=core.wta_full_image(ll,rr,edges,256)
    if dense:ref=ref[7:-7,7:-7]
    np.testing.assert_array_equal(got,ref)
 def test_border_extension_exact_all_candidates(self):
  rng=self.rng;l=rng.integers(0,256,(26,45)).astype(np.float32);r=rng.integers(0,256,(26,45)).astype(np.float32);pos=np.array([[8,15],[14,20]],np.int32)
  old=core.anchor_costs(core.image_bits(l),core.image_bits(r),pos,256);got=old.copy();count=patch_border(l,r,pos,got);self.assertEqual(count,14)
  direct=core.anchor_costs(core.image_bits(np.pad(l,7,mode='reflect')),core.image_bits(np.pad(r,7,mode='reflect')),pos+7,256);valid=np.arange(256)[None,:]<=pos[:,1,None]
  np.testing.assert_array_equal(got[valid],direct[valid]);original=core.allowable_mask(pos);np.testing.assert_array_equal(got[original],old[original])
 def test_empirical_bounds_population_moments(self):
  rng=self.rng
  for k in (1,16,64,96):
   z=rng.integers(-81*k,81*k+1,91).astype(np.float64);m=z.mean();v=((z-m)**2).mean();x=z/(81*k);u=(.01-x.mean()+np.sqrt((.01-x.mean())**2+x.var()))/2;h=np.maximum(.01-x,0).mean();risk=(z<=0).mean();cant=v/(v+m*m) if m>0 else 1
   self.assertLessEqual(h,u+1e-12);self.assertLessEqual(risk,cant+1e-12);self.assertLessEqual(risk,h/.01+1e-12)
if __name__=='__main__':unittest.main(verbosity=2)

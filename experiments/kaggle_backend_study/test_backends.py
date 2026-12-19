import unittest,itertools
from pathlib import Path
import numpy as np
from backend import Native,ptr,core

def energy(c,p,p1,p2,diagonal=True):
 h,w,d=c.shape;e=sum(float(c[y,x,p[y,x]]) for y in range(h) for x in range(w))
 for y in range(h):
  for x in range(w):
   for dy,dx in ([(0,1),(1,0),(1,1),(1,-1)] if diagonal else [(0,1),(1,0)]):
    yy=y+dy;xx=x+dx
    if yy<h and 0<=xx<w:
     diff=abs(int(p[y,x])-int(p[yy,xx]));e+=0 if diff==0 else p1 if diff==1 else p2
 return e

def sgm_reference(c,p1,p2,diagonal):
 h,w,d=c.shape;score=np.zeros_like(c,np.float64)
 dirs=[(0,1),(0,-1),(1,0),(-1,0)]+([(1,1),(-1,-1),(1,-1),(-1,1)] if diagonal else [])
 v=np.array([[0 if a==b else p1 if abs(a-b)==1 else p2 for b in range(d)] for a in range(d)])
 for dy,dx in dirs:
  path=np.zeros_like(c,np.float64)
  for y in (range(h) if dy>=0 else range(h-1,-1,-1)):
   for x in (range(w) if dx>=0 else range(w-1,-1,-1)):
    yy=y-dy;xx=x-dx
    path[y,x]=c[y,x]
    if 0<=yy<h and 0<=xx<w:path[y,x]+=np.min(path[yy,xx,:,None]+v,axis=0)-path[yy,xx].min()
  score+=path
 return score.argmin(2).astype(np.int16)

class Backends(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.n=Native(Path(__file__).parent/'compiled_tests')
 def test_p1p2_transform_exact(self):
  rng=np.random.default_rng(81)
  for d in [1,2,5,17]:
   for _ in range(15):
    a=rng.normal(size=d);p1=.03;p2=.23;o=np.empty(d)
    self.n.lib.sgm_transform(ptr(a),d,p1,p2,ptr(o))
    ref=np.array([min(a[j]+(0 if j==i else p1 if abs(i-j)==1 else p2) for j in range(d))-a.min() for i in range(d)])
    np.testing.assert_allclose(o,ref,atol=1e-14,rtol=0)
 def test_sgm_matches_naive_paths(self):
  rng=np.random.default_rng(19)
  for shape in [(1,5,5),(4,1,4),(3,4,5)]:
   c=rng.random(shape).astype(np.float32)
   for diag in [False,True]:
    p,_=self.n.solve(c,'SGM',.03,.23,diag);np.testing.assert_array_equal(p,sgm_reference(c,.03,.23,diag))
 def test_trws_chain_exact_and_lower_bound(self):
  rng=np.random.default_rng(17)
  for _ in range(8):
   c=rng.random((1,4,3)).astype(np.float32);p,m=self.n.solve(c,'TRWS',.05,.31,False,maxiter=30)
   opt=min(energy(c,np.array(x).reshape(1,4),.05,.31,False) for x in itertools.product(range(3),repeat=4))
   self.assertAlmostEqual(m['energy'],opt,places=7);self.assertAlmostEqual(m['lower_bound'],opt,places=7)
 def test_trws_cyclic_energy_and_bound(self):
  rng=np.random.default_rng(23)
  for diag in [False,True]:
   c=rng.random((2,2,3)).astype(np.float32);p,m=self.n.solve(c,'TRWS',.05,.31,diag,maxiter=30)
   opt=min(energy(c,np.array(x).reshape(2,2),.05,.31,diag) for x in itertools.product(range(3),repeat=4))
   self.assertLessEqual(m['lower_bound'],opt+1e-7);self.assertGreaterEqual(m['energy'],opt-1e-7);self.assertAlmostEqual(m['energy'],energy(c,p,.05,.31,diag),places=7)
 def test_zero_smooth_and_ties(self):
  c=np.random.default_rng(3).integers(0,8,(3,4,5)).astype(np.float32)
  for method in ['SGM','TRWS']:
   p,_=self.n.solve(c,method,0,0,maxiter=3);np.testing.assert_array_equal(p,c.argmin(2))
 def test_cost_volume_matches_original_every_cell(self):
  rng=np.random.default_rng(7);l=rng.integers(0,256,(25,34)).astype(np.float32);r=rng.integers(0,256,l.shape).astype(np.float32)
  for dense in [False,True]:
   ll=np.pad(l,7,mode='reflect') if dense else l;rr=np.pad(r,7,mode='reflect') if dense else r;lb=core.image_bits(ll);rb=core.image_bits(rr)
   for k in [1,64,136]:
    edges=list(range(k));c=self.n.cost(lb,rb,edges,16);h,w,d=c.shape;yy,xx=np.indices((h,w));pos=np.c_[yy.ravel()+7,xx.ravel()+7]
    raw=core.anchor_costs(lb,rb,pos,16)[:,:,edges].sum(2).reshape(h,w,16)/(81*k);valid=np.arange(16)[None,None,:]<=xx[:,:,None]
    np.testing.assert_allclose(c[valid],raw[valid],rtol=0,atol=4e-8);self.assertTrue((c[~valid]==10000).all())
if __name__=='__main__':unittest.main(verbosity=2)

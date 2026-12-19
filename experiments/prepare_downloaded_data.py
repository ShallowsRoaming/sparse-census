from pathlib import Path
import hashlib, json, random, zipfile, shutil
import numpy as np
from PIL import Image
root = Path(__file__).resolve().parent
out = root / 'middlebury_data'
out.mkdir(exist_ok=True)
archives=[]
for name in ['MiddEval3-data-Q.zip','MiddEval3-GT0-Q.zip']:
    p=root/'downloads'/name
    with zipfile.ZipFile(p) as z:
        bad=z.testzip()
        if bad: raise ValueError(bad)
        for member in z.infolist():
            target=(out/member.filename).resolve()
            if not target.is_relative_to(out.resolve()): raise ValueError('unsafe ZIP path')
        z.extractall(out)
    archives.append(dict(file=name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
def pfm(p):
    with p.open('rb') as f:
        assert f.readline().strip()==b'Pf'
        line=f.readline()
        while line.startswith(b'#'): line=f.readline()
        w,h=map(int,line.split())
        scale=float(f.readline())
        a=np.fromfile(f,dtype='<f4' if scale<0 else '>f4')
        assert a.size==w*h
        return np.flipud(a.reshape(h,w))  # Middlebury stores disparity values directly; scale sign controls endian
scenes=[]
for gt in sorted(out.rglob('disp0GT.pfm')):
    d=gt.parent
    with Image.open(d/'im0.png') as im: size=im.size
    with Image.open(d/'im1.png') as im: assert im.size==size
    a=pfm(gt)
    assert a.shape==size[::-1]
    valid=np.isfinite(a)&(a>0)
    with Image.open(d/'mask0nocc.png') as im:
        assert im.size==size
        mask=np.asarray(im)
    calib=(d/'calib.txt').read_text()
    ndisp=int(next(s.split('=')[1] for s in calib.splitlines() if s.startswith('ndisp=')))
    scenes.append(dict(name=d.name,path=str(d.relative_to(out)),width=size[0],height=size[1],valid_pixels=int(valid.sum()),valid_fraction=float(valid.mean()),disparity_min=float(a[valid].min()),disparity_max=float(a[valid].max()),ndisp=ndisp,mask_values=np.unique(mask).tolist()))
assert len(scenes)==15, len(scenes)
names=sorted(s['name'] for s in scenes)
random.Random(20261021).shuffle(names)
manifest=dict(source='https://vision.middlebury.edu/stereo/submit3/',resolution='Q',disparity_unit='quarter-resolution image pixels',pfm_scale_policy='Use raw float disparities; scale sign determines endian; no magnitude multiplication',archives=archives,scenes=scenes,split=dict(seed=20261021,algorithm='Python random.Random shuffle of sorted names; first 10 train',train=names[:10],holdout=names[10:]),note='Official trainingQ split internally into 10 train and 5 holdout; official testQ has no public GT. mask raw labels retained; evaluation mask policy not yet frozen.')
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


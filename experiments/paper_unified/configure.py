"""Create editable manifests; never infer KITTI folds or train from test data."""
import csv
from pathlib import Path
from .protocol import template, M2_SCENES
from .vendor import mb_io

def local_config(project, kitti_root=None, folds_csv=None):
    project=Path(project).resolve();c=template()
    m1=project/'middlebury_data/MiddEval3/trainingQ'
    c['datasets']['M1']={'root':str(m1),'scenes':[
        {'id':s,'family':str(f),'left':f'{s}/im0.png','right':f'{s}/im1.png','gt':f'{s}/disp0GT.pfm'}
        for f,ss in mb_io.FAMILIES for s in ss]}
    m2=project/'middlebury_data/m2_additional_q'
    if m2.is_dir():
        c['datasets']['M2']={'root':str(m2),'scenes':[
            {'id':s,'left':f'{s}/im0.png','right':f'{s}/im1.png','gt':f'{s}/disp0GT_q.pfm'} for s in M2_SCENES]}
    if kitti_root:
        if not folds_csv: raise ValueError('KITTI requires existing explicit fold CSV; no random fallback')
        with Path(folds_csv).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        c['datasets']['KITTI']={'root':str(Path(kitti_root).resolve()),'scenes':[
            {'id':r['scene'],'fold':str(r['fold']),'left':f'image_2/{r["scene"]}.png',
             'right':f'image_3/{r["scene"]}.png','gt':f'disp_occ_0/{r["scene"]}.png'} for r in rows]}
    return c

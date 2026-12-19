import copy
import csv
import tempfile
import shutil
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
from paper_unified.vendor import core, mb_io
from paper_unified.protocol import template, freeze, check_config, array_hash, read_json, write_json, BUDGETS, M2_SCENES
from paper_unified.engine import prefix_predictions, independent_prediction, metrics, train, evaluate, export_rows, load_freeze
from paper_unified.results import validate, summarize, expected_keys, aggregate

def pfm(path,a):
    with Path(path).open('wb') as f:
        f.write(f'Pf\n{a.shape[1]} {a.shape[0]}\n-1.0\n'.encode());f.write(np.flipud(a).astype('<f4').tobytes())

class BackendTests(unittest.TestCase):
    def test_all_prefixes_equal_independent_at_word_boundaries(self):
        rng=np.random.default_rng(4);a=rng.random((19,49),dtype=np.float32);b=rng.random(a.shape,dtype=np.float32)
        path=rng.permutation(136).tolist();ks=[1,8,63,64,65,127,128,129,136]
        for dense in (False,True):
            preds=prefix_predictions(a,b,path,ks,12,dense,tile_rows=3)
            for i,k in enumerate(ks):
                np.testing.assert_array_equal(preds[i],independent_prediction(a,b,path[:k],12,dense))

    def test_ties_choose_zero_and_dense_borders_are_predicted(self):
        a=np.zeros((17,24),np.float32)
        p=prefix_predictions(a,a,list(range(136)),[1,136],9,True,tile_rows=2)
        self.assertTrue((p==0).all())

    def test_kitti_thresholds_and_support_are_fixed(self):
        gt=np.array([[100.,100.,10.,10.,0.]])
        pred=np.array([[105.,106.,13.,14.,0.]])
        m=metrics(pred,gt,'KITTI',256)
        self.assertEqual(m['valid_pixels'],4);self.assertEqual(m['error_pixels'],2)
        self.assertEqual(m['eval_support_sha256'],metrics(pred+1,gt,'KITTI',256)['eval_support_sha256'])
        with self.assertRaises(ValueError):metrics(np.full_like(pred,-1),gt,'KITTI',256)

    def test_greedy_prefix_matches_independent_budget_and_diag(self):
        rng=np.random.default_rng(72);mu=rng.normal(2,1,(2,136))
        x=rng.normal(size=(2,136,12));cov=np.einsum('gik,gjk->gij',x,x);w=np.array([.4,.6])
        for mode in ('full','diag'):
            path=core.greedy_select(mu,cov,136,w,mode)
            for k in (1,8,64,96,136):np.testing.assert_array_equal(path[:k],core.greedy_select(mu,cov,k,w,mode))
        self.assertEqual(len(set(path)),136)

class PipelineTests(unittest.TestCase):
    def test_synthetic_kitti_all_valid_support_and_m2_train_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=template();c['anchors']=4;c['gact_population']=2;c['gact_budget']=2
            c['protocol_id']='SYNTHETIC_ENGINEERING_ONLY';c['dmax']={ds:64 for ds in ('M1','M2','KITTI')}
            rng=np.random.default_rng(74)
            a=rng.integers(0,256,(19,80),np.uint8);b=rng.integers(0,256,a.shape,np.uint8)
            Image.fromarray(a).save(root/'left.png');Image.fromarray(b).save(root/'right.png')
            pfm(root/'gt.pfm',np.full(a.shape,6.,np.float32));Image.fromarray(np.full(a.shape,6*256,np.uint16)).save(root/'gt.png')
            def scene(name,**extra): return {'id':name,'left':'left.png','right':'right.png','gt':'gt.pfm',**extra}
            c['datasets']={'M1':{'root':str(root),'scenes':[scene(s,family=str(f)) for f,ss in mb_io.FAMILIES for s in ss]},
                           'M2':{'root':str(root),'scenes':[scene(s) for s in M2_SCENES]},
                           'KITTI':{'root':str(root),'scenes':[scene(f'{i:06d}_10',fold=str(i%5),gt='gt.png') for i in range(200)]}}
            c=freeze(c,root/'frozen.json')
            for ds,fold in (('M2','M1_all'),('KITTI','0')):
                run=root/ds;f=train(c,ds,fold,run);evaluate(c,ds,fold,run,smoke=True,tile_rows=5,scene_limit=1)
                rows=export_rows([run],root/f'{ds}.csv',smoke=True)
                self.assertEqual(len(rows),5)
                self.assertEqual(validate(c,rows,[run],partial=True)['status'],'PARTIAL')
                self.assertEqual(len(f['fit_scene_ids']),15 if ds=='M2' else 160)
                if ds=='KITTI':self.assertEqual(rows[0]['valid_pixels'],a.size)

    def test_full_table4_math_and_static_figures(self):
        # Focused aggregation fixture: validation is mocked, not a fake real experiment.
        from paper_unified.analysis_outputs import paired_statistics
        c=template();c['protocol_id']='SYNTHETIC_ENGINEERING_ONLY';c['datasets']={'M1':{'scenes':[{'id':s,'family':str(f)} for f,ss in mb_io.FAMILIES for s in ss]}}
        families={s:str(f) for f,ss in mb_io.FAMILIES for s in ss};rows=[]
        for ds,fold,s,method,k,seed in sorted(expected_keys(c)):
            best=20 if int(fold)%2 else 80
            bad=10+abs(k-best)//10+(method!='C_ruleM_full')
            rows.append({'dataset':ds,'fold_id':fold,'scene_id':s,'family_id':families[s],
                         'method_id':method,'K':k,'seed':seed,'valid_pixels':100,
                         'error_pixels':bad,'metric_bad3_pct':float(bad),'metric_epe_px':bad/10})
        with tempfile.TemporaryDirectory() as tmp:
            with patch('paper_unified.results.validate',return_value={'status':'ARTIFACT_PASS'}):
                tables,t4=summarize(c,rows,tmp,[])
            self.assertLess(t4[0]['oracle_error_pct'],t4[0]['global_error_pct'])
            self.assertLessEqual(t4[0]['global_error_pct'],t4[0]['fixed_error_pct'])
            self.assertEqual(len(tables),36)
            for name in ('table_4.tex','M1_table.tex','length_curves.png','m1_covariance_family.png','paired_pointwise_intervals.csv'):
                self.assertGreater((Path(tmp)/name).stat().st_size,100)
            qa=Path(__file__).resolve().parents[1]/'verification';qa.mkdir(exist_ok=True)
            for name in ('length_curves.png','m1_covariance_family.png'):
                shutil.copy2(Path(tmp)/name,qa/f'synthetic_{name}')

    def test_complete_synthetic_m1_fold_and_resume_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=template();c['protocol_id']='SYNTHETIC_ENGINEERING_ONLY'
            c['anchors']=24;c['dmax']['M1']=64;c['gact_population']=2;c['gact_budget']=2
            scenes=[];rng=np.random.default_rng(103)
            for family,names in mb_io.FAMILIES:
                for name in names:
                    d=root/name;d.mkdir();left=rng.integers(0,256,(23,80),np.uint8);right=rng.integers(0,256,left.shape,np.uint8)
                    Image.fromarray(left).save(d/'im0.png');Image.fromarray(right).save(d/'im1.png')
                    pfm(d/'gt.pfm',np.full(left.shape,6.,np.float32))
                    scenes.append({'id':name,'family':str(family),'left':f'{name}/im0.png','right':f'{name}/im1.png','gt':f'{name}/gt.pfm'})
            c['datasets']={'M1':{'root':str(root),'scenes':scenes}}
            c=freeze(c,root/'frozen.json');check_config(c)
            run=root/'run';f=train(c,'M1','1',run)
            self.assertNotIn('Adirondack',f['fit_scene_ids']);self.assertEqual(len(f['fit_scene_ids']),14)
            evaluate(c,'M1','1',run,tile_rows=5)
            csvfile=root/'rows.csv';rows=export_rows([run],csvfile)
            self.assertEqual(len(rows),193)
            r=validate(c,rows,[run],partial=True);self.assertEqual(r['status'],'PARTIAL',r)
            self.assertEqual(validate(c,rows,[run])['status'],'FAIL')
            self.assertEqual(validate(c,rows+[rows[0]],[run],partial=True)['status'],'FAIL')
            modified=copy.deepcopy(rows);modified[0]['mask_sha256']='0'*64
            self.assertEqual(validate(c,modified,[run],partial=True)['status'],'FAIL')
            evaluate(c,'M1','1',run,tile_rows=5) # source-bound resume, no recomputation
            self.assertEqual(train(c,'M1','1',run)['freeze_sha256'],f['freeze_sha256'])
            changed=root/'ArtL'/'im0.png';original=changed.read_bytes();changed.write_bytes(b'changed training image')
            with self.assertRaises(ValueError):load_freeze(c,'M1','1',run)
            changed.write_bytes(original)
            (run/'paths.json').write_text('{}')
            with self.assertRaises(ValueError):load_freeze(c,'M1','1',run)

    def test_expected_record_counts_and_family_aggregation(self):
        c=template();scenes=[{'id':s,'family':str(f)} for f,ss in mb_io.FAMILIES for s in ss]
        c['datasets']={'M1':{'scenes':scenes},'M2':{'scenes':[{'id':str(i)} for i in range(13)]},
                       'KITTI':{'scenes':[{'id':str(i),'fold':i%5} for i in range(200)]}}
        self.assertEqual(len(expected_keys(c)),44004)
        rs=[{'family_id':'1','metric_bad3_pct':10},{'family_id':'2','metric_bad3_pct':20},{'family_id':'2','metric_bad3_pct':40}]
        self.assertEqual(aggregate('M1',rs),20.)

    def test_config_rejects_incomplete_protocol(self):
        c=template()
        with self.assertRaises(ValueError):check_config(c,False)

if __name__=='__main__':unittest.main()

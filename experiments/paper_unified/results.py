from __future__ import annotations
import csv
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from .protocol import BUDGETS, METHODS, array_hash, digest, read_json, write_json, split, check_config
from .engine import load_freeze

def load_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def expected_keys(c):
    keys=set()
    for ds,data in c['datasets'].items():
        for s in data['scenes']:
            fold='M1_all' if ds=='M2' else str(s['family'] if ds=='M1' else s['fold'])
            for method in METHODS:
                ks=range(1,137) if method=='C_ruleM_full' else (136,) if method=='Full136' else BUDGETS
                seeds=c['gact_seeds'] if method=='GACT' else [0]
                for k in ks:
                    for seed in seeds: keys.add((ds,fold,s['id'],method,k,seed))
    return keys

def key(r): return (r['dataset'],str(r['fold_id']),r['scene_id'],r['method_id'],int(r['K']),int(r['seed']))

def validate(c,rows,run_dirs=None,partial=False):
    check_config(c);errors=[];seen=set();supports=defaultdict(set);full=defaultdict(dict)
    artifacts={};freezes={};path_hashes={};scene_lookup={(ds,s['id']):s for ds,d in c['datasets'].items() for s in d['scenes']}
    if run_dirs:
        for directory in run_dirs:
            try:
                f=read_json(Path(directory)/'freeze.json');f=load_freeze(c,f['dataset'],f['fold_id'],directory)
                token=(f['dataset'],f['fold_id'])
                if token in artifacts: raise ValueError('Duplicate run for a fold')
                masks=read_json(Path(directory)/'masks.json');paths=read_json(Path(directory)/'paths.json')
                for method,path in paths.items():
                    if sorted(path)!=list(range(136)): raise ValueError('Invalid edge permutation')
                for m in masks:
                    if len(m['edges'])!=m['K'] or len(set(m['edges']))!=m['K'] or any(not 0<=e<136 for e in m['edges']): raise ValueError('Invalid actual mask')
                    if m['mask_sha256']!=array_hash(np.array(sorted(m['edges']),np.int16)): raise ValueError('Invalid mask checksum')
                    if m['method'] in paths and m['edges']!=paths[m['method']][:m['K']]: raise ValueError('Non-prefix mask')
                artifacts[token]={(m['method'],m['K'],m['seed']):m for m in masks}
                freezes[token]=f
                path_hashes[token]={method:digest(path) for method,path in paths.items()}
                _,fit,_,test=split(c,*token)
                if f['fit_scene_ids']!=[s['id'] for s in fit] or f['held_out_scene_ids']!=[s['id'] for s in test]: raise ValueError('Training split mismatch')
                if f['paths_sha256']!=digest(paths) or f['masks_sha256']!=digest(masks): raise ValueError('Artifact digest mismatch')
            except Exception as exc: errors.append(f'{directory}: {exc}')
    expected=expected_keys(c)
    for i,r in enumerate(rows,2):
        try:
            k=key(r)
            if k in seen: raise ValueError('Duplicate row')
            seen.add(k)
            if k not in expected: raise ValueError('Unknown dataset/scene/fold/method/K/seed combination')
            if r['config_sha256']!=c['config_sha256'] or r['status']!='ok' or r['protocol_id']!=c['protocol_id']: raise ValueError('Config/status mismatch')
            n=int(r['valid_pixels']);bad=int(r['error_pixels'])
            if not 0<=bad<=n or n<=0: raise ValueError('Invalid counts')
            if r['dataset']!='KITTI':
                p=float(r['metric_bad3_pct']);e=float(r['metric_epe_px'])
                if not math.isfinite(p) or not math.isfinite(e) or e<0 or abs(p-100*bad/n)>1e-8: raise ValueError('Invalid Middlebury metrics/counts')
                s=scene_lookup[(r['dataset'],r['scene_id'])]
                if r['dataset']=='M1' and r['family_id']!=str(s['family']): raise ValueError('Family mapping mismatch')
            for col in ('mask_sha256','config_sha256','eval_support_sha256','prediction_sha256','training_manifest_sha256','freeze_sha256'):
                h=r[col]
                if len(h)!=64 or any(v not in '0123456789abcdef' for v in h): raise ValueError(f'Invalid {col}')
            supports[(k[0],k[2])].add((n,r['eval_support_sha256']))
            if k[3] in ('C_ruleM_full','Full136') and k[4]==136: full[(k[0],k[2])][k[3]]=r
            if run_dirs:
                f=freezes[(k[0],k[1])];m=artifacts[(k[0],k[1])][(k[3],k[4],k[5])]
                if r['mask_sha256']!=m['mask_sha256'] or r['training_manifest_sha256']!=f['training_manifest_sha256'] or r['freeze_sha256']!=f['freeze_sha256'] or r['run_id']!=f['identity']: raise ValueError('Row is not bound to frozen training artifacts')
                if r['path_sha256']!=path_hashes[(k[0],k[1])].get(k[3],''): raise ValueError('Path hash mismatch')
        except Exception as exc: errors.append(f'line {i}: {exc}')
    if seen-expected: errors.append(f'Unexpected rows: {len(seen-expected)}')
    if not partial and expected-seen: errors.append(f'Missing records: {len(expected-seen)}; first={sorted(expected-seen)[:3]}')
    for s,v in supports.items():
        if len(v)!=1: errors.append(f'Support varies across K/method/seed: {s}')
    for s,pair in full.items():
        if set(pair)=={'C_ruleM_full','Full136'} and pair['C_ruleM_full']['prediction_sha256']!=pair['Full136']['prediction_sha256']: errors.append(f'C136/Full136 prediction mismatch: {s}')
    return {'status':'FAIL' if errors else 'PARTIAL' if partial else 'ARTIFACT_PASS' if run_dirs else 'STRUCTURAL_PASS',
            'rows':len(rows),'expected_rows':len(expected),'errors':errors,
            'limitations':['Does not replace official evaluator comparison or independent source/data leakage review.',
                           'Saved prediction bytes are verified by evaluate resume; this CSV validation binds hashes to training artifacts but does not recompute every metric from predictions.']}

def aggregate(ds,rs):
    # Input already averaged over seeds per scene if stochastic.
    if ds=='KITTI': return 100*sum(float(r['error_pixels']) for r in rs)/sum(int(r['valid_pixels']) for r in rs)
    if ds=='M2': return float(np.mean([float(r['metric_bad3_pct']) for r in rs]))
    groups=defaultdict(list)
    for r in rs: groups[r['family_id']].append(float(r['metric_bad3_pct']))
    return float(np.mean([np.mean(v) for v in groups.values()]))

def seed_average(rows):
    groups=defaultdict(list)
    for r in rows: groups[(r['dataset'],r['scene_id'],r['method_id'],int(r['K']))].append(r)
    out=[]
    for _,rs in groups.items():
        r=dict(rs[0])
        for col in ('error_pixels','metric_bad3_pct','metric_epe_px'):
            if r[col]!='': r[col]=float(np.mean([float(x[col]) for x in rs]))
        out.append(r)
    return out

def summarize(c,rows,out,run_dirs):
    report=validate(c,rows,run_dirs)
    if report['status']!='ARTIFACT_PASS': raise ValueError(f'Results did not pass complete artifact validation: {report}')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rr=seed_average(rows);table4=[]
    table_rows=[]
    for ds in c['datasets']:
        for method in METHODS:
            ks=[136] if method=='Full136' else BUDGETS
            for k in ks:
                rs=[r for r in rr if r['dataset']==ds and r['method_id']==method and int(r['K'])==k]
                primary=aggregate(ds,rs)
                epe=''
                if ds!='KITTI':
                    transformed=[{**r,'metric_bad3_pct':r['metric_epe_px']} for r in rs];epe=aggregate(ds,transformed)
                table_rows.append({'dataset':ds,'method':method,'K':k,'primary_error_pct':primary,'epe_px':epe})
        cr=[r for r in rr if r['dataset']==ds and r['method_id']=='C_ruleM_full']
        curve={k:aggregate(ds,[r for r in cr if int(r['K'])==k]) for k in range(1,137)}
        fixed=min((*BUDGETS,136),key=lambda k:(curve[k],k));global_k=min(curve,key=lambda k:(curve[k],k))
        scenes=defaultdict(list)
        for r in cr: scenes[r['scene_id']].append(r)
        oracle_rows=[min(rs,key=lambda r:((100*float(r['error_pixels'])/int(r['valid_pixels'])) if ds=='KITTI' else float(r['metric_bad3_pct']),int(r['K']))) for rs in scenes.values()]
        oracle=aggregate(ds,oracle_rows)
        if not oracle<=curve[global_k]+1e-10 or not curve[global_k]<=curve[fixed]+1e-10: raise ValueError('Oracle/Global/Fixed invariant failed')
        table4.append({'dataset':ds,'fixed_K':fixed,'fixed_error_pct':curve[fixed],'global_K':global_k,
                       'global_error_pct':curve[global_k],'oracle_error_pct':oracle,'oracle_gap_pp':curve[global_k]-oracle})
        save_csv(out/f'{ds}_curve.csv',[{'K':k,'error_pct':v} for k,v in curve.items()])
    save_csv(out/'tables_1_3.csv',table_rows);save_csv(out/'table_4.csv',table4)
    write_json(out/'validation_report.json',report)
    # Machine-generated LaTeX panels, without hand-edited numbers.
    for ds in c['datasets']:
        tex=[]
        for field,label in [('primary_error_pct','D1-all' if ds=='KITTI' else 'bad3'),('epe_px','EPE')]:
            if ds=='KITTI' and field=='epe_px': continue
            tex += [f'% {ds} {label}',r'\begin{tabular}{lrrrrrrrr}',r'Method & 8 & 16 & 24 & 32 & 48 & 64 & 96 & 136 \\']
            for method in METHODS:
                vals={int(r['K']):r[field] for r in table_rows if r['dataset']==ds and r['method']==method}
                tex.append(method.replace('_',r'\_')+' & '+' & '.join(f'{vals[k]:.3f}' if k in vals else '--' for k in (*BUDGETS,136))+r' \\')
            tex += [r'\end{tabular}']
        (out/f'{ds}_table.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    tex=[r'\begin{tabular}{lrrrrrr}',r'Dataset & Fixed K & Fixed error & Global K & Global error & Oracle error & Gap \\']
    for r in table4: tex.append(f"{r['dataset']} & {r['fixed_K']} & {r['fixed_error_pct']:.3f} & {r['global_K']} & {r['global_error_pct']:.3f} & {r['oracle_error_pct']:.3f} & {r['oracle_gap_pp']:.3f}"+r' \\')
    tex.append(r'\end{tabular}');(out/'table_4.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    from .analysis_outputs import paired_statistics,figures
    save_csv(out/'paired_pointwise_intervals.csv',paired_statistics(rows))
    figures(rows,out,source_label='SYNTHETIC TEST FIXTURE - no experimental evidence' if c['protocol_id'].startswith('SYNTHETIC') else '')
    return table_rows,table4

def save_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

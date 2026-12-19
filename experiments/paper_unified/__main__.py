from __future__ import annotations
import argparse
import sys
from pathlib import Path
from .protocol import template,read_json,write_json,freeze,check_config
from .engine import train,evaluate,export_rows
from .results import validate,load_rows,summarize

def main():
    p=argparse.ArgumentParser(description='Paper v8 unified frozen-path experiments')
    sub=p.add_subparsers(dest='command',required=True)
    t=sub.add_parser('template');t.add_argument('--out',required=True)
    t=sub.add_parser('configure-local');t.add_argument('--project',default='.');t.add_argument('--out',required=True)
    t.add_argument('--kitti-root');t.add_argument('--folds-csv')
    t=sub.add_parser('preflight');t.add_argument('--config',required=True);t.add_argument('--dataset',choices=('M1','M2','KITTI'),required=True)
    t.add_argument('--scene',required=True);t.add_argument('--out',required=True)
    f=sub.add_parser('freeze');f.add_argument('--config',required=True);f.add_argument('--out',required=True)
    for cmd in ('train','evaluate','run','batch'):
        s=sub.add_parser(cmd);s.add_argument('--config',required=True);s.add_argument('--dataset',choices=('M1','M2','KITTI'),required=True)
        s.add_argument('--fold',required=cmd!='batch');s.add_argument('--out',required=True)
        if cmd!='train':
            s.add_argument('--smoke',action='store_true');s.add_argument('--scene-limit',type=int);s.add_argument('--tile-rows',type=int,default=24)
    e=sub.add_parser('export');e.add_argument('--runs',nargs='+',required=True);e.add_argument('--out',required=True);e.add_argument('--smoke',action='store_true')
    for cmd in ('validate','summarize'):
        s=sub.add_parser(cmd);s.add_argument('--config',required=True);s.add_argument('--input',required=True);s.add_argument('--out',required=True);s.add_argument('--runs',nargs='+',required=True)
        if cmd=='validate':s.add_argument('--partial',action='store_true')
    a=p.parse_args()
    if a.command=='configure-local':
        from .configure import local_config
        if Path(a.out).exists(): raise FileExistsError(a.out)
        write_json(a.out,local_config(a.project,a.kitti_root,a.folds_csv));return 0
    if a.command=='preflight':
        from .preflight import probe
        print(probe(read_json(a.config),a.dataset,a.scene,a.out));return 0
    if a.command=='template':
        if Path(a.out).exists(): raise FileExistsError(a.out)
        write_json(a.out,template());return 0
    if a.command=='freeze': freeze(read_json(a.config),a.out);return 0
    if a.command=='export': export_rows(a.runs,a.out,a.smoke);return 0
    c=read_json(a.config);check_config(c)
    if a.command=='batch':
        ds=a.dataset
        folds=['M1_all'] if ds=='M2' else sorted({str(s['family' if ds=='M1' else 'fold']) for s in c['datasets'][ds]['scenes']})
        for fold in folds:
            directory=Path(a.out)/ds/f'fold_{fold}'
            train(c,ds,fold,directory)
            evaluate(c,ds,fold,directory,a.smoke,a.tile_rows,a.scene_limit)
        return 0
    if a.command in ('train','run'):train(c,a.dataset,a.fold,a.out)
    if a.command in ('evaluate','run'):evaluate(c,a.dataset,a.fold,a.out,a.smoke,a.tile_rows,a.scene_limit)
    if a.command=='validate':
        r=validate(c,load_rows(a.input),a.runs,a.partial);write_json(a.out,r);print(r)
        return 1 if r['status']=='FAIL' else 0
    if a.command=='summarize':summarize(c,load_rows(a.input),a.out,a.runs)
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        import time
        import traceback
        # Preserve the original exception and completed checkpoints; no failed row
        # can enter a formal CSV through this path.
        if len(sys.argv)>1 and sys.argv[1] in ('train','evaluate','run','batch') and '--out' in sys.argv:
            folder=Path(sys.argv[sys.argv.index('--out')+1])/'run_logs'
            write_json(folder/f'failure_{time.time_ns()}.json',{'status':'failed','command':sys.argv[1:],
                       'exception':repr(exc),'traceback':traceback.format_exc()})
        raise

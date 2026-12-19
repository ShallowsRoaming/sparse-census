"""Aggregate complete per-scene CSV results under the paper's evaluation protocol."""
import argparse
from pathlib import Path

import pandas as pd


COUNTS = {'M1':15, 'M2':13, 'KITTI':200}


def summarize(data):
    data = data.rename(columns={'scene':'scene_id','family':'family_id'})
    if 'method' in data and 'method_id' not in data:
        data = data.rename(columns={'method':'method_id'})
    if 'configuration' in data and 'method_id' not in data:
        data = data.rename(columns={'configuration':'method_id'})
    if 'seed' not in data:
        data['seed'] = 0
    if 'backend' not in data:
        data['backend'] = 'WTA'
    keys = ['dataset','backend','method_id','K','seed']
    if 'candidate_set' in data:
        keys.insert(1,'candidate_set')
    if data.duplicated(keys+['scene_id']).any():
        raise ValueError('Duplicate scene rows. Select one complete run per split; do not mix pilots and formal runs.')
    rows = []
    for identity, group in data.groupby(keys,dropna=False):
        ds=identity[0]
        if len(group) != COUNTS[ds]:
            raise ValueError(f'Incomplete coverage for {identity}: {len(group)}/{COUNTS[ds]}')
        base=dict(zip(keys,identity))
        if ds=='KITTI':
            rows.append(dict(**base,metric='D1-all',score=100*group.error_pixels.sum()/group.valid_pixels.sum()))
        else:
            for metric,column in [('Bad3','metric_bad3_pct'),('EPE','metric_epe_px')]:
                values=group.groupby('family_id')[column].mean() if ds=='M1' else group[column]
                if ds=='M1' and len(values)!=12:
                    raise ValueError('M1 must contain all 12 scene families')
                rows.append(dict(**base,metric=metric,score=values.mean()))
    seed=pd.DataFrame(rows)
    summary=seed.groupby([k for k in keys if k!='seed']+['metric'],as_index=False,dropna=False).score.agg(['mean','std','count'])
    return seed,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',nargs='+',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    seed,summary=summarize(pd.concat([pd.read_csv(p,low_memory=False) for p in args.csv],ignore_index=True))
    args.out.mkdir(parents=True,exist_ok=True)
    seed.to_csv(args.out/'per_seed_dataset.csv',index=False)
    summary.to_csv(args.out/'dataset_summary.csv',index=False)
    print(f'Wrote {len(seed)} seed-level results and {len(summary)} summarized results.')


if __name__=='__main__':
    main()

"""Execute the complete baseline campaign after all three pilot scenes pass."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE/'runs'
OUT.mkdir(exist_ok=True)
WORKERS = int(sys.argv[1]) if len(sys.argv)>1 else 6
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           MKL_NUM_THREADS='1', MPLBACKEND='Agg')

def worker(part):
    with (OUT/f'worker_{part:02}.log').open('a', encoding='utf-8') as stream:
        subprocess.run([sys.executable,'-u',str(HERE/'run.py'),'--out',str(OUT),
                        '--parts',str(WORKERS),'--part',str(part)],
                       cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT, check=True)

if __name__=='__main__':
    for ds,scene in [('M1','Adirondack'),('M2','Backpack'),('KITTI','000000_10')]:
        r = json.loads((HERE/'pilot_checked'/ds/f'{scene}.json').read_text())
        assert len(r['rows']) == 2
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {pool.submit(worker,i):i for i in range(WORKERS)}
        for f in as_completed(jobs):
            f.result()
            print(f'Worker {jobs[f]} complete at {time.monotonic()-start:.1f}s', flush=True)
    subprocess.run([sys.executable,str(HERE/'summarize.py'),str(OUT)],cwd=ROOT,env=ENV,check=True)

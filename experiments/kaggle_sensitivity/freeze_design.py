import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = dict(n=512, shifts=[-4,-2,-1,1,2,4], weights=[1,.8,.5],
               bins=[[9,16],[17,32],[33,255]], reference=64, fixed_lambda=None)
rows = {'Default': DEFAULT}
def add(name, **change):
    assert len(change)==1
    rows[name] = dict(DEFAULT, **change)
for n in (128,256,1024,2048): add(f'N{n}', n=n)
add('L1', shifts=[-3,-2,-1,1,2,3])
add('L2', shifts=[-6,-3,-1,1,3,6])
add('W1', weights=[1,1,1])
add('W2', weights=[1,.5,.25])
for name,bins in {'F1':[[5,16],[17,32],[33,255]],'F2':[[13,16],[17,32],[33,255]],
                  'F3':[[9,12],[13,24],[25,255]],'F4':[[9,24],[25,48],[49,255]]}.items(): add(name,bins=bins)
for k in (16,32,48,96,136): add(f'R{k}',reference=k)
for i in range(11): add(f'Lambda_{i/10:.1f}',fixed_lambda=i/10)
assert len(rows)==29
(ROOT/'sensitivity_protocol.json').write_text(json.dumps(dict(configurations=rows,
    budgets=[8,16,24,32,48,64,96], bootstrap_seed=20261031, bootstrap_trials=10000,
    extension_seed_rule='SHA256(20261024|scene|OFAT-extension), first 15 hex digits'),indent=2))

"""Verify the RQ3 appendix from scored originals. Run from the project root with NumPy."""
import gzip
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import numpy as np

instances = {x['id']:x for x in map(json.loads,open('experiments/common_value_auctions/full/instances.jsonl'))}
root = Path('results/common_value_auctions/full_v1/models')
models = sorted(p.parent.parent.name for p in root.glob('*/scoring/scores.jsonl.gz'))
W = np.vstack([np.ones(200),np.random.default_rng(0).multinomial(200,np.ones(200)/200,size=1000)])
def summarize(v):
    return np.round([v[0],*np.percentile(v[1:],[2.5,97.5])],5)
def mean(x, i, weights=None):
    w=weights if weights is not None else np.ones(len(x))
    idx=x[:,0].astype(int)
    return (W@np.bincount(idx,weights=w*x[:,i],minlength=200))/(W@np.bincount(idx,weights=w,minlength=200))
records={}
for m in models:
    for r in map(json.loads,gzip.open(root/m/'scoring/scores.jsonl.gz')):
        g=instances[r['instance']]
        records[m,g['name'],g['index'],r['player']]=(r,g)
assert len(records)==26000
public=[]
for (m,c,k,p),(r,g) in records.items():
    if not c.endswith('public0'):continue
    t,h=records[m,c[:-1]+'1',k,p]
    assert g['value']==h['value'] and g['signals']==h['signals']
    if not all(a['parsed']['estimate']['valid'] for a in (r,t)):continue
    x,y=[a['scores']['estimate_agreement_exact'] for a in (r,t)]
    sd=[float(Fraction(a['posteriors'][p]['variance']))**.5 for a in (g,h)]
    public.append([k,models.index(m),x,y,y-x,*sd])
a=np.array(public)
for j,m in enumerate(models+['pooled']):
    z=a[a[:,1]==j] if j<len(models) else a
    print(m,len(z),z[:,2:].mean(0),summarize(mean(z,4)))
sales=[];count=Counter()
for k,m,n in product(range(200),models,models):
    (r,g),(t,_)=records[m,'information_uninformed',k,0],records[n,'information_uninformed',k,1]
    if not all(q['parsed']['estimate']['valid'] for q in (r,t)):continue
    u=g['signals'].index(None)
    estimates=[q['scores']['estimate_agreement_exact'] for q in (r,t)]
    count[np.sign(estimates[u]-estimates[1-u])]+=1
    bids=[q['parsed']['bid'] for q in (r,t)]
    if not all(q['valid'] for q in bids):continue
    b=[-1 if q['abstain'] else float(Fraction(q['value'])) for q in bids]
    if max(b)<0:continue
    v=float(g['value'])
    for j in range(2):
        if b[j]<max(b):continue
        sales.append([k,1/b.count(max(b)),np.sign(estimates[j]-estimates[1-j]),j==u,b[j]>v,v-b[j],b[j],v,float(g['signals'][1-u])<100])
print(count)
a=np.array(sales)
def report(z):
    return [z[:,1].sum(),*np.round(np.average(z[:,3:8],axis=0,weights=z[:,1]),5)]
print('all',report(a),'uninformed wins',report(a[a[:,3]==1]))
print('opp. signal below/above',*[report(a[a[:,8]==k])[1] for k in [1,0]])
for group in [None,0,1]:
    z=a if group is None else a[a[:,3]==group]
    rates=[]
    for order in [1,0,-1]:
        v=z[z[:,2]==order]
        print(group,order,report(v))
        rates.append(mean(v,4,v[:,1]))
    print('overpayment difference',summarize(rates[0]-rates[2]))

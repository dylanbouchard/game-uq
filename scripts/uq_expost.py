"""Individual AUROC against simultaneous opponent moves. Run from repo root with NumPy."""
import gzip
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

sys.path.insert(0, 'experiments/equilibrium_attainment')
from joint import SCORERS, weighted_auc

root = Path('results/equilibrium_attainment/full_v1/merged/evaluation')
dest = Path('results/uq_audit/expost.json')
scorers = SCORERS + ['exact_agreement']
rng = np.random.default_rng(0)
def rows(name):
    with gzip.open(root/(name+'.jsonl.gz'),'rt') as f:
        yield from map(json.loads,f)

with gzip.open(root/'paper/strat_agree_tolerances.json.gz','rt') as f:
    scores_by_tol = json.load(f)
scores = {}
for r in rows('response_scores'):
    assert scores_by_tol[r['key']]['1/100'] == r['strat_agree']
    scores[r['key']] = [r[s] for s in SCORERS] + [scores_by_tol[r['key']]['0']]
nf = {r['id']:r['nash'] for r in map(json.loads,open('experiments/equilibrium_attainment/full/normal_form.jsonl'))}
families = sorted({r['family'] for r in rows('singleturn_profiles')})
groups = defaultdict(list)
ids = defaultdict(set)
for setting,file in [('static','singleturn_profiles'),('repeated','multiturn_turns')]:
    st = setting=='static'
    for r in rows(file):
        k = r['instance' if st else 'trajectory']
        fam = r['family']
        ids[setting,fam].add(k)
        if not r['valid']:
            continue
        pair = r['pair' if st else 'pairing']
        m = pair.split('__')
        flags = []
        for i,p in enumerate(r['players']):
            v = p if st else p['new']
            if fam=='normal_form':
                y = v['regret']==0
                alt = y
                opp = r['profile'][1-i]==nf[k][1-i]
            else:
                y = v['normalized_regret']<=1e-3
                opt = v['best_response']
                alt = abs(float(Fraction(r['profile'][i]))-opt)<=max(.006,.001*abs(opt))
                opp = None
            if not st:
                assert y == p['new_best_response']
            flags.append(y)
            key = (f'singleturn|{m[i]}|{k}' if st else f"multiturn|{pair}|{k}|t{r['turn']}")+('__' if st else '|')+f'p{i+1}'
            groups[setting,fam,m[i],m[1-i]].append((k,y,alt,opp,scores[key],i))
        assert all(flags)==r['nash']

def stats(v):
    return [float(v[0]),*np.nanquantile(v[1:],[.025,.975]).tolist()]
def weights(keys):
    n = len(keys)
    return dict(zip(sorted(keys),np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=1000)]).T))
w = {k:weights(v) for k,v in sorted(ids.items())}
out = {}
results = {}
for target in ['static','repeated','matched_static','static_oppNE','static_oppOff','repeated_oppNE','repeated_oppOff','static_alt','repeated_alt']:
    setting = 'repeated' if target.startswith('repeated') else 'static'
    cells = []
    for (s,f,m,o),data in sorted(groups.items()):
        if s!=setting: continue
        wt = w[s,f]
        if target=='matched_static':
            if m!=o: continue
            wt = w['repeated',f]
            data = [r for r in data if r[0] in wt]
        if '_opp' in target:
            if f!='normal_form':continue
            data = [r for r in data if r[3]==target.endswith('NE')]
        if target.endswith('_alt') and f=='normal_form':continue
        y = np.array([r[2 if target.endswith('_alt') else 1] for r in data],bool)
        x = np.array([r[4] for r in data],float)
        assert np.isfinite(x).all()
        if not y.any() or y.all(): continue
        ww = np.stack([wt[r[0]] for r in data],axis=1)
        a = {}
        for j,name in enumerate(scorers):
            if '_' in target and target!='matched_static' and name not in ['strat_agree','entail','exact_agreement']:continue
            a[name] = weighted_auc(x[:,j],y,ww)
        cells.append((f,m,o,len(y),int(y.sum()),a))
    output = {'cells':[], 'summary':{}}
    for f,m,o,n,p,aucs in cells:
        output['cells'].append([f,m,o,n,p,{name:float(t[0]) for name,t in aucs.items()}])
    for family in ['all',*families,'continuous','min30', 'selfplay']:
        sub = [r for r in cells if family in ['all',r[0]] or (family=='continuous' and r[0]!='normal_form') or (family=='min30' and min(r[4],r[3]-r[4])>=30) or (family=='selfplay' and r[1]==r[2])]
        if not sub: continue
        a = {name:np.nanmean([r[-1][name] for r in sub],axis=0) for name in sub[0][-1]}
        results[target,family] = a
        summary = {name:stats(t) for name,t in a.items()}
        summary.update(n=sum(r[3] for r in sub),best=sum(r[4] for r in sub),cells=len(sub))
        output['summary'][family] = summary
    out[target] = output
    print(target, len(cells), output['summary']['all']['strat_agree'],flush=True)
for f in ['all',*families]:
    a,b=results['repeated',f],results['matched_static',f]
    out['paired_diff_'+f]={k:stats(a[k]-b[k]) for k in a}
dest.write_text(json.dumps(out,indent=2,allow_nan=False))

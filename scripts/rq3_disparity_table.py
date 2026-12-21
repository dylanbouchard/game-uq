"""Reproduce the RQ3 comparison from repository root with NumPy."""
import gzip
import json
import math
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, 'experiments/equilibrium_attainment')
from joint import ranking_scores, sp_disparity_rank, weighted_auc

games = {g['id']: g for g in map(json.loads, open('experiments/common_value_auctions/full/instances.jsonl'))}
models = sorted(Path('results/common_value_auctions/full_v1/models').glob('*/scoring'))
assert len(models) == 5
weights = np.vstack([np.ones(200), np.random.default_rng(0).multinomial(200, np.full(200,.005), 1000)])
tokens = 'sp lnsp mtp margin negent_mean negent_min'.split()
nli = 'nsets se_discrete se_p noncontra entail deg eigv ecc'.split()
names = ['SP','LNSP','MTP','Margin',r'NegEnt$_{\mathrm{mean}}$',r'NegEnt$_{\mathrm{min}}$',
         'NumSets','SE',r'SE$_p$','NonContra','Entail','Deg','EigV','Ecc','StratCons','P(True)','VerbConf']
conditions = ['information_asymmetric', 'information_uninformed']
data = {}

def read(path):
    with gzip.open(path) as f:
        for r in map(json.loads,f):
            if r['id'].startswith(tuple(conditions)):
                yield r

for m,root in enumerate(models):
    ent = {r['id']:r for r in read(root/'nli/nli_scores.jsonl.gz')}
    ref = {r['id']:r for r in read(root/'reflexive/reflexive_scores.jsonl.gz')}
    for r in read(root/'scores.jsonl.gz'):
        g = games[r['instance']]
        s = r['scores']
        row = ranking_scores({**ent[r['id']+'__estimate'],
                                 **{k: s['response_'+k] for k in tokens}})
        values = [row[k] for k in tokens + nli]
        values += [round(s['estimate_agreement_exact']*5)]
        values += [ref[r['id']][k] or 0. for k in ('ptrue','verbalized')]
        b = r['parsed']['bid']
        bid = None if not b['valid'] else -1 if b['abstain'] else Fraction(b['value'])
        data[g['name'],m,r['player'],g['index']] = (np.array(values),r['parsed']['estimate']['valid'],bid,g)

columns = []
for cond in conditions:
    aucs = []
    totals = np.zeros((len(names),2,3))
    count = 0
    for m,n in product(range(5),repeat=2):
        keep, labels, scores = [], [], []
        for k in range(200):
            x,v,b,g = data[cond,m,0,k]
            z,w,c,_ = data[cond,n,1,k]
            if not (v and w):
                continue
            delta = x-z
            delta[0] = sp_disparity_rank(x[0], z[0])
            assert np.isfinite(delta).all()
            keep.append(k)
            labels.append(g['epsilons'][0]=='10')
            scores.append(delta)
            if b is None or c is None or max(b,c)<0:
                continue
            for j,bid in enumerate([b,c]):
                if bid != max(b,c):
                    continue
                outcome = np.array([1,g['epsilons'][j]!='10',bid>Fraction(g['value'])])/(2 if b==c else 1)
                for a,sign in enumerate([1,-1]):
                    totals[sign*(1-2*j)*delta>0,a] += outcome
        count += len(keep)
        W = weights[:,keep]
        aucs.append([weighted_auc(s,labels,W) for s in np.array(scores).T])
    assert count == (4760 if cond==conditions[0] else 4838)
    print(cond,count,totals[14])
    cells = []
    for i,row in enumerate(np.mean(aucs,axis=0)):
        lo,hi = np.quantile(row[1:],[.025,.975])
        est = row[0]
        radius = math.ceil(round(100*max(est-lo,hi-est),9))/100
        if i>=14:
            print(names[i],est,lo,hi,radius)
        cell = f'{est:.2f} '+r'{\scriptsize$\pm$'+f'{radius:.2f}'+'}'
        rates = [f'{100*loss/mass:.1f}'+r'\%' if mass else '---' for mass,_,loss in totals[i]]
        cells.append([cell,*rates])
    columns.append(cells)

lines=[]
for i,name in enumerate(names):
    if i in [6,14,15]:
        lines.append(r'\midrule')
    lines.append(' & '.join([name,*columns[0][i],*columns[1][i]])+r' \\')
lines.append(r'\bottomrule')
target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('../latex/tables/rq3_comparison.tex')
target.write_text('\n'.join(lines)+'\n')

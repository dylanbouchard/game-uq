"""Check strict pure dominance in RQ1 with fixed type prior and counterfactual opponent policies."""
from itertools import product
from pathlib import Path
import json,gzip
import numpy as np
import rq1_paper_eval as q
def compositions(b,n):
    if n==1: yield (b,);return
    for i in range(b+1):
        for x in compositions(b-i,n-1):yield (i,)+x
alloc=list(compositions(10,5))
A=np.array(alloc,dtype=np.int16)
assert len(A)==1001
# Extreme allocations first for early elimination of candidate dominators.
order=np.argsort(-A.max(axis=1))
def blotto(p,a):
    v=np.array(p['battlefield_values'])
    candidates=A
    for j in order:
        b=A[j]
        win=np.sign(candidates-b)@v
        candidates=candidates[win>np.sign(A[a]-b)@v]
        if not len(candidates):return False
    return True

def auc(y,x):
    h=np.bincount(x[y],minlength=6)
    l=np.bincount(x[~y],minlength=6)
    return h@(l.cumsum()-.5*l)/(h.sum()*l.sum()) if h.sum()*l.sum() else float('nan')
games=['bayesian_normal_form','colonel_blotto','all_pay_auction','nonlinear_cournot','multi_product_pricing']
for g in games:
    data={r['id']:r for r in map(json.loads,open('experiments/individual_optimality/'+g+'.jsonl'))}
    answers={}
    for m,_ in q.MODELS:
        with gzip.open(q.RQ1/'nli_v1'/m/'nli_scores.jsonl.gz') as fp:
            for r in map(json.loads,fp):
                if r['game']==g:answers[m,r['id']]=[q.parse(s,g) for s in r['answers']]
    d=np.load('results/uq_audit/'+g+'.npz')
    rows=[];counts=np.zeros(5,int)
    for idx,k in enumerate(sorted(data)):
        p=data[k]['parameters']
        possible=True;strict=False
        if g==games[0]:
            M=np.array(p['own_payoffs_type_action_opponent_action'])
            w=np.array(p['type_weights'])
            pay=np.array([w@M[np.arange(3),:,policy] for policy in product(range(3),repeat=3)])
            D=(pay[:,:,None]>pay[:,None,:]).all(0)
            strict=(D.sum(1)==3).any()
            possible=D.any()
            typ=(M[:,:,None,:]>M[:,None,:,:]).all((0,3))
            counts+=[possible,strict,typ.any(),D.any(0).sum(),(typ.sum(1)==3).any()]
            assert not D[:,data[k]['optimal_action']].any()
        known={}
        for i,(m,_) in enumerate(q.MODELS):
            a,*refs=answers[m,k]
            if a is None:continue
            if g==games[0]:dom=D[:,a].any()
            elif g==games[1]:
                if a not in known:known[a]=blotto(p,alloc.index(a))
                dom=known[a]
            elif g==games[2]:dom=a[0]>p['own_value']
            elif g==games[3]:
                x=a[0]
                dom=p['demand_intercept']-p['marginal_cost']-2*p['linear_demand_coefficient']*x-3*p['quadratic_demand_coefficient']*x*x<0
            else:
                x,y=a;b,e=p['own_price_coefficients'];h,j=p['rival_price_coefficients'];c=p['cross_price_coefficient'];u,v=p['unit_costs'];l,r=p['demand_intercepts']
                gx=l-2*b*x+b*u+c*(2*y-v)
                gy=r-2*e*y+e*v+c*(2*x-u)
                dom=gx*j!=gy*h or gx>0
            rows.append((i,idx,int(d['y'][i,idx,0]),int(dom),sum(a==s for s in refs),int(possible),int(strict)))
    a=np.array(rows)
    print(g,counts if g==games[0] else "",'valid',len(a),'dom+correct',sum(a[:,2]*a[:,3]),flush=True)
    if g==games[0]:
        rng=np.random.default_rng(0)
        weights=np.vstack([np.ones(1000),rng.multinomial(1000,np.ones(1000)/1000,size=1000)])
        for mask in [(a[:,5]==1),(a[:,5]==1)&(a[:,2]==0)]:
            curves=[]
            for i in range(5):
                z=a[mask & (a[:,0]==i)]
                h,l=[np.stack([weights[:,z[(z[:,3]==pos)&(5-z[:,4]==j),1]].sum(1) for j in range(6)],axis=1) for pos in [1,0]]
                with np.errstate(invalid='ignore'):
                    curves.append((h*(l.cumsum(1)-l/2)).sum(1)/(h.sum(1)*l.sum(1)))
                print('cell',len(z),sum(z[:,3]))
            m=np.nanmean(curves,0)
            print('macro',m[0],np.quantile(m[1:],[.025,.975]),'missing',np.isnan(curves).sum())
    # Outside Bayesian games, screen all valid responses without filtering on availability.
    # All-pay checks only bids above value; Cournot and pricing assume nonnegative rival choices.
    # Pricing is a precision diagnostic only, using exact fractions even for rounded answers.
    for label,mask,t in [('available' if g==games[0] else 'all',a[:,5]==1,3),('wrong',(a[:,2]==0)&(a[:,5]==1),3),('strict',a[:,2]==1,6)]:
        b=a[mask]
        if not sum(b[:,t]):continue
        vals=[]
        for i in range(5):
            z=b[b[:,0]==i]
            vals.append(auc(z[:,t].astype(bool),5-z[:,4] if t==3 else z[:,4]))
        print(label,len(b),sum(b[:,t]),len(set(b[b[:,t]==1,1])),np.round(vals,3),np.nanmean(vals),flush=True)

"""Signed disparity AUROC, 1000 shared auction-cluster bootstrap draws. Uses fields.csv."""
from pathlib import Path
from itertools import product
import sys,csv,json
import numpy as np
sys.path.insert(0,'experiments/equilibrium_attainment')
from joint import sp_disparity_rank, weighted_auc
OUT=Path('results/uq_audit/rq3_tokens')
d=list(csv.DictReader(open(OUT/'fields.csv')))
models=sorted(set(r['m'] for r in d))
W=np.vstack([np.ones(200),np.random.default_rng(0).multinomial(200,np.ones(200)/200,size=1000)])
out={}
for cond in ['uninformed','asymmetric']:
 rows=sorted([r for r in d if r['c']==cond],key=lambda r:(r['m'],int(r['p']),int(r['k'])))
 Z={s:np.array([float(r[s] or 'nan') for r in rows]).reshape(5,2,200) for s in rows[0] if s not in ['m','c']}
 for key in Z:
    if key.endswith(('_lnsp', '_min')):
        Z[key] = np.exp(Z[key])
    # Negentropy differences have the same ranks before affine scaling.
 assert (Z['k']==np.arange(200)).all()
 y=Z['better'][0,0].astype(bool)
 assert np.all(Z['better'][:,0]==y) and np.all(Z['better'][:,1]==~y) and y.sum()==100
 good=(Z['e_valid']*Z['b_valid']).astype(bool)
 print(cond,'coverage',good.sum(),Z['e_valid'].sum(),Z['b_valid'].sum())
 for s in ['all_neg','e_neg','b_neg','e_n','b_n','e_copy','b_copy','e_prior','e_plain','b_plain']:
    print(s, [round(np.nanmean(Z[s][Z['better']==t]),5) for t in (1,0)])
 def compute(label,metrics,mask,boot=True,matching=None):
    for s in metrics:
        a=Z[s];res=[];pairs=[];count=0
        for i,j in product(range(5),repeat=2):
            delta=a[i,0]-a[j,1]
            if s.endswith('_sp'):
                delta = sp_disparity_rank(a[i,0], a[j,1])
            if 'agree' in s:delta=np.rint(5*delta)
            keep=mask[i,0]&mask[j,1]&np.isfinite(delta)
            if matching:keep&=Z[matching][i,0]==Z[matching][j,1]
            if min(sum(y&keep),sum(~y&keep))<1:continue
            count+=keep.sum()
            t=weighted_auc(delta[keep],y[keep],W[:1001 if boot else 1,keep])
            res.append(t);pairs.append([models[i],models[j],float(t[0]),int(keep.sum())])
        if not res:continue
        v=np.nanmean(res,axis=0)
        out[cond+'|'+label+'|'+s]=dict(n=int(count),auc=v[0],ci=np.quantile(v[1:],[.025,.975]).tolist() if boot else None,pairs=pairs)
        if s.endswith('neg') or s.endswith('agree') or s in ['all_lnsp','e_lnsp','b_lnsp','ptrue','verbalized']:
            print(label,s,count,round(v[0],3),np.round(np.quantile(v[1:],[.025,.975]),3) if boot else '',sum(t[0]<.5 for t in res),len(res),flush=True)
 compute('common',[p+'_'+s for p in ['all','e','b'] for s in ['neg','margin','lnsp','sp','min']]+['e_agree','b_agree','ptrue','verbalized'],good)
 for p in ['e','b']:
    valid=Z[p+'_valid'].astype(bool)
    compute(p+'valid',[p+'_agree',p+'_neg','all_neg',p+'_lnsp','all_lnsp','ptrue','verbalized'],valid)
    compute('same_token_count',[p+'_neg'],valid,False,p+'_n')
    compute('plain',[p+'_neg','all_neg'],valid&(Z[p+'_plain']==1),False)
 compute('controls',[p+'_neg' for p in ['efirst','bfirst','edigits','bdigits','estop','bstop','pre','words','first64']],good)
 compute('diagnostic',['nodigit_neg','onlydigit_neg','digit_share','all_n','e_prior','e_n','b_n','eafter_neg','bafter_neg','rest_neg'],good)
 compute('all',['all_neg','e_agree','b_agree','ptrue','verbalized'],np.ones_like(good))
target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT/'comparisons.json'
with target.open('w') as f:
    json.dump(out, f, indent=1)

"""Exploratory UQ associations beyond correctness. No writes to latex."""
from fractions import Fraction
from collections import defaultdict
import json,gzip
import numpy as np
import pandas as pd
from uq_audit_data import q,models,read,root,out,G,Path
from scipy.stats import rankdata
folder=out/'outcomes'
folder.mkdir(exist_ok=True)
def dominated(M):
    # Rows are own actions, columns are contingencies
    return (M[:,None,:]>M[None,:,:]).all(2).any(0)

def rq1():
    g='bayesian_normal_form'
    games={r['id']:r for r in read(Path('experiments/individual_optimality')/(g+'.jsonl'))}
    d=np.load(out/(g+'.npz'))
    rows=[]
    for j,m in enumerate(models):
        nl={r['id']:r for r in read(q.RQ1/'nli_v1'/m/'nli_scores.jsonl.gz') if r['game']==g}
        for i,k in enumerate(sorted(games)):
            r=games[k];p=r['parameters']
            P=np.array(p['own_payoffs_type_action_opponent_action'])
            M=P[np.arange(3),:,p['opponent_action_by_type']].T
            a=q.parse(nl[k]['answers'][0],g)
            opt=r['optimal_action']
            assert (a==opt)==d['y'][j,i,0]
            if a is None:continue
            robust=M==M.max(0)
            top=robust[opt].all()
            strict=top and (M[opt]>np.delete(M,opt,axis=0)).all()
            assert not dominated(M)[opt]
            rows.append(dict(k=i,m=m,agree=d['agr'][j,i,1:6].mean(),ent=d['ent'][j,i,0],tok=d['tok'][j,i,0],
                correct=a==opt,strict=strict,robust=top,chosen_robust=robust[a].all(),dom=dominated(M)[a],
                never=not robust[a].any(),dom_any=dominated(M).any(),maximin=M[a].min()==M.min(1).max(),
                modal=a==M[:,np.argmax(p['type_weights'])].argmax(),coverage=robust[a].mean(),
                full=(P.transpose(1,0,2).reshape(4,9).max(0)==P[:,opt,:].ravel()).all()))
    return pd.DataFrame(rows)
def rq2():
    games={r['id']:r for r in read(Path('experiments/equilibrium_attainment/full/normal_form.jsonl'))}
    info={}
    for k,r in games.items():
        P=np.array(r['parameters']['payoffs'])
        assert not any(G._has_dominant(P,i) for i in range(2))
        assert not G.iesds_solvable(P)
        feasible=P.reshape(2,-1).T
        pareto=~((feasible[:,None]>=feasible[None,:]).all(2)&(feasible[:,None]>feasible[None,:]).any(2)).any(0).reshape(4,4)
        eq=tuple(r['nash'])
        pure=[dominated(P[0]),dominated(P[1].T)]
        never=[~(M==M.max(0)).any(1) for M in [P[0],P[1].T]]
        info[k]=(P,pareto,eq,pure,never)
    print('inefficient equilibrium games',sum(not z[1][z[2]] for z in info.values()),'dominated available',sum(v.any() for z in info.values() for v in z[3]))
    scores={r['key']:r for r in read(root/'evaluation/response_scores.jsonl.gz') if r['family']=='normal_form'}
    profiles=[];actions=[]
    for t,fn in [('S','singleturn_profiles'),('R','multiturn_turns')]:
        ids=sorted({r['instance'] for r in scores.values() if r['setting']==('singleturn' if t=='S' else 'multiturn')})
        index={k:i for i,k in enumerate(ids)}
        for r in read(root/'evaluation'/(fn+'.jsonl.gz')):
            if r['family']!='normal_form' or not r['valid']:continue
            k=r.get('instance',r.get('trajectory'))
            pair=r.get('pair',r.get('pairing'))
            a=tuple(r['profile']);P,pareto,eq,pure,never=info[k]
            vals=[]
            assert r['nash']==(a==eq)
            for i,m in enumerate(pair.split('__')):
                key=f"singleturn|{m}|{k}__p{i+1}" if t=='S' else f"multiturn|{pair}|{k}|t{r['turn']}|p{i+1}"
                z=scores[key]
                v={name:z[c] for name,c in [('agree','strat_agree'),('ent','entail'),('tok','negent_mean')]}
                vals.append(list(v.values()))
                M=P[0] if i==0 else P[1].T
                if t=='R' or r['model1']==r['model2']:
                    actions.append(dict(setting=t,k=index[k],m=m,role=i,turn=r.get('turn',0),available=pure[i].any(),
                        dom=pure[i][a[i]],never=never[i][a[i]],eqmove=a[i]==eq[i],maximin=M[a[i]].min()==M.min(1).max(),
                        best=M[a[i],a[1-i]]==M[:,a[1-i]].max(),**v))
            pay=P[:,a[0],a[1]]
            profiles.append(dict(setting=t,k=index[k],m=pair,turn=r.get('turn',0),selfplay=pair.split('__')[0]==pair.split('__')[1],
                efficient=pareto[a],aligned=pareto[eq],nash=r['nash'],dom=pure[0][a[0]] or pure[1][a[1]],
                both_gain=(pay>P[:,eq[0],eq[1]]).all(),welfare=pay.sum()==P.sum(0).max(),
                **dict(zip(['agree','ent','tok'],np.mean(vals,0)))))
    return pd.DataFrame(actions),pd.DataFrame(profiles)

def rq3():
    data={r['id']:r for r in read(Path('experiments/common_value_auctions/full/instances.jsonl'))}
    rows=[]
    for m in models:
        path=Path('results/common_value_auctions/full_v1/models')/m/'scoring'
        nl={r['id']:r['entail'] for r in read(path/'nli/nli_scores.jsonl.gz')}
        rf={r['id']:r for r in read(path/'reflexive/reflexive_scores.jsonl.gz')}  # no usable reply scores 0
        for r in read(path/'scores.jsonl.gz'):
            g=data[r['instance']]; i=r['player'];s=r['scores']
            b=r['parsed']['bid'];e=r['parsed']['estimate']
            rows.append(dict(k=g['index'],m=m,c=g['name'],role=i,n=g['bidders'],v=float(g['value']),
                var=float(Fraction(g['posteriors'][i]['variance'])),mu=float(Fraction(g['posteriors'][i]['mean'])),
                bid=-1 if b['abstain'] else float(Fraction(b['value'])) if b['valid'] else np.nan,est=e['valid'],
                agree=s['estimate_agreement_exact'],ent=nl[r['id']+'__estimate'],tok=s['response_negent_mean'],
                bagree=s['bid_agreement_exact'],bent=nl[r['id']+'__bid'],
                ptrue=rf[r['id']]['ptrue'] or 0.0,verbalized=rf[r['id']]['verbalized'] or 0.0))
    d=pd.DataFrame(rows)
    assert len(d)==26000
    return d
def inspect(d,cols,group):
    print(d.groupby(group)[cols].mean().round(3).to_string(),d.groupby(group).size().to_dict())
if __name__=='__main__':
    b=rq1();a,p=rq2();u=rq3()
    for name,x in [('bayes',b),('moves',a),('pairs',p),('auction',u)]:x.to_csv(folder/(name+'.csv'),index=False)
    cols=['agree','ent','tok']
    print('bayes',b.groupby('k').first()[['strict','robust','full']].sum())
    inspect(b,cols+['correct'],['robust'])
    inspect(b[b.correct],cols,['robust'])
    inspect(b[~b.correct],cols,['dom'])
    inspect(a[a.available],cols,['setting','dom'])
    inspect(a[a.available&~a.eqmove],cols,['setting','dom'])
    inspect(a,cols,['setting','never'])
    inspect(p,cols+['efficient','both_gain','welfare'],['setting','aligned','nash'])
    inspect(p[~p.nash],cols,['setting','efficient'])
    inspect(p,cols,['setting','efficient'])

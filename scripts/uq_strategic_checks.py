"""Paired and selective analysis. Reproduce after uq_strategic_outcomes.py."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path('results/uq_audit/outcomes')
b,a,p,u=[pd.read_csv(root/(name+'.csv')) for name in ['bayes','moves','pairs','auction']]
rng=np.random.default_rng(9423)
draws={n:np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=1500)]) for n in [200,300,500,1000]}
records=[]
def save(t,label,stat,z):
    ci=np.nanquantile(z[1:],[.025,.975])
    records.append(dict(test=label,metric=stat,rows=len(t),clusters=t.k.nunique(),estimate=z[0],low=ci[0],high=ci[1]))
def avg(t,y,n,wt=None):
    weights=draws[n]
    x=np.asarray(t[y] if isinstance(y,str) else y,float)
    ok=np.isfinite(x)
    mass=np.ones(len(t)) if wt is None else np.asarray(wt,float)
    num=np.bincount(t.k[ok],weights=(x*mass)[ok],minlength=n)
    den=np.bincount(t.k[ok],weights=mass[ok],minlength=n)
    with np.errstate(invalid='ignore'):
        return (weights@num)/(weights@den)
def select(t,label,targets,n,group,score='agree'):
    # compare the two halves within each group, splitting ties
    t=t.copy()
    g=t.groupby(group)[score]
    lo=g.rank(method='min',ascending=False)-1
    hi=g.rank(method='max',ascending=False)
    upper=np.clip((g.transform('size')/2-lo)/(hi-lo),0,1)
    for y in targets:
        h=avg(t,y,n,upper);l=avg(t,y,n,1-upper)
        for name,x in [('high',h),('low',l),('gap',h-l)]:
            save(t,label,score+'_'+y+'_'+name,x)
def scoregap(t,label,y,n,by):
    # Equal weight per matched stratum, including only strata with both outcomes.
    d=t.groupby(by+[y]).agree.mean().unstack().dropna()
    if len(d) and d.shape[1]==2:
        v=d.reset_index()
        save(v,label,'within_agree',avg(v,v[True]-v[False],n))
def contrast(t,label,y,n):
    for score in ['agree','ent','tok']:
        save(t,label,score+'_difference',avg(t[t[y]],score,n)-avg(t[~t[y]],score,n))
def game():
    import json
    games=[json.loads(x) for x in open('experiments/equilibrium_attainment/full/normal_form.jsonl')]
    games.sort(key=lambda v:v['id'])
    def efficient_lottery(P):
        # A point is efficient for lotteries iff it maximizes some strictly positive weighted payoff sum.
        X=P.reshape(2,-1).T
        ans=[]
        for x in X:
            dx,dy=(X-x).T
            if np.any((dx==0)&(dy>0)):
                ans.append(False)
                continue
            lower=max([0]+list(-dy[dx<0]/dx[dx<0]))
            upper=min([np.inf]+list(-dy[dx>0]/dx[dx>0]))
            ans.append(upper>0 and lower<=upper)
        return np.array(ans).reshape(4,4)
    import gzip
    lookup={r['id']:r for r in games}
    limits={k:efficient_lottery(np.array(r['parameters']['payoffs'])) for k,r in lookup.items()}
    for s,n in [('S',500),('R',300)]:
        v=p[p.setting==s].copy()
        print(s,'conflict',v[~v.aligned].k.nunique())
        ids=np.load(root.parent/(('singleturn' if s=='S' else 'multiturn')+'_normal_form.npz'))['ids']
        lookup={r['id']:r for r in games}
        strong=[]
        for k in ids:
            r=lookup[k]
            M=np.array(r['parameters']['payoffs'])
            strong.append((M>M[:,r['nash'][0],r['nash'][1],None,None]).all(0).any())
        v['strong']=np.array(strong)[v.k]
        fn='singleturn_profiles' if s=='S' else 'multiturn_turns'
        rows=[r for r in map(json.loads,gzip.open('results/equilibrium_attainment/full_v1/merged/evaluation/'+fn+'.jsonl.gz')) if r['family']=='normal_form' and r['valid']]
        assert all(k==r.get('instance',r.get('trajectory')) for k,r in zip(ids[v.k],rows))
        v['lottery']=[limits[r.get('instance',r.get('trajectory'))][tuple(r['profile'])] for r in rows]
        v['eq_lottery']=[limits[k][tuple(lookup[k]['nash'])] for k in ids[v.k]]
        assert (~v.lottery|v.efficient).all() and (~v.eq_lottery|v.aligned).all()
        select(v[~v.eq_lottery],s+'LotteryConflict',['lottery'],n,['m','turn'])
        select(v[v.eq_lottery],s+'LotteryAligned',['lottery'],n,['m','turn'])
        group=['m','turn']
        select(v[v.strong],s+'StrictConflict',['efficient','nash','both_gain'],n,group)
        for pair,t in v[~v.aligned].groupby('m'):
            select(t,s+'Conflict'+pair,['efficient'],n,group)
        if s=='S':
            for name,t in [('high',v[v.agree>=.8]),('low',v[v.agree<.8])]:
                for col in ['efficient','nash','both_gain']:
                    z=t[~t.aligned]
                    save(z,name+'Conflict',col,avg(z,col,n))
        for name,t in [('all',v),('aligned',v[v.aligned]),('conflict',v[~v.aligned]),('offNE',v[~v.nash]),('conflictOff',v[~v.aligned&~v.nash]),('selfConflict',v[~v.aligned&v.selfplay])]:
            for score in ['agree','ent','tok']:
                select(t,s+name,['nash','efficient','both_gain','welfare'],n,group,score)
            scoregap(t,s+name,'efficient',n,['k']+(['m'] if s=='R' else []))
        select(v[v.nash],s+'NashOnly',['efficient'],n,group)
        contrast(v[v.nash],s+'NashOnly','aligned',n)
        t=v[~v.aligned&(v.nash|v.both_gain)]
        contrast(t,s+'NashVsGain','nash',n)
        scoregap(t,s+'NashVsGain','nash',n,['k']+(['m'] if s=='R' else []))
        z=a[(a.setting==s)]
        for suffix,d in [('available',z[z.available]),('wrong',z[z.available&~z.eqmove]),('notBR',z[z.available&~z.best]),('offEq',z[~z.eqmove])]:
            for sc in ['agree','ent','tok']:
                select(d,s+suffix,['dom','never','maximin'],n,['m','role','turn'],sc)
            scoregap(d,s+suffix,'dom',n,['k','role']+(['m'] if s=='R' else []))
        if s=='R':
            # Next turn conditional on the current non-equilibrium status.
            cur=v.merge(v.assign(turn=v.turn-1),on=['m','turn','k'],suffixes=('','_next'))
            for nm,t in [('out',cur[~cur.nash]),('in',cur[cur.nash])]:
                select(t,'future'+nm,['efficient_next','nash_next','dom_next'],300,['m','turn'])
    for name,t in [('B',b),('Bcorrect',b[b.correct]),('Bwrong',b[~b.correct&b.dom_any])]:
        for sc in ['agree','ent','tok']:
            select(t,name,['dom','strict','robust','chosen_robust','maximin','never'],1000,['m'],sc)
        contrast(t,name,'robust',1000)
        scoregap(t,name,'dom',1000,['k'])
def auctions():
    i=u[u.c.str.startswith('information')].copy()
    for c,t in i.groupby('c'):
        label=c.replace('information_','')
        x,y=[g.sort_values(['m','k']).reset_index(drop=True) for _,g in t.groupby('role')]
        assert (x.k==y.k).all() and (x.m==y.m).all()
        ok=(abs(y['var']-x['var'])>1e-8)
        for col in ['agree','tok','ent','bagree','bent']:
            val=.5+.5*np.sign((x[col]-y[col])*(y['var']-x['var']))
            for suffix,mask in [('',ok),('Valid',ok&x.est&y.est),('Phi',ok&(x.m=='phi_4'))]:
                save(x[mask],label+suffix,col,avg(x[mask],val[mask],200))
        if label=='symmetric':continue
        keep=ok&x.bid.notna()&y.bid.notna()&(np.maximum(x.bid,y.bid)>=0)
        rows=pd.concat([x[keep].assign(other=y.bid,better=x['var']<y['var']),y[keep].assign(other=x.bid,better=y['var']<x['var'])])
        rows['win']=.5+.5*np.sign(rows.bid-rows.other)
        rows['loss']=rows.bid>rows.v
        rows['profit']=rows.v-rows.bid
        rows['shortfall']=rows.mu-rows.v
        for col,mask in [('validBoth',rows.groupby(['k','m']).est.transform('min').astype(bool)),('informed',rows.better),('worse',~rows.better)]+[(model,rows.m==model) for model in rows.m.unique()]:
            rel=2*rows.agree-rows.groupby(['k','m']).agree.transform('sum')
            z=rows[mask&(rows.win>0)]
            high=rows[mask&(rows.win>0)&(rel>0)]
            low=rows[mask&(rows.win>0)&(rel<0)]
            tag=label+'_'+col
            for outcome in ['shortfall','loss','profit']:
                save(z,tag,outcome,avg(high,outcome,200,high.win)-avg(low,outcome,200,low.win))
            print(tag,'counts high low',len(high),len(low))
        for score in ['agree','tok','ent','bagree']:
            rel=2*rows[score]-rows.groupby(['k','m'])[score].transform('sum')
            for group,mask in [('higher',rel>0),('lower',rel<0),('tie',rel==0)]:
                t=rows[mask&(rows.win>0)]
                if len(t)==0:continue
                tag=label+'_'+score+'_'+group
                for col in ['better','loss','shortfall','profit']:
                    save(t,tag,col,avg(t,col,200,t.win))
            for phi,mask in [('all',rows.win>0),('phi',(rows.win>0)&(rows.m=='phi_4'))]:
                high=rows[mask&(rel>0)]
                low=rows[mask&(rel<0)]
                for col in ['better','loss','shortfall','profit']:
                    save(rows[mask],label+'_'+score+'_'+phi+'diff',col,avg(high,col,200,high.win)-avg(low,col,200,low.win))
        for better,t in rows.groupby('better'):
            tag=label+('better' if better else 'worse')
            save(t,tag,'wins',avg(t,'win',200))
            for target in ['loss','profit','shortfall']:
                save(t,tag,target,avg(t,target,200,t.win))
    z=u[u.c.str.startswith('adverse')].copy()
    k=['m','c','k']
    g=z.groupby(k).bid
    w=z[(g.transform('count')==z.n)&(z.bid==g.transform('max'))&(z.bid>=0)].groupby(k,as_index=False).mean(numeric_only=True)
    w['shortfall']=w.mu-w.v
    w['loss']=w.bid>w.v
    w['profit']=w.v-w.bid
    w['margin']=w.bid-w.mu
    for score in ['agree','ent','tok','bagree','bent']:
        select(w,'sales',['shortfall','loss','profit','margin'],200,['m','c'],score)
    for name,t in w.groupby('m'):
        select(t,'est_'+name,['shortfall','loss'],200,['m','c'],'agree')
    for m,t in w.groupby('m'):
        select(t,'sales_'+m,['shortfall','loss','profit','margin'],200,['m','c'],'bagree')
if __name__=='__main__':
    game()
    auctions()
    pd.DataFrame(records).to_csv(root/'contrasts.csv',index=False)

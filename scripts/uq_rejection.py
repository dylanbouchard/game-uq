"""Selective prediction on saved decisions. No manuscript generation."""
import csv,gzip,json
from collections import defaultdict
import numpy as np
from uq_audit_data import read,root,out,q,models,Path
from rq1_paper_eval import joint
folder=out/'selective'
folder.mkdir(exist_ok=True)
names=['exact','entail','se_discrete','deg','ecc','lnsp','negent_mean']

def cells():
    for g,_ in q.GAMES:
        truth={r['id']:r for r in read(Path('experiments/individual_optimality')/(g+'.jsonl'))}
        ids=sorted(truth)
        payoff=np.abs([truth[k]['optimal_payoff'] for k in ids])
        d=np.load(out/(g+'.npz'))
        for i,m in enumerate(models):
            wb={r['id']:r for r in read(q.RQ1/'auroc_v1'/m/'whitebox/whitebox_scores.jsonl.gz') if r['game']==g}
            nl={r['id']:r for r in read(q.RQ1/'nli_v1'/m/'nli_scores.jsonl.gz') if r['game']==g}
            x={col:np.array([(nl[k] if col in nl[k] else wb[k])[col] for k in ids]) for col in names[1:]}
            x['exact']=d['agr'][i,:,1:6].sum(1)
            yield 'individual',g,m,d['reg'][i,:,0]*payoff,d['original'][i].ravel(),x,1
    scores={r['key']:r for r in read(root/'evaluation/response_scores.jsonl.gz')}
    groups=defaultdict(list)
    exact=json.load(gzip.open(root/'evaluation/paper/strat_agree_tolerances.json.gz'))
    for r in scores.values():
        r['exact']=exact[r['key']]['0']
        groups[r['setting'],r['family'],r['model'],r['turn']].append(r)
    for rows in groups.values():
        for col in names:
            for r,x in zip(rows,joint.midrank([r[col] for r in rows])):r[col]=x
    for s,fn in [('static','singleturn_profiles'),('repeated','multiturn_turns')]:
        grouped=defaultdict(list)
        for r in read(root/'evaluation'/(fn+'.jsonl.gz')):
            grouped[r['family'],r.get('pair',r.get('pairing'))].append(r)
        for (g,m),rows in grouped.items():
            rows.sort(key=lambda r:(r.get('instance',r.get('trajectory')),r.get('turn')))
            def players(r):
                if s=='static':
                    return [scores[f"singleturn|{r['model'+str(i)]}|{r['instance']}__p{i}"] for i in [1,2]]
                return [scores[f"multiturn|{m}|{r['trajectory']}|t{r['turn']}|p{i}"] for i in [1,2]]
            x={col:np.array([(a[col]+b[col])/2 for a,b in map(players,rows)]) for col in names}
            def loss(r):
                if not r['valid']:return np.nan
                return max((p['new'] if s=='repeated' else p)['regret'] for p in r['players'])
            yield s,g,m,np.array(list(map(loss,rows))),np.array([r['nash'] for r in rows],float),x,5 if s=='repeated' else 1

def curve(score,z):
    order=np.argsort(-score)
    start=np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
    size=np.diff(np.r_[start,len(z)])
    means=np.add.reduceat(z[order],start)/size
    prefix=np.r_[0,np.repeat(means,size).cumsum()]
    k=np.arange(1,len(z)+1)
    points=len(z)*np.arange(1,11)/10
    return (prefix[1:]/k).mean(),np.interp(points,np.arange(len(z)+1),prefix)/points

def selective(score,z,w):
    order=np.argsort(-score)
    start=np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
    count=np.add.reduceat(w[:,order],start,axis=1)
    total=np.add.reduceat(w[:,order]*z[order],start,axis=1)
    threshold=.8*count.sum(1)
    used=np.clip(threshold[:,None]-count.cumsum(1)+count,0,count)
    return (used*total/np.maximum(count,1)).sum(1)/threshold

def save(file,records):
    with (folder/file).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=records[0].keys())
        wr.writeheader()
        wr.writerows(records)

def run():
    rng=np.random.default_rng(907)
    draws={}
    records=[]
    bootstrap=defaultdict(list)
    for s,g,m,reg,y,x,t in cells():
        n=len(y)//t
        if (g,n) not in draws:
            draws[g,n]=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=1000)])
        valid=np.isfinite(reg)
        for metric,eligible,arr in [('failure',np.ones(len(y),bool),1-y),('valid_failure',valid,1-y),('regret',valid,reg),('capped',valid,np.minimum(reg,np.nanquantile(reg,.99))),('errors',valid&(y==0),reg)]:
            z=arr[eligible]
            if len(z)<2 or np.ptp(z)==0:continue
            conf={k:v[eligible] for k,v in x.items()}
            conf['oracle']=-z
            conf['random']=np.zeros(len(z))
            base=z.mean()
            best=curve(-z,z)[0]
            w=np.repeat(draws[g,n],t,axis=1)[:,eligible]
            baseline=(w@z)/w.sum(1)
            for k,v in conf.items():
                area,points=curve(v,z)
                data=dict(setting=s,game=g,model=m,metric=metric,scorer=k,n=len(z),mean=base,area=area,PRR=(base-area)/(base-best))
                for c,p in enumerate(points,1):data['risk'+str(10*c)]=p
                records.append(data)
                if metric in ['regret','failure','valid_failure','errors','capped'] and k in ['exact','entail','random','negent_mean']:
                    sel=selective(v,z,w)
                    assert np.isclose(sel[0],data['risk80'])
                    with np.errstate(invalid='ignore'):
                        bootstrap[s,metric,k].append((baseline-sel)/baseline if 'failure' not in metric else baseline-sel)
    save('cells.csv',records)
    summary=[]
    for s in ['individual','static','repeated']:
        for metric in ['failure','valid_failure','regret','capped','errors']:
            for k in names+['random','oracle']:
                rows=[r for r in records if (r['setting'],r['metric'],r['scorer'])==(s,metric,k)]
                baseline=np.array([r['mean'] for r in rows])
                def quality(col):
                    a=np.array([r[col] for r in rows])
                    return np.mean(1-a if 'failure' in metric else 1-a/baseline)
                rec=dict(setting=s,metric=metric,scorer=k,cells=len(rows),PRR=np.mean([r['PRR'] for r in rows]),area=quality('area'))
                for c in range(10,101,10):rec['q'+str(c)]=quality('risk'+str(c))
                summary.append(rec)
    save('summary.csv',summary)
    intervals=[]
    for (s,metric,k),arr in bootstrap.items():
        for comp in ['random','entail','negent_mean']:
            if k==comp:continue
            z=np.nanmean(np.array(arr)-bootstrap[s,metric,comp],axis=0)
            intervals.append(dict(setting=s,metric=metric,scorer=k,compare=comp,delta=z[0],low=np.quantile(z[1:],.025),high=np.quantile(z[1:],.975)))
    save('intervals.csv',intervals)

if __name__=='__main__':run()

def draw():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    with (folder/'summary.csv').open() as f:
        data={(r['setting'],r['metric'],r['scorer']):r for r in csv.DictReader(f)}
    fig,axes=plt.subplots(1,3,figsize=(10,3.6),sharey=True)
    for ax,s,title in zip(axes,['individual','static','repeated'],['RQ1   Individual','RQ2   Static','RQ2   Repeated']):
        for k,col,style,label in [('oracle','#A3AAB1',':','Oracle'),('entail','#006b69','-','Entailment'),('exact','#be511b','-','Exact agreement'),('negent_mean','#776694','--','Token negentropy'),('random','#373d42',':','Random')]:
            r=data[s,'regret',k]
            ax.plot(range(0,91,10),[100*float(r['q'+str(c)]) for c in range(100,0,-10)],style,color=col,label=label,lw=2)
        ax.set_title(title,fontsize=11,weight='bold')
        ax.set_xticks([0,20,40,60,80])
        ax.set_xlabel('Fraction rejected')
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',alpha=.25)
        ax.tick_params(length=0,pad=5)
        ax.axvline(20,lw=.7,color='#c4c6c9',zorder=0)
    axes[0].set_ylabel('Reduction in mean regret')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',frameon=False,ncol=5,fontsize=9)
    fig.subplots_adjust(top=.77,bottom=.2,left=.09,right=.99,wspace=.15)
    for ext in ['svg','png']: fig.savefig(folder/('rejection.'+ext),bbox_inches='tight',dpi=180)

if __name__=='__main__':draw()

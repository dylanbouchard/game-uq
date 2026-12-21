"""From the repository root: uv run --with matplotlib python scripts/rq3_main_figure.py"""
import csv,json
from itertools import product
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path('results/uq_audit/rq3_main')
out.mkdir(exist_ok=True,parents=True)
instances={x['index']:x for x in map(json.loads,open('experiments/common_value_auctions/full/instances.jsonl')) if x['name']=='information_uninformed'}
drivers={}
for r in csv.DictReader(open('results/uq_audit/outcomes/auction.csv')):
    if r['c']!='information_uninformed' or r['est']!='True' or not r['bid']:continue
    drivers.setdefault((int(r['k']),int(r['role'])),[]).append((float(r['bid']),float(r['agree'])))
# Group relative confidence in observable categories, retaining tied rates and tied bids.
a=np.zeros((200,3,3))
for k,t in instances.items():
    for bids in product(drivers[k,0],drivers[k,1]):
        b=max(x[0] for x in bids)
        if b<0: continue
        winners=[j for j,x in enumerate(bids) if x[0]==b]
        for j in winners:
            gap=bids[j][1]-bids[1-j][1]
            a[k,1-int(np.sign(gap))]+=np.array([1,t['signals'][j] is None,b>float(t['value'])])/len(winners)
assert a[:,:,0].sum()==4739
w=np.vstack([np.ones(200),np.random.default_rng(0).multinomial(200,np.full(200,.005),1000)])
mass=np.einsum('bk,kij->bij',w,a)
pct=100*mass[:,:,1:]/mass[:,:,:1]
lo,hi=np.percentile(pct[1:],[2.5,97.5],axis=0)
labels=['Higher','Equal','Lower']
series=['Uninformed winner','Winner overpaid']
with open(out/'winner_outcomes.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['winner_confidence','outcome','weighted_sales','percent','lower95','upper95'])
    for i,j in product(range(3),range(2)):
        writer.writerow([labels[i],series[j],mass[0,i,0],pct[0,i,j],lo[i,j],hi[i,j]])
print(pct[0],lo,hi)
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8,'text.color':'#172332','axes.labelcolor':'#172332','xtick.color':'#394858','ytick.color':'#172332'})
fig,ax=plt.subplots(figsize=(3.32,2.10))
fig.subplots_adjust(left=.192,right=.932,top=.735,bottom=.177)
colors=['#17638a','#ae4818']
for y in [.5,1.5]:ax.axhline(y,color='#dee3e6',lw=.65)
ax.set(xlim=(0,100),ylim=(-.49,2.49))
ax.set_xticks(range(0,101,25),[f'{v}%' for v in range(0,101,25)])
ax.set_yticks([2,1,0],labels)
ax.tick_params(length=0,pad=3,labelsize=7.7)
ax.grid(axis='x',color='#d7dde2',linewidth=.5,linestyle=(0,(2,2)))
ax.spines[:].set_visible(False)
handles=[]
for j,(name,col,mark) in enumerate(zip(series,colors,['o','s'])):
    handles.append(Line2D([],[],ls='none',color=col,marker=mark,ms=4.4,label=name))
    for i in range(3):
        y=2-i+(.191 if j==0 else -.191)
        x=pct[0,i,j]
        ax.errorbar(x,y,xerr=[[x-lo[i,j]],[hi[i,j]-x]],fmt=mark,color=col,ms=4.4,mew=.8,lw=1.1,capsize=2.1,zorder=4)
        left=x>=60
        ax.annotate(f'{x:.1f}',xy=(lo[i,j] if left else hi[i,j],y),xytext=(-4 if left else 4,0),textcoords='offset points',ha='right' if left else 'left',va='center',fontsize=7.7,color=col,bbox=dict(facecolor='white',edgecolor='none',pad=.12))
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,handletextpad=.3,handlelength=1,columnspacing=1.1,fontsize=7.6)
fig.text(.5,.781,"Winner’s confidence relative to the other bidder",ha="center",fontsize=7.7)
fig.text(.5,.02,"Share of sales within each group",ha='center',fontsize=7.7)
for ext in ('pdf','png'):fig.savefig(out/('winner_outcomes.'+ext),dpi=300)

"""Forest plot of game-theoretic outcome contrasts."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
folder=Path('results/uq_audit/outcomes')
with (folder/'contrasts.csv').open() as f:
    d={(r['test'],r['metric']):[100*float(r[k]) for k in ('estimate','low','high')] for r in csv.DictReader(f)}
fig,axes=plt.subplots(1,2,figsize=(10.2,3.5),gridspec_kw={'width_ratios':[1,1.18]})
for ax,title,labels,keys,metric,bounds in [
    (axes[0],'A   Strictly dominated action',['Bayesian','Static','Repeated'],['Bwrong','SnotBR','RnotBR'],'agree_dom_gap',(-20,7)),
    (axes[1],'B   Pareto-efficient profile',['All games','Efficient Nash','Inefficient Nash','Nash profiles only','Off-equilibrium only'],['all','aligned','conflict','NashOnly','offNE'],'agree_efficient_gap',(-25,53))]:
    ax.axvline(0,color='#85898b',lw=1,ls='--')
    for i,key in enumerate(keys):
        for j,(s,c) in enumerate([('S','#0A637F'),('R','#B64B18')]):
            if ax==axes[0] and j: continue
            pt,l,h=d[key if ax==axes[0] else s+key,metric]
            y=i if ax==axes[0] else i+(j-.5)*.32
            ax.errorbar(pt,y,xerr=[[pt-l],[h-pt]],color='#53437A' if ax==axes[0] else c,fmt=['o','s'][j],ms=5,capsize=3,lw=1.6,label=['Static','Repeated'][j] if not i else None)
            if ax==axes[0]: ax.text(h+.7,y,f'{pt:+.1f}',va='center',fontsize=9)
    ax.set_yticks(range(len(keys)),labels)
    ax.set_ylim(len(keys)-.5,-.5)
    ax.set_xlim(bounds)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f'{x:+.0f}' if x else '0'))
    ax.tick_params(length=0,labelsize=9,pad=5)
    ax.spines[['top','left','right']].set_visible(False)
    ax.set_title(title,loc='left',fontsize=11,weight='bold',pad=17)
    ax.set_xlabel('Higher minus lower confidence (pp)',fontsize=9,labelpad=8)
axes[1].legend(loc='lower left',bbox_to_anchor=(0,-.41),ncol=2,frameon=False,fontsize=9)
fig.subplots_adjust(left=.1,right=.98,bottom=.29,top=.87,wspace=.57)
for ext in ['svg','png']:fig.savefig(folder/('strategic.'+ext),dpi=190,bbox_inches='tight')

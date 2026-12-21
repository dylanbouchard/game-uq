"""Render the RQ3 figure from the cluster estimates produced by rq3_main_figure.py."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
out=Path('results/uq_audit/rq3_main')
with (out/'winner_outcomes.csv').open() as f:
    rows={(r['winner_confidence'],r['outcome']):r for r in csv.DictReader(f)}
assert sum(float(rows[g,'Winner overpaid']['weighted_sales']) for g in ['Higher','Lower'])==3137
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,'text.color':'#172332'})
fig=plt.figure(figsize=(3.03,1.81))
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(-92,139),ylim=(-.35,5.65))
ax.axis('off')
for y,outcome,header in [(5.13,'Uninformed winner','Winner received no private signal'),(2.11,'Winner overpaid','Winner paid more than the asset’s value')]:
    ax.text(-90,y,header,weight='bold',va='center',fontsize=9.2)
    for g,dy,color in [('Higher',1,'#155a7b'),('Lower',1.91,'#86afc1')]:
        r=rows[g,outcome]
        val,lo,hi=[float(r[k]) for k in ('percent','lower95','upper95')]
        h=y-dy
        ax.text(-90,h,g+' confidence',va='center',fontsize=8.8)
        ax.barh(h,100,height=.56,color='#eef2f4')
        ax.barh(h,val,height=.56,color=color)
        ax.errorbar(val,h,xerr=[[val-lo],[hi-val]],fmt='none',ecolor='#141b1e',capsize=2.5,lw=1,capthick=1)
        ax.text(137,h,f'{val:.1f}%',fontsize=9.4,weight='bold',ha='right',va='center')
ax.axhline(2.68,color='#c1ccd1',lw=.6)
for ext in ('png','pdf'):fig.savefig(out/('winner_compact.'+ext),dpi=300)

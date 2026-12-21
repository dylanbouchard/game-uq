"""Score final numeric answers only. Align against saved parser outputs, excluding abstentions."""
from rq3_token_extract import ROOT,OUT
import csv,gzip,json,math,re
from fractions import Fraction
from collections import Counter
from bisect import bisect_right,bisect_left
D={r['id']:r for r in map(json.loads,open('experiments/common_value_auctions/full/instances.jsonl'))}
rows=[];errors=Counter()
def add(row,label,a):
    if not a:return
    ent,margin,logp=zip(*(t[1:] for t in a))
    n=len(a)
    for key,val in [('n',n),('neg',sum(ent)/n),('margin',sum(margin)/n),('lnsp',sum(logp)/n),('sp',sum(logp)),('min',min(logp))]:
        row[label+'_'+key]=val
for f in sorted(OUT.glob('*.jsonl.gz')):
    model=f.name.split('.')[0]
    S={x['id']:x for x in map(json.loads,gzip.open(ROOT/model/'scoring/scores.jsonl.gz')) if x['block']=='information'}
    # Reflexive scores (experiments/common_value_auctions/reflexive.py); no usable reply scores 0.
    RF={x['id']:x for x in map(json.loads,gzip.open(ROOT/model/'scoring/reflexive/reflexive_scores.jsonl.gz'))}
    for key,tokens in map(json.loads,gzip.open(f)):
        r=S.pop(key);p=r['player'];g=D[r['instance']]
        text=''.join(t[0] for t in tokens)
        offs=[0]
        for t in tokens:offs.append(offs[-1]+len(t[0]))
        row=dict(m=model,k=g['index'],c=r['condition'][12:],p=p,better=int(g['epsilons'][p]=='10'))
        row.update(ptrue=RF[key]['ptrue'] or 0.0,verbalized=RF[key]['verbalized'] or 0.0)
        add(row,'all',tokens)
        add(row,'nodigit',[t for t in tokens if not re.search('[0-9]',t[0])])
        add(row,'onlydigit',[t for t in tokens if re.search('[0-9]',t[0])])
        row['digit_share']=sum(bool(re.search('[0-9]',t[0])) for t in tokens)/len(tokens)
        excluded=set()
        for name,s in [('estimate','e'),('bid','b')]:
            row[s+'_agree']=r['scores'][name+'_agreement_exact']
            field=r['parsed'][name]
            row[s+'_valid']=int(field['valid'] and not field['abstain'])
            if not row[s+'_valid']:continue
            raw=field['raw'].strip()
            if raw.endswith('.') and raw not in text[text.upper().rfind(name.upper()):]:raw=raw[:-1]
            value=Fraction(field['value'])
            row[s+'_prior']=int(value==100)
            # Anchor on the final matching field; never search for numbers in the rationale alone.
            pattern=r'(?i)\b'+name+r'\b[ \t*$`{}\\():：\[\]]{0,20}[:：][ \t\n*$`{}\\()\[\]]{0,25}(?:boxed\{)?('+re.escape(raw)+r')(?![0-9])'
            found=list(re.finditer(pattern,text))
            if not found:
                errors[name]+=1
                if errors[name]<5:print(model,name,raw,repr(text[-105:]))
                continue
            match=found[-1]
            start,end=match.span(1)
            i=bisect_right(offs,start)-1;j=bisect_left(offs,end)
            assert i<j and raw in ''.join(t[0] for t in tokens[i:j])
            add(row,s,tokens[i:j]);add(row,s+'first',tokens[i:i+1])
            add(row,s+'digits',[t for t in tokens[i:j] if re.search('[0-9]',t[0])])
            excluded.update(range(i,j))
            add(row,s+'after',tokens[j:j+1])
            add(row,s+'stop',tokens[i:j+1])
            row[s+'_plain']=int(bool(re.search(r'(?im)^'+name+r':\s*'+re.escape(raw)+r'[ \t]*$',text)))
            row[s+'_copy']=int(bool(re.search(r'(?<![.0-9])'+re.escape(raw)+r'(?![.0-9])',text[:match.start()])))
            if s=='e':
                pos=bisect_right(offs,match.start())-1
                add(row,'pre',tokens[:pos])
                if pos>=64:add(row,'first64',tokens[:64])
                add(row,'words',[t for t in tokens[:pos] if re.search('[a-zA-Z]',t[0]) and not re.search('[0-9]',t[0])])
        add(row,'rest',[t for k,t in enumerate(tokens) if k not in excluded])
        rows.append(row)
    assert not S
print(len(rows),errors)
with open(OUT/'fields.csv','w') as fp:
 w=csv.DictWriter(fp,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
 w.writeheader();w.writerows(rows)

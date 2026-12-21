"""Extract original token diagnostics only, stopping once all information auctions are accounted for."""
import gzip,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path('results/common_value_auctions/full_v1/models')
OUT=Path('results/uq_audit/rq3_tokens')
def extract(path):
    out=OUT/(path.name+'.jsonl.gz')
    expected={r['id']:r['scores']['response_negent_mean'] for r in map(json.loads,gzip.open(path/'scoring/scores.jsonl.gz')) if r['block']=='information'}
    assert len(expected)==1200
    maxerr=0
    with gzip.open(path/'responses.jsonl.gz') as inp,gzip.open(out,'wt',compresslevel=1) as h:
        for i,line in enumerate(inp):
            if b'information_' not in line[:50] or b'"sample": 0,' not in line[:155]: continue
            r=json.loads(line); k=r['id']
            assert r['sample']==0
            ch=r['response']['choices'][0]; steps=ch['logprobs']['content']
            data=[]
            for step in steps:
                x=sorted((q['logprob'] for q in step['top_logprobs']),reverse=True)[:10]
                z=math.log(sum(map(math.exp,x)))
                ent=sum(math.exp(a-z)*(a-z) for a in x)
                margin=math.exp(x[0])-(math.exp(x[1]) if len(x)>1 else 0)
                data.append((step['token'],ent,margin,step['logprob']))
            maxerr=max(maxerr,abs(sum(d[1] for d in data)/len(data)-expected.pop(k)))
            print(json.dumps([k,data]),file=h)
            if len(expected)%300==0: print(path.name,i,len(expected),maxerr,flush=True)
            if not expected:break
    assert not expected and maxerr<1e-10
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(5) as pool:list(pool.map(extract,sorted(p for p in ROOT.iterdir() if p.is_dir() and (p/'responses.jsonl.gz').exists())))

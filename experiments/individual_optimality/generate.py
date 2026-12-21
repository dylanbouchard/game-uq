"""Generate frozen best-response instances. Python standard library only."""
import random, itertools, json, math, hashlib
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
ROOT=Path(__file__).resolve().parent
N=1000; SEED=20261203

def discrete(actions, utility):
    scored=[(utility(a),a) for a in actions]
    best=max(v for v,a in scored); winners=[a for v,a in scored if v==best]
    if len(winners)!=1: return None
    return winners[0],best

def compositions(n,k):
    if k==1: yield (n,); return
    for i in range(n+1):
        for rest in compositions(n-i,k-1): yield (i,)+rest
ALLOC=list(compositions(10,5))
assert len(ALLOC)==1001

def bayesian(r):
    # Four own actions; three opponent actions; three privately known opponent types.
    weights=[r.randint(1,9) for _ in range(3)]
    types=[r.randrange(3) for _ in weights]
    payoff=[[[r.randint(-15,25) for _ in range(3)] for _ in range(4)] for _ in weights]
    def u(a): return sum(F(w,sum(weights))*payoff[t][a][types[t]] for t,w in enumerate(weights))
    z=discrete(range(4),u)
    return ({'type_weights':weights,'opponent_action_by_type':types,'own_payoffs_type_action_opponent_action':payoff},z)

def blotto(r):
    opp=r.choice(ALLOC); values=r.sample(range(1,41),5)
    def u(a): return sum(F(v)*(1 if x>y else F(1,2) if x==y else 0) for x,y,v in zip(a,opp,values))
    return ({'budget':10,'battlefield_values':values,'opponent_allocation':opp,'tie_share':0.5},discrete(ALLOC,u))

def congestion(r):
    # Choose 2 out of 6 resources, with fixed other-player loads.
    loads=[r.randint(0,6) for _ in range(6)]; intercept=[r.randint(0,10) for _ in loads]; slope=[r.randint(1,7) for _ in loads]; benefit=[r.randint(5,40) for _ in loads]
    def u(a): return sum(benefit[i]-intercept[i]-slope[i]*(loads[i]+1)**2 for i in a)
    return ({'other_loads':loads,'cost_intercepts':intercept,'cost_quadratic_coefficients':slope,'resource_benefits':benefit,'choose':2},discrete(itertools.combinations(range(6),2),u))

def mixed(r):
    # Best response to a specified mixed opponent: unique optimum is necessarily pure.
    w=[r.randint(1,12) for _ in range(5)]; p=[[r.randint(-20,30) for _ in w] for _ in range(6)]
    def u(a): return sum(F(x,sum(w))*v for x,v in zip(w,p[a]))
    return ({'opponent_probability_weights':w,'own_payoff_matrix':p},discrete(range(6),u))

def allpay(r):
    # Opponent CDF F(b)=sqrt(b/B) on [0,B]; utility v F(b)-b.
    B=r.randint(20,100); v=r.randint(1,2*B-1)
    b=F(v*v,4*B); u=F(v*v,4*B)
    return ({'opponent_bid_upper_bound':B,'own_value':v,'opponent_cdf_exponent':0.5},(b,u))

def pricing(r):
    # Two differentiated products, fixed rival price. Demand a_i+d_i*rival_price-b_i*p_i+c*p_j.
    b1,b2=r.randint(3,8),r.randint(3,8); c=r.randint(1,2); rival=r.randint(5,15)
    d1,d2=r.randint(1,3),r.randint(1,3); a1,a2=r.randint(30,70),r.randint(30,70); k1,k2=r.randint(1,5),r.randint(1,5)
    A1,A2=a1+d1*rival,a2+d2*rival
    h1=A1+b1*k1-c*k2; h2=A2+b2*k2-c*k1
    det=4*(b1*b2-c*c)
    p1=F(2*b2*h1+2*c*h2,det); p2=F(2*c*h1+2*b1*h2,det)
    q1=A1-b1*p1+c*p2; q2=A2-b2*p2+c*p1
    z=None if min(p1-k1,p2-k2,q1,q2)<=0 else ((p1,p2),(p1-k1)*q1+(p2-k2)*q2)
    return ({'demand_intercepts':[a1,a2],'own_price_coefficients':[b1,b2],'cross_price_coefficient':c,'rival_price':rival,'rival_price_coefficients':[d1,d2],'unit_costs':[k1,k2]},z)

def cournot(r):
    # Inverse demand P=A-B Q-C Q^2; constant marginal cost; q>=0.
    # v2: draw the integer optimum first, then set the intercept so the first-order condition
    # 3Cq^2+(2B+4CQ)q-h=0 has it as its positive root. The optimum is exact, not a rounded
    # square root, so best responses can be graded by exact match.
    B,C=r.randint(1,5),r.randint(1,3); Q=r.randint(1,10); k=r.randint(1,10); q=r.randint(1,10)
    h=3*C*q*q+(2*B+4*C*Q)*q; A=k+B*Q+C*Q*Q+h
    u=q*(A-B*(q+Q)-C*(q+Q)**2-k)
    return ({'demand_intercept':A,'linear_demand_coefficient':B,'quadratic_demand_coefficient':C,'opponent_total_quantity':Q,'marginal_cost':k},(q,u))

def public(r):
    E=100; other=r.randint(1,30); alpha=r.randint(other+2,other+80)
    q=alpha-1-other
    u=E-q+alpha*math.log(1+other+q)
    return ({'endowment':E,'others_total_contribution':other,'log_benefit_coefficient':alpha},(q,u))

GAMES={'bayesian_normal_form':bayesian,'colonel_blotto':blotto,'congestion':congestion,'mixed_strategy_normal_form':mixed,'all_pay_auction':allpay,'multi_product_pricing':pricing,'nonlinear_cournot':cournot,'continuous_public_goods':public}
def encode(x):
    if isinstance(x,F): return float(x)
    if isinstance(x,(list,tuple)): return [encode(v) for v in x]
    if isinstance(x,dict): return {k:encode(v) for k,v in x.items()}
    return x

def run():
    manifest={}
    for idx,(name,fn) in enumerate(GAMES.items()):
        r=random.Random(SEED+idx); seen=set(); rows=[]; rejects=0
        while len(rows)<N:
            p,z=fn(r); key=json.dumps(p,sort_keys=True)
            if z is None or key in seen: rejects+=1; continue
            seen.add(key); a,u=z
            rows.append(encode({'id':f'{name}_{len(rows):04d}','game':name,'parameters':p,'optimal_action':a,'optimal_payoff':u}))
        path=ROOT/f'{name}.jsonl'; path.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
        manifest[name]={'count':len(rows),'rejected_candidates':rejects,'seed':SEED+idx,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__': run()

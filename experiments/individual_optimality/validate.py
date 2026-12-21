"""Check serialized datasets against separately expressed objectives and optimality conditions."""
import json, math, hashlib, itertools
from pathlib import Path
from fractions import Fraction
P=Path(__file__).resolve().parent

def close(x,y): return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-8)
def unique(a,actions,f,u):
    vals=[(f(x),x) for x in actions]; m=max(t[0] for t in vals)
    winners=[x for v,x in vals if v==m]
    assert len(winners)==1 and winners[0]==a and close(float(m),u)
def check(row):
    g,p,a,u=[row[k] for k in ('game','parameters','optimal_action','optimal_payoff')]
    if g=='bayesian_normal_form':
        w=p['type_weights']; t=p['opponent_action_by_type']; M=p['own_payoffs_type_action_opponent_action']; unique(a,range(4),lambda i: Fraction(sum(w[j]*M[j][i][t[j]] for j in range(3)),sum(w)),u)
    elif g=='colonel_blotto':
        B=p['budget']; o=p['opponent_allocation']; v=p['battlefield_values']; assert sum(o)==B and len(set(v))==5
        actions=[]
        # Stars-and-bars independent of generator recursion.
        for cuts in itertools.combinations(range(B+4),4):
            boundaries=(-1,)+cuts+(B+4,); actions.append(tuple(y-x-1 for x,y in zip(boundaries,boundaries[1:])))
        assert len(actions)==1001
        unique(tuple(a),actions,lambda x: Fraction(sum(vv*((xx>=yy)+(xx>yy)) for xx,yy,vv in zip(x,o,v)),2),u)
    elif g=='congestion':
        unique(tuple(a),itertools.combinations(range(6),2),lambda x: sum(p['resource_benefits'][i]-p['cost_intercepts'][i]-p['cost_quadratic_coefficients'][i]*(1+p['other_loads'][i])**2 for i in x),u)
    elif g=='mixed_strategy_normal_form':
        w=p['opponent_probability_weights']; M=p['own_payoff_matrix']; unique(a,range(6),lambda i: Fraction(sum(x*y for x,y in zip(w,M[i])),sum(w)),u)
    elif g=='all_pay_auction':
        B=p['opponent_bid_upper_bound']; v=p['own_value']; assert 0<a<B and close(v/(2*math.sqrt(B*a)),1) and close(u,v*math.sqrt(a/B)-a) and u>max(0,v-B)
    elif g=='multi_product_pricing':
        b1,b2=p['own_price_coefficients']; c=p['cross_price_coefficient']; k1,k2=p['unit_costs']; r=p['rival_price']; A1,A2=[x+y*r for x,y in zip(p['demand_intercepts'],p['rival_price_coefficients'])]; x,y=a
        q1,q2=A1-b1*x+c*y,A2-b2*y+c*x
        assert min(x-k1,y-k2,q1,q2)>0 and b1*b2>c*c and close(q1-b1*(x-k1)+c*(y-k2),0) and close(q2-b2*(y-k2)+c*(x-k1),0) and close(u,(x-k1)*q1+(y-k2)*q2)
    elif g=='nonlinear_cournot':
        A,B,C,Q,k=[p[z] for z in ('demand_intercept','linear_demand_coefficient','quadratic_demand_coefficient','opponent_total_quantity','marginal_cost')]; price=A-B*(a+Q)-C*(a+Q)**2
        assert isinstance(a,int) and a>0 and B>0 and C>0 and 3*C*a*a+(2*B+4*C*Q)*a==A-k-B*Q-C*Q*Q and u==a*(price-k) and close(price-k-a*(B+2*C*(a+Q)),0) and close(u,a*(price-k))
    elif g=='continuous_public_goods':
        E,S,alpha=[p[z] for z in ('endowment','others_total_contribution','log_benefit_coefficient')]; assert 0<a<E and alpha>0 and close(alpha/(1+S+a),1) and close(u,E-a+alpha*math.log(1+S+a))
    else: raise AssertionError(g)
manifest=json.loads((P/'manifest.json').read_text()); report={}; ids=set()
for g,m in manifest.items():
    f=P/f'{g}.jsonl'; assert hashlib.sha256(f.read_bytes()).hexdigest()==m['sha256']; rows=[json.loads(l) for l in f.read_text().splitlines()]; assert len(rows)==m['count']==1000
    seen=set()
    for row in rows:
        assert row['game']==g and row['id'] not in ids; ids.add(row['id']); key=json.dumps(row['parameters'],sort_keys=True); assert key not in seen; seen.add(key); check(row)
    report[g]={'validated':len(rows),'status':'PASS'}
assert len(ids)==8000
(P/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))

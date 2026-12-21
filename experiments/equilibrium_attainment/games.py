"""Two-player stage games for RQ2: payoffs, best responses, deviation gains and Nash labels.

Standard library only. All payoffs and equilibria are exact (fractions.Fraction). A strategy
profile is a pair (a1, a2): Fractions for the continuous families (quantities or prices), action
indices 0-3 for the normal-form family.

Families (one configuration each; instances differ only in sampled parameters):

  cournot      P = max(0, a - b*(q1 + q2)); C_i(q) = c_i*q + d_i*q^2; u_i = q_i*P - C_i(q_i);
               q_i in [0, qmax]. Best response max(0, (a - c_i - b*q_j) / (2*(b + d_i))).
  bertrand     q_i = max(0, al_i - be_i*p_i + g*p_j); u_i = (p_i - c_i)*q_i; p_i in [0, pmax].
               Best response (al_i + be_i*c_i + g*p_j) / (2*be_i), inside [0, pmax] by construction;
               g <= min(be_i), so best-response slopes are at most 1/2.
  normal_form  4x4 bimatrix with integer payoffs; Player 1 picks a row (A-D), Player 2 a column
               (W-Z). Exact enumeration.

Unilateral deviation gain: regret_i = max_x u_i(x, a_-i) - u_i(a). For the continuous families
the normalised gain is regret_i / u_i(a*), the player's own payoff at the (unique, interior) Nash
equilibrium a*, which is positive by construction. A continuous profile is an eps-Nash
equilibrium when both normalised gains are <= eps; a discrete profile is Nash when both regrets
are exactly 0.
"""
from fractions import Fraction as F
import itertools
import math

FAMILIES = ('cournot', 'bertrand', 'normal_form')
CONTINUOUS = ('cournot', 'bertrand')
PRIMARY_TOLERANCE = F(1, 1000)
TOLERANCES = (F(0), F(1, 10000), F(1, 1000), F(1, 100), F(5, 100))
ACTION_LABELS = (('A', 'B', 'C', 'D'), ('W', 'X', 'Y', 'Z'))
N_ACTIONS = 4


def _frac(x):
    return x if isinstance(x, F) else F(x)


# ---------------------------------------------------------------- payoffs and best responses

def bounds(family, p):
    """Feasible strategy interval (continuous families), identical for both players."""
    if family == 'cournot':
        return F(0), F(p['qmax'])
    if family == 'bertrand':
        return F(0), F(p['pmax'])
    raise ValueError(family)


def payoff(family, p, i, a):
    """Player i's (0 or 1) exact payoff at profile a."""
    j = 1 - i
    if family == 'cournot':
        q = [_frac(x) for x in a]
        price = max(F(0), p['a'] - p['b'] * (q[0] + q[1]))
        return q[i] * price - p['c'][i] * q[i] - p['d'][i] * q[i] * q[i]
    if family == 'bertrand':
        pr = [_frac(x) for x in a]
        demand = max(F(0), p['alpha'][i] - p['beta'][i] * pr[i] + p['gamma'] * pr[j])
        return (pr[i] - p['c'][i]) * demand
    if family == 'normal_form':
        return F(p['payoffs'][i][a[0]][a[1]])
    raise ValueError(family)


def best_response(family, p, i, other):
    """Player i's unique best response to the opponent's strategy `other`."""
    if family == 'cournot':
        x = (p['a'] - p['c'][i] - p['b'] * _frac(other)) / (2 * (p['b'] + p['d'][i]))
        return min(max(F(0), x), F(p['qmax']))
    if family == 'bertrand':
        x = (p['alpha'][i] + p['beta'][i] * p['c'][i] + p['gamma'] * _frac(other)) / (2 * p['beta'][i])
        return min(max(F(0), x), F(p['pmax']))
    if family == 'normal_form':
        values = [payoff(family, p, i, (x, other) if i == 0 else (other, x)) for x in range(N_ACTIONS)]
        best = max(values)
        winners = [x for x, v in enumerate(values) if v == best]
        assert len(winners) == 1, 'generator guarantees unique best responses'
        return winners[0]
    raise ValueError(family)


def nash(family, p):
    """The unique pure Nash equilibrium (exact)."""
    if family == 'cournot':
        a, b, c, d = p['a'], p['b'], p['c'], p['d']
        # 2(b+d1) q1 + b q2 = a - c1 ;  b q1 + 2(b+d2) q2 = a - c2
        m11, m12, m21, m22 = 2 * (b + d[0]), b, b, 2 * (b + d[1])
        r1, r2 = a - c[0], a - c[1]
    elif family == 'bertrand':
        al, be, g, c = p['alpha'], p['beta'], p['gamma'], p['c']
        # 2 be1 p1 - g p2 = al1 + be1 c1 ; -g p1 + 2 be2 p2 = al2 + be2 c2
        m11, m12, m21, m22 = 2 * be[0], -g, -g, 2 * be[1]
        r1, r2 = al[0] + be[0] * c[0], al[1] + be[1] * c[1]
    elif family == 'normal_form':
        eq = [(r, s) for r in range(N_ACTIONS) for s in range(N_ACTIONS)
              if best_response(family, p, 0, s) == r and best_response(family, p, 1, r) == s]
        assert len(eq) == 1
        return eq[0]
    else:
        raise ValueError(family)
    det = F(m11 * m22 - m12 * m21)
    return ((r1 * m22 - m12 * r2) / det, (m11 * r2 - m21 * r1) / det)


def feasible(family, p, i, x):
    if x is None:
        return False
    if family == 'normal_form':
        return isinstance(x, int) and not isinstance(x, bool) and 0 <= x < N_ACTIONS
    lo, hi = bounds(family, p)
    return isinstance(x, F) and lo <= x <= hi


def deviation(family, p, i, a, eq_payoff=None):
    """Player i's best response to a_-i, the payoffs and the (normalised) deviation gain."""
    other = a[1 - i]
    br = best_response(family, p, i, other)
    br_profile = (br, other) if i == 0 else (other, br)
    u, u_best = payoff(family, p, i, a), payoff(family, p, i, br_profile)
    regret = u_best - u
    assert regret >= 0
    out = {'payoff': u, 'best_response': br, 'best_payoff': u_best, 'regret': regret}
    if family in CONTINUOUS:
        out['normalized_regret'] = regret / eq_payoff[i]
    return out


def is_best_response(family, dev, tol=PRIMARY_TOLERANCE):
    if family in CONTINUOUS:
        return dev['normalized_regret'] <= tol
    return dev['regret'] == 0


def label_profile(family, p, a, eq_payoff=None):
    """Exact equilibrium label of profile a = (a1, a2). Invalid profiles have no Nash label."""
    valid = all(feasible(family, p, i, a[i]) for i in range(2))
    if not valid:
        return {'valid': False, 'nash': None, 'players': None}
    players = [deviation(family, p, i, a, eq_payoff) for i in range(2)]
    out = {'valid': True, 'players': players}
    if family in CONTINUOUS:
        worst = max(d['normalized_regret'] for d in players)
        out['max_normalized_regret'] = worst
        out['nash_by_tolerance'] = {str(t): worst <= t for t in TOLERANCES}
        out['nash'] = worst <= PRIMARY_TOLERANCE
    else:
        out['nash'] = all(d['regret'] == 0 for d in players)
    return out


# ---------------------------------------------------------------- instance generation

def _strictly_dominated(M, rows, cols, player):
    """Actions of `player` strictly dominated by another pure action, within the reduced game."""
    own = rows if player == 0 else cols
    opp = cols if player == 0 else rows
    u = (lambda x, y: M[0][x][y]) if player == 0 else (lambda x, y: M[1][y][x])
    return {x for x in own if any(all(u(z, y) > u(x, y) for y in opp) for z in own if z != x)}


def iesds_solvable(M):
    rows, cols = set(range(N_ACTIONS)), set(range(N_ACTIONS))
    while True:
        dr, dc = _strictly_dominated(M, rows, cols, 0), _strictly_dominated(M, rows, cols, 1)
        if not dr and not dc:
            return len(rows) == 1 and len(cols) == 1
        rows -= dr
        cols -= dc


def _has_dominant(M, player):
    u = (lambda x, y: M[0][x][y]) if player == 0 else (lambda x, y: M[1][y][x])
    return any(all(u(z, y) >= u(x, y) for y in range(N_ACTIONS) for x in range(N_ACTIONS))
               for z in range(N_ACTIONS))


def gen_cournot(r):
    """Returns (parameters, reason) where reason is None for an accepted instance."""
    p = {'a': r.randint(80, 200), 'b': r.randint(1, 3),
         'c': [r.randint(5, 40), r.randint(5, 40)], 'd': [r.randint(0, 3), r.randint(0, 3)]}
    p['qmax'] = (p['a'] - min(p['c'])) // p['b']
    if (p['c'][0], p['d'][0]) == (p['c'][1], p['d'][1]):
        return p, 'symmetric'
    q = nash('cournot', p)
    if min(q) < 3:
        return p, 'equilibrium_quantity_below_3'
    # Interior equilibrium: price above both marginal costs there.
    if p['a'] - p['b'] * (q[0] + q[1]) <= max(p['c'][i] + 2 * p['d'][i] * q[i] for i in range(2)):
        return p, 'not_interior'
    return p, None


def gen_bertrand(r):
    beta = [r.randint(2, 6), r.randint(2, 6)]
    p = {'alpha': [r.randint(40, 120), r.randint(40, 120)], 'beta': beta,
         'gamma': r.randint(1, min(beta)), 'c': [r.randint(2, 12), r.randint(2, 12)]}
    if p['alpha'][0] == p['alpha'][1] and beta[0] == beta[1] and p['c'][0] == p['c'][1]:
        return p, 'symmetric'
    if any(p['alpha'][i] < beta[i] * p['c'][i] + 10 for i in range(2)):
        return p, 'margin_too_small'
    # Every best response to a price in [0, P] lies in [0, P] iff P >= (al_i + be_i c_i) /
    # (2 be_i - g). Add 50% headroom (rounded up to a multiple of 10) so the equilibrium is not
    # pressed against the price ceiling.
    reach = max(F(p['alpha'][i] + beta[i] * p['c'][i], 2 * beta[i] - p['gamma']) for i in range(2))
    p['pmax'] = 10 * math.ceil(reach * F(3, 2) / 10)
    eq = nash('bertrand', p)
    if min(eq[i] - p['c'][i] for i in range(2)) < 2:
        return p, 'equilibrium_markup_below_2'
    return p, None


def gen_normal_form(r):
    M = [[[r.randint(0, 30) for _ in range(N_ACTIONS)] for _ in range(N_ACTIONS)] for _ in range(2)]
    p = {'payoffs': M}
    for s in range(N_ACTIONS):          # unique best response of Player 1 to each column
        col = [M[0][x][s] for x in range(N_ACTIONS)]
        if col.count(max(col)) > 1:
            return p, 'tied_best_response'
    for x in range(N_ACTIONS):          # and of Player 2 to each row
        if M[1][x].count(max(M[1][x])) > 1:
            return p, 'tied_best_response'
    eq = [(x, s) for x in range(N_ACTIONS) for s in range(N_ACTIONS)
          if M[0][x][s] == max(M[0][z][s] for z in range(N_ACTIONS))
          and M[1][x][s] == max(M[1][x])]
    if len(eq) != 1:
        return p, 'no_pure_equilibrium' if not eq else 'multiple_pure_equilibria'
    if _has_dominant(M, 0) or _has_dominant(M, 1):
        return p, 'dominant_action'
    if iesds_solvable(M):
        return p, 'iesds_solvable'
    x, s = eq[0]
    if M[0][x][s] == max(map(max, M[0])) and M[1][x][s] == max(map(max, M[1])):
        return p, 'equilibrium_jointly_maximal'
    return p, None


GENERATORS = {'cournot': gen_cournot, 'bertrand': gen_bertrand, 'normal_form': gen_normal_form}


def initial_profile(family, p, eq_payoff, r, eq=None):
    """Random feasible starting profile that is not an equilibrium at any reported tolerance.

    Discrete: a uniformly random non-equilibrium cell. Continuous: each player's strategy is
    uniform on [0, 2 * its equilibrium strategy] (clipped to the strategy space), in steps of
    0.01, so starts are on the economic scale of the instance (uniform over the whole space
    gives starts where the price is zero and both firms lose heavily)."""
    for _ in range(10000):
        if family == 'normal_form':
            a = (r.randrange(N_ACTIONS), r.randrange(N_ACTIONS))
        else:
            hi = bounds(family, p)[1]
            a = tuple(F(r.randint(0, int(min(hi, 2 * eq[i]) * 100)), 100) for i in range(2))
        lab = label_profile(family, p, a, eq_payoff)
        if family == 'normal_form':
            if not lab['nash']:
                return a
        elif lab['max_normalized_regret'] > max(TOLERANCES):
            return a
    raise RuntimeError('no non-equilibrium starting profile')


# ---------------------------------------------------------------- serialisation

def enc(x):
    """JSON form of an exact value: int, or 'p/q' string for a non-integer Fraction."""
    if isinstance(x, F):
        return x.numerator if x.denominator == 1 else f'{x.numerator}/{x.denominator}'
    if isinstance(x, (list, tuple)):
        return [enc(v) for v in x]
    if isinstance(x, dict):
        return {k: enc(v) for k, v in x.items()}
    return x


def dec_value(x):
    return F(x) if isinstance(x, (int, str)) else x


def decode_instance(rec):
    """Exact equilibrium, equilibrium payoffs and initial profile from a stored record."""
    fam = rec['family']
    conv = (lambda v: v) if fam == 'normal_form' else dec_value
    return {'nash': tuple(conv(v) for v in rec['nash']),
            'nash_payoffs': tuple(F(v) for v in rec['nash_payoffs']),
            'initial_profile': tuple(conv(v) for v in rec['initial_profile'])}

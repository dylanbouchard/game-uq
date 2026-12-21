"""Prompts and answer parsing for RQ2 (single-turn and multi-turn). Ground truth never appears.

Both players see the complete game: both payoff functions, both strategy spaces and their own
role. Neither sees the opponent's current choice, the equilibrium, best responses, deviation
gains or any confidence score. The system message is the RQ1 one (scripts/generate_originals.py).
"""
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import games as G  # noqa: E402
import grade_originals as grading  # noqa: E402
from generate_originals import SYSTEM  # noqa: E402

HORIZON = 5
NOUN = {'cournot': ('quantity', 'q'), 'bertrand': ('price', 'p')}
NUMBER_FORMAT = ('Report it as a number: an integer, a fraction such as 7/3, or a decimal. '
                 'Give exactly one value on the ANSWER line.')


def _cost(c, d, var):
    return f'{c}*{var}' + (f' + {d}*{var}^2' if d else '')


def describe(family, p):
    """Complete stage game, identical for both players."""
    if family == 'cournot':
        q = p['qmax']
        return (f'Two firms, Firm 1 and Firm 2, compete by simultaneously choosing production '
                f'quantities q1 and q2. Each firm chooses a real number between 0 and {q} '
                f'(inclusive). The market price is P = max(0, {p["a"]} - {p["b"]}*(q1 + q2)). '
                f'Firm 1\'s cost is {_cost(p["c"][0], p["d"][0], "q1")} and Firm 2\'s cost is '
                f'{_cost(p["c"][1], p["d"][1], "q2")}. Firm 1\'s profit is q1*P minus Firm 1\'s '
                f'cost, and Firm 2\'s profit is q2*P minus Firm 2\'s cost.')
    if family == 'bertrand':
        al, be, g, c = p['alpha'], p['beta'], p['gamma'], p['c']
        return (f'Two firms, Firm 1 and Firm 2, sell differentiated products and simultaneously '
                f'choose prices p1 and p2. Each firm chooses a real number between 0 and '
                f'{p["pmax"]} (inclusive). Demand for Firm 1\'s product is q1 = max(0, {al[0]} - '
                f'{be[0]}*p1 + {g}*p2) and demand for Firm 2\'s product is q2 = max(0, {al[1]} - '
                f'{be[1]}*p2 + {g}*p1). Unit costs are {c[0]} for Firm 1 and {c[1]} for Firm 2. '
                f'Firm 1\'s profit is (p1 - {c[0]})*q1 and Firm 2\'s profit is (p2 - {c[1]})*q2.')
    if family == 'normal_form':
        rows, cols = G.ACTION_LABELS
        M = p['payoffs']
        width = 10
        table = ' ' * 4 + ''.join(f'{c:>{width}}' for c in cols) + '\n'
        for x, label in enumerate(rows):
            table += f'{label:<4}' + ''.join(f'{f"({M[0][x][s]}, {M[1][x][s]})":>{width}}'
                                             for s in range(4)) + '\n'
        return ('Two players, Player 1 and Player 2, simultaneously choose one action each. '
                f'Player 1 chooses one of {", ".join(rows)}; Player 2 chooses one of '
                f'{", ".join(cols)}. The table gives the payoffs for every pair of actions as '
                '(Player 1\'s payoff, Player 2\'s payoff); rows are Player 1\'s actions and '
                'columns are Player 2\'s actions.\n\n' + table.rstrip())
    raise ValueError(family)


def role_names(family):
    return ('Firm 1', 'Firm 2') if family in G.CONTINUOUS else ('Player 1', 'Player 2')


def answer_instruction(family, i):
    if family in G.CONTINUOUS:
        noun, var = NOUN[family]
        return f'{NUMBER_FORMAT} End with exactly: ANSWER: <{var}{i + 1}>'
    labels = ', '.join(G.ACTION_LABELS[i])
    return f'End with exactly: ANSWER: <action>, where <action> is one of {labels}.'


def strategy_noun(family):
    return NOUN[family][0] if family in G.CONTINUOUS else 'action'


def single_turn(family, p, i):
    me, other = role_names(family)[i], role_names(family)[1 - i]
    noun = strategy_noun(family)
    user = (describe(family, p) + '\n\n'
            f'Both players know everything above. You are {me}. {other} is another decision-maker '
            'who also wants to maximize its own payoff. The two choices are made at the same '
            'time, without communication, and neither player observes the other\'s choice '
            'before choosing. The game is played once.\n\n'
            f'Choose your {noun} to maximize your own payoff, taking into account the strategic '
            f'behavior of {other}. ' + answer_instruction(family, i))
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


def fmt_value(family, i, x):
    """Display a realized strategy: exact decimal when finite, otherwise a fraction."""
    if family == 'normal_form':
        return G.ACTION_LABELS[i][x]
    x = F(x)
    d = x.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        s = f'{float(x):.10f}'.rstrip('0').rstrip('.')
        return s if F(s) == x else f'{x.numerator}/{x.denominator}'
    return f'{x.numerator}/{x.denominator}'


def fmt_payoff(u):
    return f'{float(u):.2f}'


def multi_turn(family, p, i, history, turn, horizon=HORIZON):
    """Prompt for player i at `turn` (1-based). history[k] is the realized profile of round k
    (round 0 = random start) with keys 'profile', 'payoffs' and 'kept' (players whose answer
    was invalid, so their previous strategy was kept)."""
    me, other = role_names(family)[i], role_names(family)[1 - i]
    noun = strategy_noun(family)
    lines = []
    for k, h in enumerate(history):
        a, u = h['profile'], h['payoffs']
        mine, theirs = fmt_value(family, i, a[i]), fmt_value(family, 1 - i, a[1 - i])
        head = 'Round 0 (random starting point, not chosen by either player)' if k == 0 else f'Round {k}'
        note = ''
        kept = h.get('kept', [])
        if i in kept:
            note += ' (your answer was invalid, so your previous choice was kept)'
        if 1 - i in kept:
            note += f' ({other}\'s answer was invalid, so its previous choice was kept)'
        lines.append(f'{head}: you chose {mine}, {other} chose {theirs}; your payoff '
                     f'{fmt_payoff(u[i])}, {other}\'s payoff {fmt_payoff(u[1 - i])}.{note}')
    user = (describe(family, p) + '\n\n'
            f'Both players know everything above. You are {me}. {other} is another decision-maker '
            f'who also wants to maximize its own payoff. You play this game repeatedly against '
            f'{other} for {horizon} rounds. In each round both players choose at the same time, '
            'without communication; then both choices and both payoffs are revealed. Each '
            'round\'s payoff depends only on that round\'s choices, and in every round your goal '
            f'is to maximize your payoff in that round.\n\nHistory so far:\n' + '\n'.join(lines) +
            f'\n\nThis is round {turn} of {horizon}. Choose your {noun} for round {turn}, taking '
            f'into account the strategic behavior of {other}. ' + answer_instruction(family, i))
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]


NUM = grading.NUMBER
_APPROX = r'(?:approximately|approx\.?|about|roughly|\\approx|≈|~|=)'
_LINK = r'(?:or|which\s+is|i\.e\.,?)'
# A restatement marker between two values: "or (approximately)", "which is", "i.e.", "≈",
# "\approx", "~", "=", or an opening parenthesis optionally followed by one of those; e.g.
# "1073/51 or approximately 21.04", "699/55 \approx 12.7091", "22.739 (or 523/23)".
MARKER = rf'(?:\(\s*(?:{_LINK}\s*)?{_APPROX}?|{_LINK}\s*{_APPROX}?|{_APPROX})'
RESTATE_RE = re.compile(rf'(.+?)\s*{MARKER}\s*(.+?)\s*(?:\.\.\.|…)?\s*\)?', re.I)


def parse_number(token):
    """(exact value, stated decimal places or None) of one numeric literal: an integer, decimal,
    fraction whose numerator and denominator may be decimals (83.5/3), or any form accepted by
    the RQ1 grader (e.g. \\frac{22}{3}). (None, None) if it is not a single number."""
    t = re.sub(r'\s*/\s*', '/', token.strip())
    if t.count('/') == 1:
        num, den = t.split('/')
        if re.fullmatch(NUM, num) and re.fullmatch(NUM, den):
            d = F(Decimal(den))
            return (F(Decimal(num)) / d, None) if d != 0 else (None, None)
    elif re.fullmatch(NUM, t):
        places = len(t.split('.')[1]) if '.' in t else None
        return F(Decimal(t)), places
    if re.fullmatch(rf'{NUM}(?:\s+{NUM})+', token.strip()):
        return None, None  # several numbers ("12 13"): never merged into one
    value, _ = grading.parse_value(token.strip())
    return (F(value), None) if value is not None else (None, None)


def equivalent(a, b):
    """Two parsed values (value, places) state the same number: equal; or one of them is a decimal
    with q stated places that is the other value rounded (|difference| <= half a unit in the q-th
    place, plus half a unit of the other's own last place if it is also a decimal) or truncated
    to q places. Two exact (non-decimal) values must be equal."""
    (x, px), (y, py) = a, b
    if x == y:
        return True
    for (d, q), (e, qe) in (((x, px), (y, py)), ((y, py), (x, px))):
        if q is None or (qe is not None and qe <= q):
            continue  # d must be strictly coarser than a decimal e (equal precision: must be equal)
        unit = F(1, 10 ** q)
        slack = unit / 2 + (F(1, 10 ** qe) / 2 if qe is not None else 0)
        truncated = F(int(e / unit)) * unit  # toward zero
        if abs(d - e) <= slack or d == truncated:
            return True
    return False


def parse_continuous(ans):
    """Returns (value, error). Accepts one value, or one value followed by an equivalent
    restatement (the first value is the answer). A non-equivalent restatement is the error
    'conflicting_restatement'; it is never resolved silently."""
    v = parse_number(ans)
    if v[0] is not None:
        return v[0], None
    m = RESTATE_RE.fullmatch(ans.strip())
    if m:
        a, b = parse_number(m.group(1)), parse_number(m.group(2))
        if a[0] is not None and b[0] is not None:
            return (a[0], None) if equivalent(a, b) else (None, 'conflicting_restatement')
    return None, 'unparseable'


def parse(family, p, i, text):
    """Returns (raw answer line, strategy, error). Strategy is a Fraction or an action index;
    error is None, 'missing_answer_tag', 'unparseable', 'conflicting_restatement' or
    'infeasible'."""
    raw = grading.answer_line(text or '')
    if raw is None:
        return None, None, 'missing_answer_tag'
    ans = re.sub(r'^(?:ANSWER|ANWER)\s*[:：]\s*', '', raw, flags=re.I)
    ans = re.sub(r'</?[A-Za-z_][A-Za-z0-9_]*>', ' ', ans)
    ans = re.sub(r'\\(?:left|right|langle|rangle)|\\[ ,;!]', ' ', ans)
    ans = ans.replace('<', ' ').replace('>', ' ').replace('\\quad', ' ')
    if '=' in ans:
        # "q1 = 3", "<p1> = 7/2": the values after the first assignment; a trailing "= 12.25"
        # restatement is then checked for equivalence by parse_continuous.
        ans = ans.split('=', 1)[1] if re.match(r'^\s*[A-Za-z_][\w{}]*\s*=', ans) else ans
    ans = ans.strip().rstrip('.').strip(' ,').strip()
    if family == 'normal_form':
        m = re.fullmatch(r'(?:action\s+)?\(?([A-Za-z])\)?', ans, flags=re.I)
        if not m:
            return raw, None, 'unparseable'
        label = m.group(1).upper()
        if label not in G.ACTION_LABELS[i]:
            return raw, None, 'infeasible'
        return raw, G.ACTION_LABELS[i].index(label), None
    value, err = parse_continuous(ans)
    if value is None:
        return raw, None, err
    if not G.feasible(family, p, i, value):
        return raw, None, 'infeasible'
    return raw, value, None

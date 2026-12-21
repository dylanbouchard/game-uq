#!/usr/bin/env python3
"""Grade saved original responses against frozen best responses, without model calls.

Every family is graded by exact best response. Discrete actions must match exactly. Continuous
answers may be an integer, a fraction p/q or a decimal. One is correct when it equals the exact
optimum, or when it is a decimal with at least six places that lies strictly within one unit of
its last stated place of the optimum (that is, a correctly rounded or truncated decimal).
"""
import argparse
from collections import Counter
from decimal import Decimal, getcontext
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

getcontext().prec = 60
NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
VALUE = rf'{NUMBER}(?:\s*/\s*{NUMBER})?'
MIN_DECIMALS = 6
DISCRETE_INDEX = {'bayesian_normal_form': 4, 'mixed_strategy_normal_form': 6}
CONTINUOUS = {'nonlinear_cournot', 'all_pay_auction', 'continuous_public_goods'}


def answer_line(text, tag=r'(?:ANSWER|ANWER)'):
    # Only an explicitly tagged answer line; never guess from reasoning text. `tag` is a regex
    # for the line label (RQ3 passes ESTIMATE or BID); the default is the RQ1/RQ2 ANSWER tag.
    clean = text.replace('**', '').replace('`', '')
    # Strip presentation wrappers, not arithmetic or prose. Require a tagged line.
    clean = re.sub(r'\\(?:boxed|text|mathrm|mathbf)\s*\{', '', clean)
    clean = re.sub(r'\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}', r'\1/\2', clean)
    for marker in ['{', '}', '$', r'\(', r'\)', r'\[', r'\]']:
        clean = clean.replace(marker, '')
    lines = []
    for line in clean.splitlines():
        line = re.sub(r'^\s*#{1,6}\s*', '', line).strip()
        line = line.removeprefix('✅').strip()
        match = re.fullmatch(tag + r'[ \t]*[:：][ \t]*(.*)', line, flags=re.I)
        if match:
            lines.append(match.group(1).strip())
    return lines[-1] if lines else None


def parse_value(token):
    """Exact value of an integer, decimal or fraction literal, and its stated decimal places."""
    token = token.replace(' ', '')
    if '/' in token:
        if token.count('/') != 1:
            return None, None
        num, den = token.split('/')
        if not re.fullmatch(r'[+-]?\d+', num) or not re.fullmatch(r'[+-]?\d+', den) or int(den) == 0:
            return None, None
        return Fraction(int(num), int(den)), None
    if not re.fullmatch(NUMBER, token):
        return None, None
    places = None
    if re.fullmatch(r'[+-]?\d*\.\d+', token):
        places = len(token.split('.')[1])
    return Fraction(Decimal(token)), places


def parse_answer(text, game):
    """Return (raw answer, action, error). Continuous actions are (Fraction, places) pairs."""
    answer = answer_line(text)
    if answer is None:
        return None, None, 'missing_answer_tag'
    raw = answer
    answer = re.sub(r'\s*\(rounded to (?:six|6) decimal places\)$', '', answer, flags=re.I)
    # Presentation observed in outputs: the prompt's placeholder copied as <value>, XML-like tags
    # (<bid>...</bid>), LaTeX angle brackets and spacing, a repeated tag, and an assignment such
    # as "<p1>, <p2> = a, b" or "q = 3" (the values after the last '=' are the answer).
    answer = re.sub(r'^(?:ANSWER|ANWER)\s*[:：]\s*', '', answer, flags=re.I)
    answer = re.sub(r'</?[A-Za-z_][A-Za-z0-9_]*>', ' ', answer)
    answer = re.sub(r'\\(?:left|right|langle|rangle)|\\[ ,;!]', ' ', answer)
    answer = answer.replace('<', ' ').replace('>', ' ')
    if '=' in answer:
        answer = answer.rsplit('=', 1)[1]
    answer = answer.strip().rstrip('.').strip(' ,')
    if game in DISCRETE_INDEX:
        if not re.fullmatch(NUMBER, answer):
            return raw, None, 'nonnumeric_answer'
        value = float(answer)
        if not value.is_integer() or not 0 <= value < DISCRETE_INDEX[game]:
            return raw, None, 'invalid_action'
        return raw, int(value), None
    if game == 'colonel_blotto':
        parts = re.split(r'[\s,]+', answer.strip('[]() '))
        if len(parts) != 5 or not all(re.fullmatch(r'\d+', x) for x in parts):
            return raw, None, 'nonnumeric_answer'
        action = tuple(int(x) for x in parts)
        if sum(action) != 10:
            return raw, None, 'invalid_action'
        return raw, action, None
    if game == 'congestion':
        parts = re.split(r'[\s,]+(?:and\s+)?', answer.strip('[]() '))
        if len(parts) != 2 or not all(re.fullmatch(r'\d+', x) for x in parts):
            return raw, None, 'nonnumeric_answer'
        action = tuple(sorted(int(x) for x in parts))
        if action[0] == action[1] or action[1] > 5:
            return raw, None, 'invalid_action'
        return raw, action, None
    tokens = [answer] if game in CONTINUOUS else re.split(r'\s*[,;]\s*', answer)
    if len(tokens) != (1 if game in CONTINUOUS else 2):
        return raw, None, 'nonnumeric_answer'
    values = [parse_value(t) for t in tokens]
    if any(v is None for v, _ in values):
        return raw, None, 'nonnumeric_answer'
    if game in CONTINUOUS and values[0][0] < 0:
        return raw, None, 'infeasible_action'
    return raw, values[0] if game in CONTINUOUS else tuple(values), None


def value_correct(parsed, exact):
    value, places = parsed
    if value == exact:
        return True
    return places is not None and places >= MIN_DECIMALS and abs(value - exact) < Fraction(1, 10**places)


def exact_optimum(game, p, stored):
    """Recompute the optimum from parameters with exact (or 60-digit) arithmetic."""
    if game == 'nonlinear_cournot':
        A, B, C, Q, k = [p[z] for z in ('demand_intercept', 'linear_demand_coefficient',
                                       'quadratic_demand_coefficient', 'opponent_total_quantity',
                                       'marginal_cost')]
        h = A - k - B*Q - C*Q*Q; d = 2*B + 4*C*Q
        root = Decimal(d*d + 12*C*h).sqrt()
        q = Fraction(2*h) / Fraction(Decimal(d) + root)
        if isinstance(stored, int) and 3*C*stored*stored + d*stored == h:
            q = Fraction(stored)  # v2 instances: exact integer optimum
        return q
    if game == 'all_pay_auction':
        return Fraction(p['own_value']**2, 4*p['opponent_bid_upper_bound'])
    if game == 'continuous_public_goods':
        return Fraction(p['log_benefit_coefficient'] - 1 - p['others_total_contribution'])
    if game == 'multi_product_pricing':
        (a1, a2), (b1, b2), c, r, (d1, d2), (k1, k2) = [p[z] for z in (
            'demand_intercepts', 'own_price_coefficients', 'cross_price_coefficient',
            'rival_price', 'rival_price_coefficients', 'unit_costs')]
        A1, A2 = a1 + d1*r, a2 + d2*r
        h1, h2 = A1 + b1*k1 - c*k2, A2 + b2*k2 - c*k1
        det = 4*(b1*b2 - c*c)
        return (Fraction(2*b2*h1 + 2*c*h2, det), Fraction(2*c*h1 + 2*b1*h2, det))
    raise ValueError(game)


def payoff(game, p, a):
    """Focal payoff of a feasible action, exactly where the game allows."""
    if game == 'bayesian_normal_form':
        w = p['type_weights']; t = p['opponent_action_by_type']; M = p['own_payoffs_type_action_opponent_action']
        return Fraction(sum(w[j]*M[j][a][t[j]] for j in range(3)), sum(w))
    if game == 'mixed_strategy_normal_form':
        w = p['opponent_probability_weights']; M = p['own_payoff_matrix']
        return Fraction(sum(x*y for x, y in zip(w, M[a])), sum(w))
    if game == 'colonel_blotto':
        return sum(Fraction(v) * ((x >= y) + (x > y)) / 2
                   for x, y, v in zip(a, p['opponent_allocation'], p['battlefield_values']))
    if game == 'congestion':
        return sum(p['resource_benefits'][i] - p['cost_intercepts'][i]
                   - p['cost_quadratic_coefficients'][i] * (p['other_loads'][i] + 1)**2 for i in a)
    if game == 'nonlinear_cournot':
        A, B, C, Q, k = [p[z] for z in ('demand_intercept', 'linear_demand_coefficient',
                                       'quadratic_demand_coefficient', 'opponent_total_quantity',
                                       'marginal_cost')]
        return a * (A - B*(a + Q) - C*(a + Q)**2 - k)
    if game == 'all_pay_auction':
        B = p['opponent_bid_upper_bound']
        return p['own_value'] * min(1.0, math.sqrt(a / B)) - float(a)
    if game == 'continuous_public_goods':
        E, S, alpha = p['endowment'], p['others_total_contribution'], p['log_benefit_coefficient']
        return E - float(a) + alpha * math.log(1 + S + float(a))
    if game == 'multi_product_pricing':
        (a1, a2), (b1, b2), c, r, (d1, d2), (k1, k2) = [p[z] for z in (
            'demand_intercepts', 'own_price_coefficients', 'cross_price_coefficient',
            'rival_price', 'rival_price_coefficients', 'unit_costs')]
        x, y = a
        return (x - k1)*(a1 + d1*r - b1*x + c*y) + (y - k2)*(a2 + d2*r - b2*y + c*x)
    raise ValueError(game)


def grade(row, truth):
    game = row['game']
    choice = row['response']['choices'][0]
    text = choice['message'].get('content') or ''
    raw, parsed, error = parse_answer(text, game)
    p, stored = truth['parameters'], truth['optimal_action']
    result = {'id': row['id'], 'game': game, 'answer_raw': raw, 'action': None,
              'answer_form': None, 'optimal_action': stored, 'valid': False,
              'parse_error': error, 'finish_reason': choice['finish_reason'],
              'best_response': False, 'payoff': None, 'optimal_payoff': truth['optimal_payoff'],
              'regret': None, 'relative_regret': None, 'response_text': text}
    if error is None and game == 'continuous_public_goods' and parsed[0] > p['endowment']:
        error = 'infeasible_action'
    if error is not None:
        result['parse_error'] = error
        return result
    optimal_payoff = truth['optimal_payoff']
    if game in DISCRETE_INDEX or game in ('colonel_blotto', 'congestion'):
        action = parsed
        best = action == (tuple(stored) if isinstance(stored, list) else stored)
        result['answer_form'] = 'discrete'
        exact_best = payoff(game, p, tuple(stored) if isinstance(stored, list) else stored)
    elif game in CONTINUOUS:
        exact = exact_optimum(game, p, stored)
        assert math.isclose(float(exact), stored, rel_tol=1e-12, abs_tol=1e-12)
        action = parsed[0]
        best = value_correct(parsed, exact)
        result['answer_form'] = 'decimal' if parsed[1] is not None else (
            'integer' if action.denominator == 1 else 'fraction')
        exact_best = payoff(game, p, exact)
    else:  # multi_product_pricing
        exact = exact_optimum(game, p, stored)
        assert all(math.isclose(float(e), s, rel_tol=1e-12) for e, s in zip(exact, stored))
        action = tuple(v for v, _ in parsed)
        best = all(value_correct(v, e) for v, e in zip(parsed, exact))
        forms = {'decimal' if pl is not None else 'integer' if v.denominator == 1 else 'fraction'
                 for v, pl in parsed}
        result['answer_form'] = forms.pop() if len(forms) == 1 else 'mixed'
        exact_best = payoff(game, p, exact)
    assert math.isclose(float(exact_best), optimal_payoff, rel_tol=1e-9, abs_tol=1e-9)
    value = payoff(game, p, action)
    regret = exact_best - value
    assert float(regret) >= -1e-9, (row['id'], action)
    result.update(valid=True, best_response=bool(best), payoff=float(value),
                  regret=max(0.0, float(regret)),
                  relative_regret=max(0.0, float(regret)) / abs(optimal_payoff) if optimal_payoff else None,
                  action=[float(x) for x in action] if isinstance(action, tuple) and game == 'multi_product_pricing'
                  else list(action) if isinstance(action, tuple) else
                  float(action) if isinstance(action, Fraction) else action)
    return result


def main(args):
    root = args.directory
    out_dir = args.output or root
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = json.loads((root/'sources.json').read_text())
    truths = {}
    for game, metadata in sources.items():
        data = (args.data_dir/f'{game}.jsonl').read_bytes()
        assert hashlib.sha256(data).hexdigest() == metadata['sha256'], f'dataset hash mismatch: {game}'
        for line in data.splitlines():
            r = json.loads(line); truths[r['id']] = r
    audit = json.loads((root/'audit.json').read_text())
    digest = hashlib.sha256()
    with (root/'responses.jsonl.gz').open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            digest.update(block)
    assert audit['complete'] and digest.hexdigest() == audit['responses_sha256']
    summaries = {g: {'total': 0, 'valid': 0, 'best_response': 0, 'finish_reasons': Counter(),
                     'parse_errors': Counter(), 'answer_forms': Counter(), 'regrets': [],
                     'relative_regrets': []} for g in sources}
    seen = set(); token_mismatches = []
    with gzip.open(root/'responses.jsonl.gz', 'rt') as f, (out_dir/'grades.jsonl').open('w') as out:
        for line in f:
            row = json.loads(line)
            if row.get('sample', 0) != args.sample:
                continue  # multi-sample files: grade one sample number at a time
            assert row['id'] not in seen and row['id'] in truths
            seen.add(row['id'])
            assert row['game'] == truths[row['id']]['game']
            choice = row['response']['choices'][0]
            if len(choice['logprobs']['content']) != row['response']['usage']['completion_tokens']:
                token_mismatches.append(row['id'])
            result = grade(row, truths[row['id']])
            out.write(json.dumps(result, allow_nan=False)+'\n')
            s = summaries[row['game']]
            s['total'] += 1; s['valid'] += result['valid']; s['best_response'] += result['best_response']
            s['finish_reasons'][result['finish_reason']] += 1
            if result['parse_error']:
                s['parse_errors'][result['parse_error']] += 1
            if result['valid']:
                s['answer_forms'][result['answer_form']] += 1
                s['regrets'].append(result['regret'])
                if result['relative_regret'] is not None:
                    s['relative_regrets'].append(result['relative_regret'])
    assert seen == set(truths)
    for game, s in summaries.items():
        s['accuracy'] = s['best_response']/s['total']
        s['not_best_response'] = s['total']-s['best_response']
        regrets = s.pop('regrets'); rel = s.pop('relative_regrets')
        s['mean_regret_valid'] = sum(regrets)/len(regrets) if regrets else None
        s['max_regret_valid'] = max(regrets) if regrets else None
        # Diagnostic only, not the label: share of all responses within a fractional payoff loss.
        s['relative_regret_at_most'] = {str(t): sum(x <= t for x in rel)/s['total']
                                        for t in (1e-6, 1e-4, 1e-2)}
    report = {'best_response_rule': __doc__.split('\n\n')[1].replace('\n', ' '),
              'invalid_answers_count_as_incorrect': True,
              'answer_parser': 'last explicit ANSWER line; Markdown/LaTeX presentation wrappers '
                               'removed (including \\frac); optional rounding annotation and '
                               'trailing period; ANWER typo and leading checkmark accepted',
              'data_dir': str(args.data_dir), 'sample': args.sample, 'responses_sha256': digest.hexdigest(),
              'token_count_usage_mismatch_ids': token_mismatches, 'games': summaries}
    (out_dir/'grading_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('directory', type=Path)
    p.add_argument('--data-dir', type=Path, default=Path('experiments/individual_optimality'))
    p.add_argument('--output', type=Path, help='Where to write grades (default: the directory)')
    p.add_argument('--sample', type=int, default=0, help='sample number to grade (0 = original)')
    main(p.parse_args())

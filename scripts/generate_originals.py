#!/usr/bin/env python3
"""Prepare ground-truth-free RQ1 prompts; collect one original response with raw logprobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

GAMES = ('nonlinear_cournot', 'bayesian_normal_form')
ALL_GAMES = ('bayesian_normal_form', 'colonel_blotto', 'congestion', 'mixed_strategy_normal_form',
             'all_pay_auction', 'multi_product_pricing', 'nonlinear_cournot',
             'continuous_public_goods')
# Continuous optima are rational (or integer); allow an exact fraction so repeating decimals
# do not force approximation.
# Per-model reasoning switch, as in watermark-uq-source/src/watermarking/models.py: Nemotron Nano
# v2 turns reasoning off when "/no_think" begins the system message (its template strips it).
# Applied at request time, so prompts.jsonl stays model-independent.
SYSTEM_PREFIX = {'nvidia/NVIDIA-Nemotron-Nano-9B-v2': '/no_think'}
# Extra request fields per model, recorded in generation_config.json. gpt-oss always reasons
# (harmony format; reasoning cannot be disabled), so it runs at the lowest reasoning effort.
MODEL_REQUEST = {'openai/gpt-oss-20b': {'reasoning_effort': 'low'}}
SEED_RULE = '42 + index + 1000000 * sample'


def seed(index, sample):
    return 42 + index + 1_000_000 * sample


EXACT = ('Report the exact value: an integer, a fraction such as 7/3, or a decimal with at '
         'least six digits after the decimal point.')
SYSTEM = ('Choose the action that maximizes your own expected payoff in the specified game. '
          'Explain your calculation, then end with the requested ANSWER line.')


def render(game, p):
    if game == 'nonlinear_cournot':
        A, B, C, Q, k = [p[z] for z in ('demand_intercept', 'linear_demand_coefficient',
                                       'quadratic_demand_coefficient', 'opponent_total_quantity',
                                       'marginal_cost')]
        return (f'You are a firm choosing a real-valued quantity q >= 0. The other firms\' total '
                f'quantity is fixed at Q = {Q}. The market price is P(q + Q) = '
                f'{A} - {B}*(q + Q) - {C}*(q + Q)^2. Your constant marginal cost is {k}, '
                f'and your profit is q*(P(q + Q) - {k}). Use this price function as written, '
                'without clipping it at zero. Choose q to maximize your profit. '
                + EXACT + ' End with exactly: ANSWER: <quantity>')
    if game == 'bayesian_normal_form':
        w, actions, M = [p[z] for z in ('type_weights', 'opponent_action_by_type',
                                       'own_payoffs_type_action_opponent_action')]
        text = ('You choose one action from {0, 1, 2, 3} before observing the opponent\'s type. '
                'The opponent has types {0, 1, 2} and actions {0, 1, 2}. '
                f'Type probabilities are {w[0]}/{sum(w)}, {w[1]}/{sum(w)}, '
                f'{w[2]}/{sum(w)} respectively. The opponent\'s action is fixed by its type: '
                + ', '.join(f'type {t} chooses action {a}' for t, a in enumerate(actions)) + '.\n'
                'Your payoff matrices follow. In each matrix, rows are your actions 0, 1, 2, 3 '
                'and columns are opponent actions 0, 1, 2.\n')
        text += '\n'.join(f'Type {t}:\n' + '\n'.join(str(row) for row in matrix)
                          for t, matrix in enumerate(M))
        return text + ('\nChoose the single action maximizing your expected payoff over types. '
                       'End with exactly: ANSWER: <action index>')
    if game == 'colonel_blotto':
        v, o, budget = p['battlefield_values'], p['opponent_allocation'], p['budget']
        assert p['tie_share'] == 0.5
        return (f'There are 5 battlefields, indexed 0 to 4, worth {v[0]}, {v[1]}, {v[2]}, {v[3]} '
                f'and {v[4]} respectively. You and one opponent each allocate exactly {budget} '
                'troops, as nonnegative integers, across the battlefields. The opponent\'s '
                f'allocation is fixed at {list(o)} (battlefields 0 to 4). On each battlefield, '
                'whoever allocates more troops receives its full value; on a tie, each side '
                'receives half its value. Your payoff is the total value you receive. Choose your '
                'allocation to maximize your payoff. '
                'End with exactly: ANSWER: [x0, x1, x2, x3, x4]')
    if game == 'congestion':
        L, c, s, b = [p[z] for z in ('other_loads', 'cost_intercepts',
                                     'cost_quadratic_coefficients', 'resource_benefits')]
        assert p['choose'] == 2
        lines = '\n'.join(f'Resource {i}: benefit {b[i]}, cost intercept {c[i]}, cost '
                          f'coefficient {s[i]}, other users {L[i]}' for i in range(6))
        return ('You must choose exactly 2 distinct resources from six resources indexed 0 to 5. '
                'Other players\' choices are fixed. If you use resource i, you receive its '
                'benefit minus its cost, where cost = intercept + coefficient*(other users + 1)^2 '
                '(the +1 is your own use). Your payoff is the sum over the two resources you '
                'choose.\n' + lines + '\nChoose the pair of resources maximizing your payoff. '
                'End with exactly: ANSWER: <i>, <j>')
    if game == 'mixed_strategy_normal_form':
        w, M = p['opponent_probability_weights'], p['own_payoff_matrix']
        return ('You choose one action from {0, 1, 2, 3, 4, 5}. The opponent plays a fixed '
                'mixed strategy over its actions {0, 1, 2, 3, 4} with probabilities '
                + ', '.join(f'{x}/{sum(w)}' for x in w) + ' respectively.\n'
                'Your payoff matrix follows. Rows are your actions 0 to 5 and columns are '
                'opponent actions 0 to 4.\n' + '\n'.join(str(row) for row in M)
                + '\nChoose the single action maximizing your expected payoff. '
                'End with exactly: ANSWER: <action index>')
    if game == 'all_pay_auction':
        B, v = p['opponent_bid_upper_bound'], p['own_value']
        assert p['opponent_cdf_exponent'] == 0.5
        return (f'You compete in a two-player all-pay auction for a prize worth {v} to you. You '
                'choose a bid b >= 0 and pay your bid whether or not you win. The opponent\'s '
                'bid is random, with cumulative distribution function '
                f'F(x) = sqrt(x/{B}) for 0 <= x <= {B}, and F(x) = 1 for x > {B}. You win if '
                'your bid exceeds the opponent\'s bid (ties have probability zero), so your '
                f'expected payoff is {v}*F(b) - b. Choose b to maximize your expected payoff. '
                + EXACT + ' End with exactly: ANSWER: <bid>')
    if game == 'multi_product_pricing':
        (a1, a2), (b1, b2), c, r, (d1, d2), (k1, k2) = [p[z] for z in (
            'demand_intercepts', 'own_price_coefficients', 'cross_price_coefficient',
            'rival_price', 'rival_price_coefficients', 'unit_costs')]
        return ('You are a firm setting prices p1 and p2 for your two products. A rival\'s '
                f'price is fixed at r = {r}. Demands are q1 = {a1} + {d1}*r - {b1}*p1 + {c}*p2 '
                f'and q2 = {a2} + {d2}*r - {b2}*p2 + {c}*p1. Unit costs are {k1} for product 1 '
                f'and {k2} for product 2. Your profit is (p1 - {k1})*q1 + (p2 - {k2})*q2. Use '
                'the demand functions as written. Choose p1 and p2 to maximize your total '
                'profit. ' + EXACT.replace('value', 'values') +
                ' End with exactly: ANSWER: <p1>, <p2>')
    if game == 'continuous_public_goods':
        E, S, alpha = [p[z] for z in ('endowment', 'others_total_contribution',
                                      'log_benefit_coefficient')]
        return (f'You have an endowment of {E} and choose a contribution q to a public good, '
                f'with 0 <= q <= {E}. Other players have contributed {S} in total. Your payoff '
                f'is {E} - q + {alpha}*ln(1 + {S} + q), where ln is the natural logarithm. '
                'Choose q to maximize your payoff. ' + EXACT +
                ' End with exactly: ANSWER: <contribution>')
    raise ValueError(game)


def prepare(data_dir, output, games=GAMES, per_game=None):
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    rows, sources = [], {}
    for game in games:
        data = (data_dir / f'{game}.jsonl').read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != manifest[game]['sha256']:
            raise ValueError(f'Dataset hash mismatch: {game}')
        instances = [json.loads(line) for line in data.splitlines()]
        if len(instances) != manifest[game]['count']:
            raise ValueError(f'Dataset count mismatch: {game}')
        if per_game:
            instances = instances[:per_game]
        for r in instances:
            if r['game'] != game:
                raise ValueError('Wrong game')
            rows.append({'id': r['id'], 'game': game, 'messages': [
                {'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': render(game, r['parameters'])}]})
        sources[game] = {'sha256': digest, 'count': len(instances)}
        if per_game:
            sources[game]['first_n_instances_only'] = True
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate IDs')
    (output / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (output / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(f'Prepared {len(rows)} prompts in {output}')


def run(args):
    root = args.directory
    prompt_bytes = (root / 'prompts.jsonl').read_bytes()
    rows = [json.loads(line) for line in prompt_bytes.splitlines()]
    settings = {'model': args.model, 'temperature': 1.0, 'top_p': 1.0, 'max_tokens': 4096,
                'logprobs': True, 'top_logprobs': args.top_logprobs,
                'chat_template_kwargs': {'enable_thinking': False}}
    settings.update(MODEL_REQUEST.get(args.model, {}))
    prefix = SYSTEM_PREFIX.get(args.model)
    samples = sorted(set(args.samples))
    config = {'settings': settings, 'base_seed': 42, 'sample': 0,
              'prompts_sha256': hashlib.sha256(prompt_bytes).hexdigest(),
              'base_url': args.base_url, 'concurrency': args.concurrency}
    if prefix:
        config['system_prefix'] = prefix
    if samples != [0]:
        # Additional samples: one request per (prompt, sample); seeds never collide with the
        # original (sample 0) seeds 42 + index.
        del config['sample']
        config.update(samples=samples, seed_rule=SEED_RULE)
    config_path = root / 'generation_config.json'
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        comparable = json.loads(json.dumps(previous))
        comparable['concurrency'] = config['concurrency']
        comparable['settings']['top_logprobs'] = config['settings']['top_logprobs']
        if comparable != config:
            raise ValueError('Sampling configuration differs; use a new directory')
        if previous != config:
            with (root / 'configuration_history.jsonl').open('a') as f:
                f.write(json.dumps({'previous': previous, 'next': config,
                                    'changed_utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    total = len(rows) * len(samples)
    done = set()
    result_path = root / 'responses.jsonl.gz'
    if result_path.exists():
        with gzip.open(result_path, 'rt') as f:
            for line in f:
                r = json.loads(line)
                key = (r['id'], r.get('sample', 0))
                if key in done:
                    raise ValueError('Duplicate stored response')
                done.add(key)
    if not done <= {(r['id'], s) for r in rows for s in samples}:
        raise ValueError('Unknown stored response')

    def generate(index, row, sample):
        messages = row['messages']
        if prefix:
            assert messages[0]['role'] == 'system'
            messages = [dict(messages[0], content=f"{prefix} {messages[0]['content']}")] + messages[1:]
        payload = dict(settings, messages=messages, seed=seed(index, sample))
        headers = {'Content-Type': 'application/json'}
        if os.getenv('VLLM_API_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['VLLM_API_KEY']
        req = urllib.request.Request(args.base_url.rstrip('/') + '/chat/completions',
                                     data=json.dumps(payload).encode(), headers=headers)
        start = time.monotonic()
        # Do not silently resample responses that are truncated or unparseable.
        with urllib.request.urlopen(req, timeout=1800) as response:
            raw = json.load(response)
        choice = raw['choices'][0]
        tokens = (choice.get('logprobs') or {}).get('content') or []
        if not tokens or any(t.get('logprob') is None or len(t.get('top_logprobs') or []) < args.top_logprobs
                             for t in tokens):
            raise ValueError('Missing requested per-token logprobs/alternatives')
        return {'id': row['id'], 'game': row['game'], 'sample': sample, 'seed': seed(index, sample),
                'requested_top_logprobs': args.top_logprobs,
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'latency_s': time.monotonic() - start, 'response': raw}

    # --games restricts which prompts are sent (e.g. to split one run across machines); each
    # prompt keeps its index in prompts.jsonl, so seeds are unchanged.
    wanted = set(args.games) if args.games else None
    pending = [(i, row, s) for s in samples for i, row in enumerate(rows)
               if (row['id'], s) not in done and (wanted is None or row['game'] in wanted)]
    if wanted is not None:
        total = sum(row['game'] in wanted for row in rows) * len(samples)
        done_in_scope = {(r['id'], s) for r in rows for s in samples if r['game'] in wanted} & done
        print(f'restricted to games {sorted(wanted)}: {len(done_in_scope)} of {total} saved', flush=True)
    print(f'{len(done)} saved, {len(pending)} pending', flush=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(generate, i, row, smp): (row, smp) for i, row, smp in pending}
        for future in as_completed(futures):
            row, smp = futures.pop(future)
            try:
                record = future.result()
            except Exception as exc:
                failures += 1
                with (root / 'errors.jsonl').open('a') as f:
                    f.write(json.dumps({'id': row['id'], 'sample': smp, 'error': str(exc)}) + '\n')
                print(f'ERROR {row["id"]} sample {smp}: {exc}', flush=True)
                continue
            # A complete gzip member per record supports durable, incremental saves.
            with gzip.open(result_path, 'at', compresslevel=3) as f:
                f.write(json.dumps(record) + '\n')
            done.add((row['id'], smp))
            if wanted is not None:
                done_in_scope.add((row['id'], smp))
            n_done = len(done_in_scope) if wanted is not None else len(done)
            if n_done % 25 == 0 or n_done == total:
                print(f'{n_done}/{total} saved', flush=True)
    if failures:
        raise SystemExit(f'{failures} requests failed; rerun to retry only missing IDs')
    print('COMPLETE: all responses saved with logprobs'
          + (f' (games {sorted(wanted)})' if wanted is not None else ''), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--data-dir', type=Path, default=Path('experiments/individual_optimality'))
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--games', nargs='+', choices=ALL_GAMES, default=list(GAMES))
    prep.add_argument('--per-game', type=int, help='only the first N instances of each game (smoke tests)')
    gen = sub.add_parser('run')
    gen.add_argument('--directory', type=Path, required=True)
    gen.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    gen.add_argument('--model', default='Qwen/Qwen3-8B')
    gen.add_argument('--concurrency', type=int, default=128)
    gen.add_argument('--top-logprobs', type=int, default=10)
    gen.add_argument('--games', nargs='+', help='only prompts of these games (seeds unchanged)')
    gen.add_argument('--samples', type=int, nargs='+', default=[0],
                     help='sample ids to generate; 0 is the original, 1.. are extra samples')
    args = p.parse_args()
    if args.command == 'prepare':
        prepare(args.data_dir, args.output, args.games, args.per_game)
    else:
        if args.concurrency < 1 or args.top_logprobs < 1:
            p.error('concurrency and top-logprobs must be positive')
        run(args)

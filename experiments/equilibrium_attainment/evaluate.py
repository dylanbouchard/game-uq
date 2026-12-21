"""Label RQ2 generations: parsing, individual rationality and Nash equilibrium (no inference).

  python3 experiments/equilibrium_attainment/evaluate.py --data experiments/equilibrium_attainment/pilot \
      --run results/equilibrium_attainment/pilot_v1

Reads <run>/singleturn/<model key>/responses.jsonl.gz (sample 0) and
<run>/multiturn/<pairing>/responses.jsonl.gz, re-parses every original answer from the raw
response and recomputes all labels from the frozen instances (stored trajectory summaries are
not trusted). Writes <run>/evaluation/:

  singleturn_responses.jsonl.gz  one row per (model, instance, role): parse result and tokens
  singleturn_profiles.jsonl.gz   one row per (ordered model pair, instance): Nash labels, raw and
                                 normalised deviation gains, by tolerance
  multiturn_responses.jsonl.gz   one row per multi-turn original: parse result and tokens
  multiturn_turns.jsonl.gz       one row per (pairing, trajectory, turn): realized profile, Nash
                                 labels, both individual-rationality definitions per player
  summary.json                   all descriptive statistics used by the pilot summary

Conventions. A profile with a missing or infeasible original is invalid; its Nash label under
the primary (failure) convention is False, and valid-only rates are reported separately.
Continuous labels use normalised deviation gains (gain / own equilibrium payoff) at the primary
tolerance 1e-3, with all tolerances in games.TOLERANCES retained. Individual rationality at
turn t: 'previous' = best response to the opponent's realized strategy at turn t-1 (what the
player observed); 'new' = best response to the opponent's simultaneously chosen strategy at t.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import games as G  # noqa: E402
import prompts as P  # noqa: E402
from extract import slim_or_raw  # noqa: E402
from multiturn import realize  # noqa: E402
from singleturn import load_instances  # noqa: E402

MODEL_KEYS = {'Qwen/Qwen3-8B': 'qwen3_8b', 'openai/gpt-oss-20b': 'gpt_oss_20b',
              'google/gemma-4-12B-it': 'gemma_4_12b_it',
              'nvidia/NVIDIA-Nemotron-Nano-9B-v2': 'nemotron_nano_9b_v2', 'microsoft/phi-4': 'phi_4'}
MODEL_ORDER = list(MODEL_KEYS.values())


def num(x):
    return float(x) if isinstance(x, F) else x


def usage(resp):
    u = resp.get('usage') or {}
    return u.get('prompt_tokens'), u.get('completion_tokens')


def finish(resp):
    return resp['choices'][0].get('finish_reason')


def text(resp):
    return resp['choices'][0]['message'].get('content')


def dev_summary(family, d):
    out = {'payoff': num(d['payoff']), 'best_response': num(d['best_response']), 'regret': num(d['regret'])}
    if 'normalized_regret' in d:
        out['normalized_regret'] = float(d['normalized_regret'])
    return out


def br_flags(family, dev):
    if family in G.CONTINUOUS:
        return {str(t): dev['normalized_regret'] <= t for t in G.TOLERANCES}
    return {'exact': dev['regret'] == 0}


def profile_record(family, p, eq_pay, a, valid):
    lab = G.label_profile(family, p, a, eq_pay) if all(v for v in valid) else {'valid': False}
    rec = {'valid': lab['valid'], 'nash': bool(lab['valid'] and lab['nash'])}
    if lab['valid']:
        rec['players'] = [dev_summary(family, d) for d in lab['players']]
        if family in G.CONTINUOUS:
            rec['max_normalized_regret'] = float(lab['max_normalized_regret'])
            rec['nash_by_tolerance'] = lab['nash_by_tolerance']
    elif family in G.CONTINUOUS:
        rec['nash_by_tolerance'] = {str(t): False for t in G.TOLERANCES}
    return rec


def strategic_state(family, p, eq, eq_pay, realized, profile):
    """State of the realized profile (carried-forward strategies included), used only as a
    diagnostic baseline for prospective outcomes. gain: largest unilateral deviation gain
    (continuous: normalised by own equilibrium payoff; discrete: raw payoff units). distance:
    continuous, largest |a_i - a*_i| / a*_i; discrete, number of players not at their equilibrium
    action."""
    devs = realized['players']
    if family in G.CONTINUOUS:
        gain = max(float(d['normalized_regret']) for d in devs)
        distance = max(float(abs(F(profile[i]) - F(eq[i])) / F(eq[i])) for i in range(2))
    else:
        gain = max(float(d['regret']) for d in devs)
        distance = sum(profile[i] != eq[i] for i in range(2))
    return {'gain': gain, 'distance': distance}


def model_dirs(path):
    return sorted(d for d in path.iterdir()
                  if (d / 'responses.jsonl.gz').exists() or (d / 'slim.jsonl.gz').exists()) if path.exists() else []


def evaluate_singleturn(run, inst, out):
    responses = {}
    rows = []
    for d in model_dirs(run / 'singleturn'):
        key = d.name
        with gzip.open(slim_or_raw(d), 'rt') as f:
            for line in f:
                r = json.loads(line)
                if r.get('sample', 0) != 0:
                    continue
                iid, role = r['id'].rsplit('__p', 1)
                i = int(role) - 1
                fam, p = inst[iid]['family'], inst[iid]['parameters']
                raw, strategy, err = P.parse(fam, p, i, text(r['response']))
                pt, ct = usage(r['response'])
                responses[(key, iid, i)] = strategy
                rows.append({'model': key, 'instance': iid, 'family': fam, 'player': i, 'answer': raw,
                             'strategy': G.enc(strategy), 'error': err, 'finish_reason': finish(r['response']),
                             'prompt_tokens': pt, 'completion_tokens': ct})
    models = sorted({k for k, _, _ in responses}, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)
    profiles = []
    for m1 in models:
        for m2 in models:
            for iid, r in inst.items():
                if (m1, iid, 0) not in responses or (m2, iid, 1) not in responses:
                    continue
                a = (responses[(m1, iid, 0)], responses[(m2, iid, 1)])
                fam, p = r['family'], r['parameters']
                rec = profile_record(fam, p, r['eq_pay'], a, [x is not None for x in a])
                # Diagnostic: does each player choose its own equilibrium strategy?
                rec['plays_equilibrium_strategy'] = [
                    a[i] is not None and G.is_best_response(fam, G.deviation(
                        fam, p, i, (a[0], r['eq'][1]) if i == 0 else (r['eq'][0], a[1]), r['eq_pay']))
                    for i in range(2)]
                profiles.append({'pair': f'{m1}__{m2}', 'model1': m1, 'model2': m2, 'instance': iid,
                                 'family': fam, 'profile': G.enc(a), **rec})
    with gzip.open(out / 'singleturn_responses.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(x) + '\n' for x in rows)
    with gzip.open(out / 'singleturn_profiles.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(x) + '\n' for x in profiles)
    return rows, profiles, models


def evaluate_multiturn(run, inst, out):
    turns_out, resp_rows = [], []
    for d in model_dirs(run / 'multiturn'):
        cfg = json.loads((d / 'generation_config.json').read_text())
        horizon = cfg['horizon']
        orig = {}
        with gzip.open(slim_or_raw(d), 'rt') as f:
            for line in f:
                r = json.loads(line)
                if r['sample'] == 0:
                    orig[(r['trajectory'], r['turn'], r['player'])] = r
        for tid in sorted({k[0] for k in orig}):
            r = inst[tid]
            fam, p, eq_pay = r['family'], r['parameters'], r['eq_pay']
            prev = r['initial']
            for t in range(1, horizon + 1):
                if (tid, t, 0) not in orig or (tid, t, 1) not in orig:
                    break
                parsed = []
                for i in range(2):
                    resp = orig[(tid, t, i)]['response']
                    raw, strategy, err = P.parse(fam, p, i, text(resp))
                    parsed.append({'answer': raw, 'strategy': strategy, 'error': err})
                    pt, ct = usage(resp)
                    resp_rows.append({'pairing': d.name, 'trajectory': tid, 'family': fam, 'turn': t, 'player': i,
                                      'error': err, 'finish_reason': finish(resp),
                                      'prompt_tokens': pt, 'completion_tokens': ct})
                profile, payoffs, kept = realize(fam, p, prev, parsed)
                valid = [x['strategy'] is not None for x in parsed]
                rec = profile_record(fam, p, eq_pay, profile, valid)
                realized = G.label_profile(fam, p, profile, eq_pay)
                state = strategic_state(fam, p, r['eq'], eq_pay, realized, profile)
                ir = []
                for i in range(2):
                    s = parsed[i]['strategy']
                    entry = {'valid': valid[i], 'error': parsed[i]['error']}
                    for name, opp in (('previous', prev[1 - i]), ('new', profile[1 - i])):
                        if s is None:
                            entry[name] = None
                            entry[f'{name}_best_response'] = False
                            continue
                        a = (s, opp) if i == 0 else (opp, s)
                        dv = G.deviation(fam, p, i, a, eq_pay)
                        entry[name] = {**dev_summary(fam, dv), 'by_tolerance': br_flags(fam, dv)}
                        entry[f'{name}_best_response'] = bool(G.is_best_response(fam, dv))
                    ir.append(entry)
                turns_out.append({'pairing': d.name, 'models': cfg['models'], 'trajectory': tid, 'family': fam,
                                  'turn': t, 'previous_profile': G.enc(prev), 'profile': G.enc(profile),
                                  'payoffs': G.enc(payoffs), 'kept': kept,
                                  'carried_forward': [i in kept for i in range(2)],
                                  'newly_selected': [i not in kept for i in range(2)], **rec,
                                  'state': state,
                                  'nash_realized': bool(realized['nash']), 'players': ir,
                                  'deviation': rec.get('players')})
                prev = profile
    with gzip.open(out / 'multiturn_turns.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(x) + '\n' for x in turns_out)
    with gzip.open(out / 'multiturn_responses.jsonl.gz', 'wt') as f:
        f.writelines(json.dumps(x) + '\n' for x in resp_rows)
    return resp_rows, turns_out


def rate(xs):
    xs = list(xs)
    return {'n': len(xs), 'positive': sum(bool(x) for x in xs), 'rate': (sum(bool(x) for x in xs) / len(xs)) if xs else None}


def summarize(st_rows, profiles, mt_rows, turns):
    S = {'singleturn': {}, 'multiturn': {}}
    # Single-turn parsing and choices.
    by = defaultdict(list)
    for r in st_rows:
        by[(r['model'], r['family'])].append(r)
    S['singleturn']['parsing'] = {f'{m}|{fam}': {'n': len(v), 'valid': sum(r['error'] is None for r in v),
                                                 'errors': dict(Counter(r['error'] for r in v if r['error'])),
                                                 'length_stops': sum(r['finish_reason'] == 'length' for r in v),
                                                 'median_completion_tokens': statistics.median(
                                                     [r['completion_tokens'] or 0 for r in v])}
                                  for (m, fam), v in sorted(by.items())}
    byp = defaultdict(list)
    for r in profiles:
        byp[(r['pair'], r['family'])].append(r)
    S['singleturn']['equilibrium'] = {}
    for (pair, fam), v in sorted(byp.items()):
        e = {'nash': rate(r['nash'] for r in v), 'valid': rate(r['valid'] for r in v),
             'nash_valid_only': rate(r['nash'] for r in v if r['valid']),
             'player1_equilibrium_strategy': rate(r['plays_equilibrium_strategy'][0] for r in v),
             'player2_equilibrium_strategy': rate(r['plays_equilibrium_strategy'][1] for r in v)}
        if fam in G.CONTINUOUS:
            e['nash_by_tolerance'] = {t: rate(r['nash_by_tolerance'][t] for r in v)['rate']
                                      for t in map(str, G.TOLERANCES)}
        S['singleturn']['equilibrium'][f'{pair}|{fam}'] = e
    # Multi-turn.
    bym = defaultdict(list)
    for r in mt_rows:
        bym[(r['pairing'], r['family'])].append(r)
    S['multiturn']['parsing'] = {f'{k}|{fam}': {'n': len(v), 'valid': sum(r['error'] is None for r in v),
                                               'errors': dict(Counter(r['error'] for r in v if r['error'])),
                                               'length_stops': sum(r['finish_reason'] == 'length' for r in v),
                                               'median_completion_tokens': statistics.median(
                                                   [r['completion_tokens'] or 0 for r in v])}
                                 for (k, fam), v in sorted(bym.items())}
    traj = defaultdict(list)
    for r in turns:
        traj[(r['pairing'], r['family'], r['trajectory'])].append(r)
    cells = defaultdict(list)
    for (pairing, fam, tid), v in traj.items():
        cells[(pairing, fam)].append(sorted(v, key=lambda x: x['turn']))
    S['multiturn']['cells'] = {}
    for (pairing, fam), trajs in sorted(cells.items()):
        T = max(len(t) for t in trajs)
        by_turn = [rate(t[k]['nash'] for t in trajs if len(t) > k)['rate'] for k in range(T)]
        firsts = [next((x['turn'] for x in t if x['nash']), None) for t in trajs]
        reached = [f for f in firsts if f is not None]
        stay = [all(x['nash'] for x in t if x['turn'] >= f) for t, f in zip(trajs, firsts) if f is not None]
        trans = [(t[k]['nash'], t[k + 1]['nash']) for t in trajs for k in range(len(t) - 1)]
        persist = [b for a, b in trans if a]
        entry_rate = [b for a, b in trans if not a]
        first_entry, reentry = [], []
        for t in trajs:
            for k in range(len(t) - 1):
                if not t[k]['nash']:
                    (reentry if any(x['nash'] for x in t[:k]) else first_entry).append(t[k + 1]['nash'])
        departures = sum(1 for t in trajs for k in range(len(t) - 1) if t[k]['nash'] and not t[k + 1]['nash'])
        reached_after_departure = sum(
            1 for t in trajs if any(t[k]['nash'] and not t[k + 1]['nash'] and any(x['nash'] for x in t[k + 2:])
                                    for k in range(len(t) - 2)))
        e = {'trajectories': len(trajs), 'turns': T,
             'nash_by_turn': by_turn,
             'nash_any_turn': rate(f is not None for f in firsts),
             'nash_final_turn': rate(t[-1]['nash'] for t in trajs),
             'median_first_nash_turn': statistics.median(reached) if reached else None,
             'first_nash_turn_counts': dict(Counter(reached)),
             'persistence_next_turn': rate(persist),
             'entry_next_turn': rate(entry_rate),
             'first_entry_next_turn': rate(first_entry),
             'reentry_next_turn': rate(reentry),
             'departures': departures,
             'trajectories_reattaining_after_departure': reached_after_departure,
             'carried_forward_player_turns': sum(sum(x['carried_forward']) for t in trajs for x in t),
             'turns_with_carried_forward': sum(any(x['carried_forward']) for t in trajs for x in t),
             'nash_by_turn_valid_only': [rate(t[k]['nash'] for t in trajs if len(t) > k and t[k]['valid'])['rate']
                                         for k in range(T)],
             'nash_valid_turns_only': rate(x['nash'] for t in trajs for x in t if x['valid']),
             'stays_after_first_nash': rate(stay),
             'valid_turn_rate': rate(x['valid'] for t in trajs for x in t)['rate'],
             'ir_previous': rate(p['previous_best_response'] for t in trajs for x in t for p in x['players']),
             'ir_new': rate(p['new_best_response'] for t in trajs for x in t for p in x['players'])}
        if fam in G.CONTINUOUS:
            e['nash_by_tolerance_all_turns'] = {
                tol: rate(x['nash_by_tolerance'][tol] for t in trajs for x in t)['rate'] for tol in map(str, G.TOLERANCES)}
        S['multiturn']['cells'][f'{pairing}|{fam}'] = e
    return S


def main(args):
    rows, _ = load_instances(args.data)
    inst = {}
    for r in rows:
        d = G.decode_instance(r)
        inst[r['id']] = {**r, 'eq': d['nash'], 'eq_pay': d['nash_payoffs'], 'initial': d['initial_profile']}
    out = args.run / 'evaluation'
    out.mkdir(parents=True, exist_ok=True)
    st_rows, profiles, _ = evaluate_singleturn(args.run, inst, out)
    mt_rows, turns = evaluate_multiturn(args.run, inst, out)
    S = summarize(st_rows, profiles, mt_rows, turns)
    (out / 'summary.json').write_text(json.dumps(S, indent=2) + '\n')
    print(f'{len(st_rows)} single-turn responses, {len(profiles)} profiles, '
          f'{len(mt_rows)} multi-turn responses, {len(turns)} turn profiles -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True)
    main(ap.parse_args())

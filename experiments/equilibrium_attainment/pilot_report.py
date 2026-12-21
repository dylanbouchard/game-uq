"""Write the RQ2 pilot summary tables and the full-experiment inference estimate.

  python3 experiments/equilibrium_attainment/pilot_report.py --run results/equilibrium_attainment/pilot_v1

Reads <run>/evaluation/{summary.json, singleturn_responses.jsonl.gz, multiturn_responses.jsonl.gz,
multiturn_turns.jsonl.gz, auroc_macro.json (optional)}. Writes
<run>/evaluation/pilot_tables.md. Throughputs for the estimate are the saturated generation rates
measured in the RQ1 runs on the same A100 80 GB pod (tokens/s, all requests concurrent).
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import games as G  # noqa: E402
from evaluate import MODEL_ORDER  # noqa: E402

NAMES = {'qwen3_8b': 'Qwen3-8B', 'gpt_oss_20b': 'gpt-oss-20b', 'gemma_4_12b_it': 'Gemma-4-12B',
         'nemotron_nano_9b_v2': 'Nemotron-9B', 'phi_4': 'Phi-4'}
THROUGHPUT = {'qwen3_8b': 4800, 'gpt_oss_20b': 8150, 'gemma_4_12b_it': 2650,
              'nemotron_nano_9b_v2': 3000, 'phi_4': 4200}
POD_PER_HOUR = 2.19
FULL = {'instances_per_family': 1000, 'samples': 6, 'turns': 10}


def pct(x):
    return '—' if x is None else f'{100 * x:.1f}%'


def read(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def order(keys):
    return sorted(keys, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)


def main(args):
    ev = args.run / 'evaluation'
    S = json.loads((ev / 'summary.json').read_text())
    st_rows = read(ev / 'singleturn_responses.jsonl.gz')
    turns = read(ev / 'multiturn_turns.jsonl.gz') if (ev / 'multiturn_turns.jsonl.gz').exists() else []
    models = order({r['model'] for r in st_rows})
    fams = list(G.FAMILIES)
    L = ['# RQ2 pilot tables (generated)', '']

    L += ['## Parsing: valid original answers', '',
          '| Model | ' + ' | '.join(f'{f} (single)' for f in fams) + ' | ' + ' | '.join(f'{f} (multi)' for f in fams) + ' |',
          '|---|' + '---:|' * (2 * len(fams))]
    for m in models:
        cells = []
        for f in fams:
            e = S['singleturn']['parsing'].get(f'{m}|{f}')
            cells.append(pct(e['valid'] / e['n']) if e else '—')
        for f in fams:
            e = S['multiturn']['parsing'].get(f'{m}__{m}|{f}')
            cells.append(pct(e['valid'] / e['n']) if e else '—')
        L.append(f'| {NAMES.get(m, m)} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Most common errors:', '']
    for scope in ('singleturn', 'multiturn'):
        for key, e in S[scope]['parsing'].items():
            if e['errors']:
                L.append(f"- {scope} {key}: {e['errors']}, length stops {e['length_stops']}")
    L.append('')

    L += ['## Single-turn: Nash equilibrium rate (primary criterion, failure convention)', '',
          'Rows: Player 1 model; columns: Player 2 model.', '']
    for f in fams:
        L += [f'### {f}', '', '| P1 \\ P2 | ' + ' | '.join(NAMES.get(m, m) for m in models) + ' |',
              '|---|' + '---:|' * len(models)]
        for m1 in models:
            L.append(f'| {NAMES.get(m1, m1)} | ' + ' | '.join(
                pct((S['singleturn']['equilibrium'].get(f'{m1}__{m2}|{f}') or {}).get('nash', {}).get('rate'))
                for m2 in models) + ' |')
        L.append('')
    L += ['### Single-turn: share choosing their own equilibrium strategy, by role', '',
          '| Model | ' + ' | '.join(f'{f} P1 | {f} P2' for f in fams) + ' |', '|---|' + '---:|' * (2 * len(fams))]
    for m in models:
        cells = []
        for f in fams:
            e = S['singleturn']['equilibrium'].get(f'{m}__{m}|{f}')
            cells += [pct(e['player1_equilibrium_strategy']['rate']), pct(e['player2_equilibrium_strategy']['rate'])] if e else ['—', '—']
        L.append(f'| {NAMES.get(m, m)} | ' + ' | '.join(cells) + ' |')
    L.append('')
    L += ['### Single-turn tolerance sensitivity (continuous families, mean over the 25 pairs)', '',
          '| Family | ' + ' | '.join(f'eps={t}' for t in map(str, G.TOLERANCES)) + ' |', '|---|' + '---:|' * len(G.TOLERANCES)]
    for f in G.CONTINUOUS:
        es = [e for k, e in S['singleturn']['equilibrium'].items() if k.endswith(f'|{f}')]
        L.append(f'| {f} | ' + ' | '.join(pct(statistics.mean(e['nash_by_tolerance'][t] for e in es))
                                          for t in map(str, G.TOLERANCES)) + ' |')
    L.append('')

    if S['multiturn']['cells']:
        L += ['## Multi-turn self-play', '',
              '| Model | Family | Nash by turn 1→10 | Any turn | Turn 10 | Median first | Persistence | Stays | IR previous | IR new | Valid turns |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for key, e in S['multiturn']['cells'].items():
            pairing, f = key.split('|')
            m = pairing.split('__')[0]
            L.append(f"| {NAMES.get(m, m)} | {f} | {' '.join(f'{100 * x:.0f}' for x in e['nash_by_turn'])} | "
                     f"{pct(e['nash_any_turn']['rate'])} | {pct(e['nash_final_turn']['rate'])} | "
                     f"{e['median_first_nash_turn'] if e['median_first_nash_turn'] is not None else '—'} | "
                     f"{pct(e['persistence_next_turn']['rate'])} (n={e['persistence_next_turn']['n']}) | "
                     f"{pct(e['stays_after_first_nash']['rate'])} | {pct(e['ir_previous']['rate'])} | "
                     f"{pct(e['ir_new']['rate'])} | {pct(e['valid_turn_rate'])} |")
        L += ['', 'Nash by turn in percent. Persistence = P(Nash at t+1 | Nash at t); Stays = share of '
              'trajectories that remain at Nash every turn after first reaching it.', '',
              '### Multi-turn tolerance sensitivity (all turns)', '',
              '| Model | Family | ' + ' | '.join(f'eps={t}' for t in map(str, G.TOLERANCES)) + ' |',
              '|---|---|' + '---:|' * len(G.TOLERANCES)]
        for key, e in S['multiturn']['cells'].items():
            if 'nash_by_tolerance_all_turns' in e:
                pairing, f = key.split('|')
                m = pairing.split('__')[0]
                L.append(f'| {NAMES.get(m, m)} | {f} | ' + ' | '.join(
                    pct(e['nash_by_tolerance_all_turns'][t]) for t in map(str, G.TOLERANCES)) + ' |')
        L.append('')

    macro = ev / 'auroc_macro.json'
    if macro.exists():
        M = json.loads(macro.read_text())['macro']
        L += ['## White-box joint-AUROC preview (pipeline check only; originals, no sampling scorers)', '',
              'Macro AUROC over cells (families × model pairs) with 95% cluster-bootstrap intervals.', '',
              '| Outcome | Scorer | ' + ' | '.join(['pct:c1', 'pct:c2', 'pct:min', 'pct:mean', 'pct:product']) + ' | cells |',
              '|---|---|' + '---:|' * 6]
        idx = {(x['outcome'], x['scorer'], x['score']): x for x in M}
        for outcome in ['rq2a', 'rq2b', 'rq2c_next', 'rq2c_within']:
            for scorer in ['lnsp', 'negent_min', 'sp']:
                row = [idx.get((outcome, scorer, k)) for k in ['pct:c1', 'pct:c2', 'pct:min', 'pct:mean', 'pct:product']]
                if not any(row):
                    continue
                L.append(f'| {outcome} | {scorer} | ' + ' | '.join(
                    f"{x['auroc']:.3f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]" if x and x['ci95'] else '—' for x in row)
                    + f" | {next((x['cells'] for x in row if x), '—')} |")
        for outcome in ['ir_previous', 'ir_new']:
            for scorer in ['lnsp', 'negent_min']:
                x = idx.get((outcome, scorer, 'pct'))
                if x and x['ci95']:
                    L.append(f"| {outcome} (individual) | {scorer} | {x['auroc']:.3f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] | | | | | {x['cells']} |")
        L.append('')

    # Token usage and full-experiment estimate.
    tok = defaultdict(lambda: {'single': [], 'multi': [], 'multi_prompt': []})
    for r in st_rows:
        tok[r['model']]['single'].append(r['completion_tokens'] or 0)
    mr = ev / 'multiturn_responses.jsonl.gz'
    for r in (read(mr) if mr.exists() else []):
        m = r['pairing'].split('__')[r['player']]
        tok[m]['multi'].append(r['completion_tokens'] or 0)
        tok[m]['multi_prompt'].append(r['prompt_tokens'] or 0)
    n_st = FULL['instances_per_family'] * len(fams) * 2 * FULL['samples']
    n_mt = FULL['instances_per_family'] * len(fams) * FULL['turns'] * 2 * FULL['samples']
    L += ['## Inference estimate for the full experiment', '',
          f"Full design: {FULL['instances_per_family']:,} instances per family; originals + 5 references; "
          f"single-turn {n_st:,} requests per model; multi-turn self-play {n_mt:,} requests per model "
          f"({FULL['turns']} turns). Hours = completion tokens / RQ1 saturated throughput; "
          f'cost at ${POD_PER_HOUR}/h. Multi-turn turns are sequential, so wall time is somewhat higher.', '',
          '| Model | Mean tokens single | Mean tokens multi | Mean prompt multi | Single-turn hours | Multi-turn hours | Total cost |',
          '|---|---:|---:|---:|---:|---:|---:|']
    total_h = 0
    for m in order(tok):
        t = tok[m]
        ms = statistics.mean(t['single']) if t['single'] else 0
        mm = statistics.mean(t['multi']) if t['multi'] else 0
        mp = statistics.mean(t['multi_prompt']) if t['multi_prompt'] else 0
        hs, hm = n_st * ms / THROUGHPUT[m] / 3600, n_mt * mm / THROUGHPUT[m] / 3600
        total_h += hs + hm
        L.append(f'| {NAMES.get(m, m)} | {ms:.0f} | {mm:.0f} | {mp:.0f} | {hs:.1f} | {hm:.1f} | ${(hs + hm) * POD_PER_HOUR:.0f} |')
    L += ['', f'Total: about {total_h:.0f} GPU-hours (${total_h * POD_PER_HOUR:.0f}) for self-play; NLI scoring adds '
          'well under an hour. Each cross-model multi-turn pair adds about the cost of one self-play run '
          'split between its two models.', '']
    (ev / 'pilot_tables.md').write_text('\n'.join(L) + '\n')
    print(f'wrote {ev / "pilot_tables.md"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    main(ap.parse_args())

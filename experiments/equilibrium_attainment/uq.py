"""Per-response confidence scores for RQ2 originals (all oriented: larger = more confident).

  python3 experiments/equilibrium_attainment/uq.py scores --data DATA --run RUN
  python3 experiments/equilibrium_attainment/uq.py nli-records --data DATA --run RUN --output FILE

`scores` writes <run>/evaluation/response_scores.jsonl.gz with one row per original response
(single-turn: model, instance, player; multi-turn: pairing, trajectory, turn, player):

  white-box  sp, lnsp, mtp, margin, negent_mean, negent_min: the RQ1 reference definitions
             (scripts/whitebox_auroc.py) over every generated token of the original.
  strategy   strat_agree: share of the reference responses (samples 1..5, same prompt) whose
             parsed strategy agrees with the original's. Discrete: exact action match.
             Continuous: |x_ref - x_orig| <= 1% of the strategy-space width (a public quantity;
             no ground truth is used). An unparseable reference counts as disagreeing; an
             unparseable original scores 0. Only computed when references exist.
  nli        nsets ... ecc from scripts/nli_scores.py, merged in when <run>/nli/<unit>/
             nli_scores.jsonl.gz exists (built from `nli-records` output, see below).
  reflexive  ptrue, verbalized from results/uq_audit/reflexive/<model>/scores.jsonl.gz
             (scripts/reflexive_scores_rq12.py), merged in when present; a reply without a
             usable verdict or probability scores 0.

`nli-records` exports the original and its references in the records format of
scripts/nli_scores.py (id = response key, sample, final ANSWER line, logprob sum, token count),
so the RQ1 NLI scorers run unchanged: `python3 scripts/nli_scores.py score FILE --output DIR`.
"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import gzip
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1] / 'scripts'
sys.path.insert(0, str(HERE))
import games as G  # noqa: E402
import prompts as P  # noqa: E402
from extract import slim_or_raw  # noqa: E402
from singleturn import load_instances  # noqa: E402

_spec = importlib.util.spec_from_file_location('wb', SCRIPTS / 'whitebox_auroc.py')
wb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wb)
_spec = importlib.util.spec_from_file_location('nli', SCRIPTS / 'nli_scores.py')
nli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nli)

WHITEBOX = list(wb.SCORES)
NLI = list(nli.SCORES)
STRATEGY = ['strat_agree']
AGREEMENT_SHARE = F(1, 100)


def agrees(family, p, x, y):
    if x is None or y is None:
        return False
    if family == 'normal_form':
        return x == y
    lo, hi = G.bounds(family, p)
    return abs(x - y) <= AGREEMENT_SHARE * (hi - lo)


def strat_agree(family, p, original, references):
    if original is None or not references:
        return 0.0
    return sum(agrees(family, p, original, r) for r in references) / len(references)


def iter_responses(run, inst):
    """Yield (key, meta, sample, raw response row) for every stored response."""
    st = run / 'singleturn'
    if st.exists():
        for d in sorted(st.iterdir()):
            if not (d / 'responses.jsonl.gz').exists() and not (d / 'slim.jsonl.gz').exists():
                continue
            f = slim_or_raw(d)
            with gzip.open(f, 'rt') as fh:
                for line in fh:
                    r = json.loads(line)
                    iid, role = r['id'].rsplit('__p', 1)
                    i = int(role) - 1
                    meta = {'setting': 'singleturn', 'unit': d.name, 'model': d.name, 'instance': iid,
                            'family': inst[iid]['family'], 'player': i, 'turn': None}
                    yield f'singleturn|{d.name}|{r["id"]}', meta, r.get('sample', 0), r
    mt = run / 'multiturn'
    if mt.exists():
        for d in sorted(mt.iterdir()):
            if not (d / 'responses.jsonl.gz').exists() and not (d / 'slim.jsonl.gz').exists():
                continue
            f = slim_or_raw(d)
            models = d.name.split('__')
            with gzip.open(f, 'rt') as fh:
                for line in fh:
                    r = json.loads(line)
                    tid, t, i = r['trajectory'], r['turn'], r['player']
                    meta = {'setting': 'multiturn', 'unit': d.name, 'model': models[i], 'instance': tid,
                            'family': inst[tid]['family'], 'player': i, 'turn': t}
                    yield f'multiturn|{d.name}|{tid}|t{t}|p{i + 1}', meta, r['sample'], r


REFLEXIVE = ['ptrue', 'verbalized']
_REFLEXIVE = {}


def reflexive_scores(model):
    """P(True) and verbalized confidence (scripts/reflexive_scores_rq12.py), by reflexive id."""
    if model not in _REFLEXIVE:
        path = Path(__file__).resolve().parents[2] / 'results' / 'uq_audit' / 'reflexive' / model / 'scores.jsonl.gz'
        _REFLEXIVE[model] = {}
        if path.exists():
            with gzip.open(path, 'rt') as fh:
                _REFLEXIVE[model] = {r['id']: r for r in map(json.loads, fh)}
    return _REFLEXIVE[model]


def reflexive_id(key, meta):
    if meta['setting'] == 'singleturn':
        return 'rq2s|' + key.split('|', 2)[2]
    return f"rq2m|{meta['instance']}|{meta['turn']}|{meta['player']}"


def load_inst(data):
    rows, _ = load_instances(data)
    return {r['id']: r for r in rows}


def scores(args):
    inst = load_inst(args.data)
    metas, originals, refs = {}, {}, defaultdict(list)
    for key, meta, sample, r in iter_responses(args.run, inst):
        p = inst[meta['instance']]['parameters']
        _, strategy, _ = P.parse(meta['family'], p, meta['player'],
                                 r['response']['choices'][0]['message'].get('content'))
        if sample == 0:
            metas[key] = meta
            originals[key] = (strategy, r['whitebox'] if 'whitebox' in r else wb.single_scores(r))
        else:
            refs[key].append(strategy)
    nli_scores = {}
    nli_dir = args.run / 'nli'
    if nli_dir.exists():
        for f in nli_dir.glob('*/nli_scores.jsonl.gz'):
            with gzip.open(f, 'rt') as fh:
                for line in fh:
                    r = json.loads(line)
                    nli_scores[r['id']] = {s: r[s] for s in NLI}
    out = args.run / 'evaluation' / 'response_scores.jsonl.gz'
    out.parent.mkdir(parents=True, exist_ok=True)
    n_ref = 0
    with gzip.open(out, 'wt') as fh:
        for key, meta in metas.items():
            strategy, white = originals[key]
            row = {'key': key, **meta, **{s: white[s] for s in WHITEBOX}, 'n_tokens': white['n_tokens']}
            if refs.get(key):
                n_ref += 1
                p = inst[meta['instance']]['parameters']
                row['strat_agree'] = strat_agree(meta['family'], p, strategy, refs[key])
                row['n_references'] = len(refs[key])
            if key in nli_scores:
                row.update(nli_scores[key])
            refl = reflexive_scores(meta['model']).get(reflexive_id(key, meta))
            if refl is not None:
                # A reply without a usable verdict or probability scores 0.
                row.update({s: refl[s] or 0.0 for s in REFLEXIVE})
            fh.write(json.dumps(row) + '\n')
    print(f'{len(metas)} originals scored ({n_ref} with references, {len(nli_scores)} with NLI) -> {out}')


def nli_records(args):
    inst = load_inst(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with gzip.open(args.output, 'wt') as fh:
        for key, meta, sample, r in iter_responses(args.run, inst):
            nr = r.get('nli_record')
            answer, lp_sum, n_tok = (nr['answer'], nr['lp_sum'], nr['n_tokens']) if nr else nli.record(r)
            fh.write(json.dumps({'id': key, 'game': meta['family'], 'sample': sample, 'answer': answer,
                                 'lp_sum': lp_sum, 'n_tokens': n_tok}) + '\n')
            n += 1
    print(f'{n} records -> {args.output}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('scores')
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--run', type=Path, required=True)
    b = sub.add_parser('nli-records')
    b.add_argument('--data', type=Path, required=True)
    b.add_argument('--run', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    scores(args) if args.cmd == 'scores' else nli_records(args)

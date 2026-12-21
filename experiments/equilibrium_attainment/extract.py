"""One pass over raw generations: write a slim companion file used by evaluate.py and uq.py.

  python3 experiments/equilibrium_attainment/extract.py DIR [DIR ...] [--workers 8]

For each DIR containing responses.jsonl.gz (a single-turn model directory or a multi-turn pairing
directory) writes DIR/slim.jsonl.gz: one row per response with its identifiers, the response
text, finish reason and token usage (shaped like the raw response, so the evaluators read either
file), the RQ1 white-box scores of all generated tokens (scripts/whitebox_auroc.single_scores)
and the NLI record fields (scripts/nli_scores.record: final ANSWER line, logprob sum, token
count). The raw file (with per-token logprobs) is kept; the slim file only avoids re-reading it.
A slim file is rebuilt when it is older than its raw file.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import importlib.util
import json
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ID_FIELDS = ('id', 'game', 'sample', 'trajectory', 'family', 'turn', 'player', 'model', 'seed',
             'messages_sha256')


def slim_row(r, wb, nli):
    resp = r['response']
    ch = resp['choices'][0]
    answer, lp_sum, n_tok = nli.record(r)
    return {**{k: r[k] for k in ID_FIELDS if k in r},
            'response': {'choices': [{'message': {'content': ch['message'].get('content')},
                                      'finish_reason': ch.get('finish_reason')}],
                         'usage': resp.get('usage')},
            'whitebox': wb.single_scores(r),
            'nli_record': {'answer': answer, 'lp_sum': lp_sum, 'n_tokens': n_tok}}


def extract(d):
    d = Path(d)
    raw, out = d / 'responses.jsonl.gz', d / 'slim.jsonl.gz'
    if out.exists() and out.stat().st_mtime >= raw.stat().st_mtime:
        return f'{d}: up to date'
    wb, nli = _load('wb', 'whitebox_auroc.py'), _load('nli', 'nli_scores.py')
    tmp = out.with_suffix('.tmp')
    n = 0
    with gzip.open(raw, 'rt') as fin, gzip.open(tmp, 'wt', compresslevel=3) as fout:
        for line in fin:
            fout.write(json.dumps(slim_row(json.loads(line), wb, nli)) + '\n')
            n += 1
    tmp.replace(out)
    return f'{d}: {n} rows'


def slim_or_raw(d):
    """Path to read for directory d: the slim file when it is current, else the raw file."""
    d = Path(d)
    raw, slim = d / 'responses.jsonl.gz', d / 'slim.jsonl.gz'
    if slim.exists() and (not raw.exists() or slim.stat().st_mtime >= raw.stat().st_mtime):
        return slim
    return raw


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for msg in pool.map(extract, a.dirs):
            print(msg, flush=True)

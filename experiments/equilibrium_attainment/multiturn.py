"""Run RQ2 multi-turn interactions: simultaneous moves, fixed horizon, full history shown.

  python3 experiments/equilibrium_attainment/multiturn.py --data experiments/equilibrium_attainment/pilot \
      --output results/equilibrium_attainment/pilot_v1/multiturn/qwen3_8b__qwen3_8b \
      --model1 Qwen/Qwen3-8B [--model2 MODEL --base-url2 URL] [--samples 0 1 2 3 4 5]

Every instance is one trajectory, starting from its stored random non-equilibrium profile
(round 0). At each turn t = 1..horizon both players receive the stage game, their role and the
realized history (rounds 0..t-1, with both payoffs), and answer independently. Requests for
sample 0 (the original) and samples 1.. (reference responses) at turn t use exactly the same
messages; only originals are parsed into the realized profile of turn t. If an original answer
is missing or infeasible, that player's previous strategy is kept for the history (and the turn
is flagged), so a trajectory never stops early. The interaction always runs the full horizon.
Trajectories are independent: each moves to turn t+1 as soon as both of its turn-t originals
have returned (no synchronization barrier across trajectories); originals are served before
reference responses because they gate progress.

Generation settings are the RQ1 ones (scripts/generate_originals.py): temperature 1.0, top-p 1.0,
4,096 max tokens, top-k logprobs, thinking off, model-specific system prefix / request fields.
Seeds: 500000000 + 100000000*sample + 100000*turn + 2*trajectory index + player, unique per
request. Output, resumable at any point:
  responses.jsonl.gz   one record per request (trajectory, turn, player, sample, messages, response)
  trajectories.jsonl   realized profiles, payoffs, parse results per trajectory and turn
  generation_config.json
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
import games as G  # noqa: E402
import prompts as P  # noqa: E402
from singleturn import load_instances  # noqa: E402
from generate_originals import MODEL_REQUEST, SYSTEM_PREFIX  # noqa: E402

SEED_RULE = '500000000 + 100000000*sample + 100000*turn + 2*trajectory_index + player'


def seed(traj_index, turn, player, sample):
    assert traj_index < 50000 and turn < 1000
    return 500_000_000 + 100_000_000 * sample + 100_000 * turn + 2 * traj_index + player


def msg_hash(messages):
    return hashlib.sha256(json.dumps(messages).encode()).hexdigest()


def settings_for(model, top_logprobs):
    s = {'model': model, 'temperature': 1.0, 'top_p': 1.0, 'max_tokens': 4096, 'logprobs': True,
         'top_logprobs': top_logprobs, 'chat_template_kwargs': {'enable_thinking': False}}
    s.update(MODEL_REQUEST.get(model, {}))
    return s


def request(base_url, settings, prefix, messages, seed_value, top_logprobs):
    if prefix:
        messages = [dict(messages[0], content=f"{prefix} {messages[0]['content']}")] + messages[1:]
    payload = dict(settings, messages=messages, seed=seed_value)
    headers = {'Content-Type': 'application/json'}
    if os.getenv('VLLM_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['VLLM_API_KEY']
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions',
                                 data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=1800) as resp:
        raw = json.load(resp)
    tokens = (raw['choices'][0].get('logprobs') or {}).get('content') or []
    if not tokens or any(t.get('logprob') is None or len(t.get('top_logprobs') or []) < top_logprobs
                         for t in tokens):
        raise ValueError('Missing requested per-token logprobs/alternatives')
    return raw


def realize(family, p, prev, parsed):
    """Realized profile from parsed originals; invalid answers keep the previous strategy."""
    profile, kept = list(prev), []
    for i in range(2):
        if parsed[i]['strategy'] is None:
            kept.append(i)
        else:
            profile[i] = parsed[i]['strategy']
    profile = tuple(profile)
    return profile, [G.payoff(family, p, i, profile) for i in range(2)], kept


def main(args):
    instances, sources = load_instances(args.data)
    if args.limit:
        seen = {}
        kept_rows = []
        for r in instances:
            seen[r['family']] = seen.get(r['family'], 0) + 1
            if seen[r['family']] <= args.limit:
                kept_rows.append(r)
        instances = kept_rows
    # Seeds use each trajectory's index in the (limited) instance list; --families only selects
    # which trajectories this process runs (e.g. to split a run across machines).
    index = {r['id']: k for k, r in enumerate(instances)}
    if args.families:
        instances = [r for r in instances if r['family'] in args.families]
    models = [args.model1, args.model2 or args.model1]
    urls = [args.base_url1, args.base_url2 or args.base_url1]
    settings = [settings_for(m, args.top_logprobs) for m in models]
    prefixes = [SYSTEM_PREFIX.get(m) for m in models]
    samples = sorted(set(args.samples))
    assert samples[0] == 0, 'sample 0 (the original) determines the trajectory'
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    config = {'models': models, 'settings': settings, 'system_prefixes': prefixes,
              'base_urls': urls, 'horizon': args.turns, 'samples': samples, 'seed_rule': SEED_RULE,
              'data': str(args.data), 'sources': sources, 'limit_per_family': args.limit,
              'families': sorted(args.families) if args.families else list(G.FAMILIES)}
    cpath = out / 'generation_config.json'
    if cpath.exists():
        old = json.loads(cpath.read_text())
        for k in ('models', 'settings', 'system_prefixes', 'horizon', 'sources', 'limit_per_family', 'families'):
            if old[k] != config[k]:
                raise ValueError(f'configuration differs ({k}); use a new directory')
        config['samples'] = sorted(set(old['samples']) | set(samples))
    cpath.write_text(json.dumps(config, indent=2) + '\n')

    rpath = out / 'responses.jsonl.gz'
    # In memory, keep per response only what the driver needs: the hash of its messages (to check
    # on resume that it was generated from the realized history) and, for originals, the text.
    # Full records (with per-token logprobs) live only in responses.jsonl.gz.
    def compact(r):
        return {'messages_sha256': r.get('messages_sha256') or msg_hash(r['messages']),
                'content': r['response']['choices'][0]['message'].get('content') if r['sample'] == 0 else None}

    store = {}
    if rpath.exists():
        with gzip.open(rpath, 'rt') as f:
            for line in f:
                r = json.loads(line)
                key = (r['trajectory'], r['turn'], r['player'], r['sample'])
                if key in store:
                    raise ValueError(f'duplicate stored response {key}')
                store[key] = compact(r)
    state = {}
    for r in instances:
        d = G.decode_instance(r)
        a0 = d['initial_profile']
        state[r['id']] = {'family': r['family'], 'p': r['parameters'], 'eq_pay': d['nash_payoffs'],
                          'history': [{'profile': a0, 'payoffs': [G.payoff(r['family'], r['parameters'], i, a0)
                                                                  for i in range(2)], 'kept': []}],
                          'turns': []}

    def one(tid, turn, player, sample, messages):
        last = None
        for attempt in range(3):
            try:
                begin = time.monotonic()
                raw = request(urls[player], settings[player], prefixes[player], messages,
                              seed(index[tid], turn, player, sample), args.top_logprobs)
                return {'trajectory': tid, 'family': state[tid]['family'], 'turn': turn,
                        'player': player, 'sample': sample, 'model': models[player],
                        'seed': seed(index[tid], turn, player, sample),
                        'messages_sha256': msg_hash(messages),
                        'messages': messages, 'created_utc': datetime.now(timezone.utc).isoformat(),
                        'latency_s': time.monotonic() - begin, 'response': raw}
            except Exception as exc:  # transient server errors: retry, never resample silently
                last = exc
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f'{tid} turn {turn} player {player} sample {sample}: {last}')

    # No barrier across trajectories: each trajectory advances to turn t+1 as soon as both of its
    # turn-t originals have returned. Originals are served before references (they gate
    # progress); references for turn t are queued with the same messages as the originals.
    jobs = queue.PriorityQueue()
    results = queue.Queue()
    seq = itertools.count()
    outstanding = {}  # (tid, turn) -> set of pending (player, sample)

    def enqueue_turn(tid, turn):
        st = state[tid]
        pending = set()
        for player in range(2):
            msgs = P.multi_turn(st['family'], st['p'], player, st['history'], turn, args.turns)
            for s in samples:
                key = (tid, turn, player, s)
                if key in store:
                    if store[key]['messages_sha256'] != msg_hash(msgs):
                        raise ValueError(f'stored messages differ from the realized history: {key}')
                else:
                    pending.add((player, s))
                    jobs.put(((0 if s == 0 else 1), turn, next(seq), key, msgs))
        outstanding[(tid, turn)] = pending

    def originals_done(tid, turn):
        return all((tid, turn, player, 0) in store for player in range(2))

    def advance(tid):
        """Realize every turn whose originals are stored; queue the next turn."""
        st = state[tid]
        while True:
            turn = len(st['turns']) + 1
            if turn > args.turns:
                return
            if (tid, turn) not in outstanding:
                enqueue_turn(tid, turn)
            if not originals_done(tid, turn):
                return
            parsed = []
            for player in range(2):
                text = store[(tid, turn, player, 0)]['content']
                raw, strategy, err = P.parse(st['family'], st['p'], player, text)
                parsed.append({'answer': raw, 'strategy': strategy, 'error': err})
            profile, payoffs, kept = realize(st['family'], st['p'], st['history'][-1]['profile'], parsed)
            st['history'].append({'profile': profile, 'payoffs': payoffs, 'kept': kept})
            st['turns'].append({'turn': turn, 'parsed': [{**x, 'strategy': G.enc(x['strategy'])} for x in parsed],
                                'profile': G.enc(profile), 'payoffs': G.enc(payoffs), 'kept': kept})

    def worker():
        while True:
            *_, key, msgs = jobs.get()
            if key is None:
                return
            try:
                results.put((key, one(*key, msgs), None))
            except Exception as exc:
                results.put((key, None, exc))

    for tid in state:
        advance(tid)
    total = sum(len(v) for v in outstanding.values())
    print(f'{total} requests pending at start; {sum(len(st["turns"]) for st in state.values())} '
          f'trajectory-turns already realized', flush=True)
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    done, t0 = 0, time.monotonic()
    with gzip.open(rpath, 'at', compresslevel=3) as f:
        while any(outstanding.values()):
            key, rec, exc = results.get()
            if exc is not None:
                raise exc  # a persistent failure stops the run; rerun to resume
            f.write(json.dumps(rec) + '\n')
            f.flush()
            store[key] = compact(rec)
            tid, turn, player, s = key
            outstanding[(tid, turn)].discard((player, s))
            done += 1
            if s == 0 and originals_done(tid, turn):
                advance(tid)
            if done % 500 == 0:
                pend = sum(len(v) for v in outstanding.values())
                turns = sorted(len(st['turns']) for st in state.values())
                print(f'  {done} done, {pend} queued, {time.monotonic() - t0:.0f}s; realized turns '
                      f'min {turns[0]} median {turns[len(turns) // 2]} max {turns[-1]}', flush=True)
    for _ in threads:
        jobs.put((9, 0, next(seq), None, None))
    assert all(len(st['turns']) == args.turns for st in state.values())
    with open(out / 'trajectories.jsonl', 'w') as f:
        for tid, st in state.items():
            f.write(json.dumps({'trajectory': tid, 'family': st['family'], 'models': models,
                                'initial_profile': G.enc(st['history'][0]['profile']),
                                'initial_payoffs': G.enc(st['history'][0]['payoffs']),
                                'turns': st['turns']}) + '\n')
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--model1', required=True)
    ap.add_argument('--model2', help='Player 2 model (default: model1, i.e. self-play)')
    ap.add_argument('--base-url1', default='http://127.0.0.1:8000/v1')
    ap.add_argument('--base-url2')
    ap.add_argument('--samples', type=int, nargs='+', default=[0])
    ap.add_argument('--turns', type=int, default=P.HORIZON)
    ap.add_argument('--concurrency', type=int, default=256)
    ap.add_argument('--top-logprobs', type=int, default=10)
    ap.add_argument('--limit', type=int, help='first N instances per family')
    ap.add_argument('--families', nargs='+', choices=G.FAMILIES, help='only these families (seeds unchanged)')
    main(ap.parse_args())

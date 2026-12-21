"""RQ3 auction generation and Bayesian benchmarks. Standard library only."""
from dataclasses import asdict, dataclass, fields
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import random

MODELS = {
    'qwen3_8b': 'Qwen/Qwen3-8B',
    'gpt_oss_20b': 'openai/gpt-oss-20b',
    'gemma_4_12b_it': 'google/gemma-4-12B-it',
    'nemotron_nano_9b_v2': 'nvidia/NVIDIA-Nemotron-Nano-9B-v2',
    'phi_4': 'microsoft/phi-4',
}
SCHEMA = 1


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


@dataclass(frozen=True)
class Config:
    # Implementation defaults, not a claim that scientific parameters are frozen.
    instances: int = 200
    seed: int = 20261213
    split: str = 'full'
    prior_low: str = '50'
    prior_high: str = '150'
    low_noise_share: str = '0.1'
    high_noise_share: str = '0.2'
    public_noise_share: str = '0.1'
    signal_decimals: int = 6
    bid_tick: str = '0.01'
    bidder_counts: tuple = (2, 3)
    information_visibility: str = 'private'
    references: int = 5
    agreement_share: str = '0.01'

    def validate(self):
        if type(self.instances) is not int or self.instances < 1:
            raise ValueError('instances must be a positive integer')
        if type(self.seed) is not int:
            raise ValueError('seed must be an integer')
        if not self.split or not self.split.replace('_', '').isalnum():
            raise ValueError('split must contain only letters, digits, and underscores')
        if not F(self.prior_high) > F(self.prior_low) >= 0:
            raise ValueError('require 0 <= prior_low < prior_high')
        if not 0 < F(self.low_noise_share) < F(self.high_noise_share):
            raise ValueError('require 0 < low_noise_share < high_noise_share')
        if F(self.public_noise_share) <= 0:
            raise ValueError('public_noise_share must be positive')
        if type(self.signal_decimals) is not int or not 0 <= self.signal_decimals <= 12:
            raise ValueError('signal_decimals must be between 0 and 12')
        if F(self.bid_tick) <= 0 or (F(self.prior_high) / F(self.bid_tick)).denominator != 1:
            raise ValueError('bid_tick must be positive and divide prior_high')
        if not self.bidder_counts or len(set(self.bidder_counts)) != len(self.bidder_counts):
            raise ValueError('bidder_counts must be nonempty and unique')
        if any(type(n) is not int or n < 2 for n in self.bidder_counts):
            raise ValueError('bidder_counts must be integers >= 2')
        if self.information_visibility not in ('private', 'public'):
            raise ValueError('information_visibility must be private or public')
        if type(self.references) is not int or self.references < 1:
            raise ValueError('references must be positive')
        if not 0 <= F(self.agreement_share) <= 1:
            raise ValueError('agreement_share must lie in [0, 1]')
        return self

    @classmethod
    def load(cls, path=None, **overrides):
        data = json.loads(Path(path).read_text()) if path else {}
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
        data.update({k: v for k, v in overrides.items() if v is not None})
        if 'bidder_counts' in data:
            data['bidder_counts'] = tuple(data['bidder_counts'])
        return cls(**data).validate()

    @property
    def width(self):
        return F(self.prior_high) - F(self.prior_low)

    def epsilon(self, level):
        return str(self.width * F(getattr(self, f'{level}_noise_share')))


def conditions(cfg):
    out = [{'name': 'information_' + kind, 'block': 'information', 'bidders': 2,
            'information_kind': kind, 'noise': None, 'public': False}
           for kind in ('symmetric', 'asymmetric', 'uninformed')]
    out += [{'name': f'adverse_n{n}_{noise}_public{int(public)}', 'block': 'adverse',
             'bidders': n, 'information_kind': None, 'noise': noise, 'public': public}
            for n in cfg.bidder_counts for noise in ('low', 'high') for public in (False, True)]
    return out


def workload(cfg, n_models=5):
    rows = []
    for c in conditions(cfg):
        originals = cfg.instances * c['bidders'] * n_models
        rows.append({'condition': c['name'], 'originals': originals,
                     'generations': originals * (1 + cfg.references),
                     'self_play_profiles': cfg.instances * n_models,
                     'crossed_profiles': cfg.instances * n_models ** c['bidders']})
    totals = {key: sum(r[key] for r in rows) for key in rows[0] if key != 'condition'}
    return {'conditions': rows, 'totals': totals}


def _multiply(a, b):
    out = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def posterior(low, high, observations, quantum):
    """Exact moments for continuous uniform V and rounded uniform-noise signals.

    Each observation is (displayed_signal, noise_half_width). The displayed value
    represents a rounding bin of width quantum, not an exact unrounded signal.
    Its likelihood is a piecewise-linear overlap length. Normalizing constants
    independent of V cancel. Integrate products exactly with rational arithmetic.
    """
    low, high, quantum = F(low), F(high), F(quantum)
    if not low < high or quantum <= 0:
        raise ValueError('invalid prior or signal quantum')
    obs = [(F(y), F(e)) for y, e in observations]
    if any(e <= 0 for _, e in obs):
        raise ValueError('signal half-widths must be positive')
    points = {low, high}
    for y, e in obs:
        a, b = y - quantum / 2, y + quantum / 2
        points.update(x for x in (a - e, a + e, b - e, b + e) if low < x < high)
    points = sorted(points)
    moments = [F(0), F(0), F(0)]
    for left, right in zip(points, points[1:]):
        mid = (left + right) / 2
        poly = [F(1)]
        for y, e in obs:
            a, b = y - quantum / 2, y + quantum / 2
            if min(mid + e, b) <= max(mid - e, a):
                poly = [F(0)]
                break
            upper = [e, F(1)] if mid + e < b else [b, F(0)]
            lower = [-e, F(1)] if mid - e > a else [a, F(0)]
            poly = _multiply(poly, [upper[0] - lower[0], upper[1] - lower[1]])
        for power in range(3):
            moments[power] += sum(coef * (right ** (k + power + 1) - left ** (k + power + 1))
                                  / (k + power + 1) for k, coef in enumerate(poly))
    if moments[0] <= 0:
        raise ValueError('signals have zero probability under the stated prior')
    mean = moments[1] / moments[0]
    variance = moments[2] / moments[0] - mean * mean
    return {'mean': str(mean), 'variance': str(variance)}


def observations(row, player):
    out = []
    if row['signals'][player] is not None:
        out.append((row['signals'][player], row['epsilons'][player]))
    if row['public_signal'] is not None:
        out.append((row['public_signal'], row['public_epsilon']))
    return out


def make_instances(cfg):
    """Matched independent base draws. Condition order does not alter random numbers."""
    cfg.validate()
    max_players = max(2, *cfg.bidder_counts)
    low, width = float(F(cfg.prior_low)), float(cfg.width)
    for index in range(cfg.instances):
        rng = random.Random(f'rq3:{cfg.seed}:{cfg.split}:{index}')
        value = low + width * rng.random()
        errors = [rng.uniform(-1, 1) for _ in range(max_players)]
        public_error = rng.uniform(-1, 1)
        # Balanced presentation positions, with a random offset for each split.
        offset = random.Random(f'rq3:roles:{cfg.seed}:{cfg.split}').randrange(2)
        better = (index + offset) % 2
        cluster = f'{cfg.split}_{cfg.seed}_{index:05d}'
        for c in conditions(cfg):
            n = c['bidders']
            if c['block'] == 'information':
                eps = [cfg.epsilon('low')] * n
                if c['information_kind'] == 'asymmetric':
                    eps[1 - better] = cfg.epsilon('high')
                elif c['information_kind'] == 'uninformed':
                    eps[1 - better] = None
            else:
                eps = [cfg.epsilon(c['noise'])] * n
            sig = [None if e is None else f'{value + float(F(e)) * errors[i]:.{cfg.signal_decimals}f}'
                   for i, e in enumerate(eps)]
            pub_eps = cfg.epsilon('public') if c['public'] else None
            pub = (f'{value + float(F(pub_eps)) * public_error:.{cfg.signal_decimals}f}'
                   if c['public'] else None)
            row = {'id': f"{c['name']}__{cluster}", 'cluster': cluster, 'index': index,
                   **c, 'prior': [cfg.prior_low, cfg.prior_high], 'value': repr(value),
                   'epsilons': eps, 'signals': sig, 'public_epsilon': pub_eps,
                   'public_signal': pub, 'signal_quantum': str(F(1, 10 ** cfg.signal_decimals))}
            row['posteriors'] = [posterior(*row['prior'], observations(row, i), row['signal_quantum'])
                                 for i in range(n)]
            yield row


def generate(cfg, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = list(make_instances(cfg))
    raw = ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows).encode()
    (output / 'instances.jsonl').write_bytes(raw)
    manifest = {'schema': SCHEMA, 'config': asdict(cfg), 'count': len(rows),
                'instances_sha256': digest(raw), 'workload': workload(cfg)}
    (output / 'manifest.json').write_bytes(json_bytes(manifest))
    return manifest


def load_dataset(path):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if manifest['schema'] != SCHEMA:
        raise ValueError('unsupported dataset schema')
    cfg = Config.load(**manifest['config'])
    raw = (path / 'instances.jsonl').read_bytes()
    if digest(raw) != manifest['instances_sha256']:
        raise ValueError('dataset hash mismatch')
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != manifest['count'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('invalid dataset count or duplicate IDs')
    return cfg, rows, manifest


def assignments(models, n, mode='all'):
    if mode == 'self':
        return ((m,) * n for m in models)
    if mode != 'all':
        raise ValueError('crossing must be all or self')
    return itertools.product(models, repeat=n)

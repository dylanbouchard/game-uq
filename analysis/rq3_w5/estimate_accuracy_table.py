"""Render the combined estimate accuracy and StratCons table from appendix_tables.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[3] / 'analysis' / 'rq3_w5'
TARGET = HERE.parents[1] / 'latex/tables/rq3_accuracy_by_model.tex'
MODELS = [('Qwen3-8B', 'Qwen'), ('gpt-oss-20b', 'gpt-oss'), ('Gemma-4-12B-it', 'Gemma'),
          ('Nemotron-Nano-9B-v2', 'Nemotron'), ('Phi-4', 'Phi-4')]
TYPES = [('uninformed', 'Uninformed'), ('informed_eps10', r'$\varepsilon=10$'),
         ('informed_eps20', r'$\varepsilon=20$'), ('informed_public', 'Public signal')]


def render(data):
    acc, scores = data['E.a'], data['E.c']
    lines = [r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrcrr@{}}', r'\toprule',
             r'Model & Information & Acc. (\%) & AUROC & Correct/valid & Invalid \\']
    for name, short in MODELS + [('Pooled', 'Pooled')]:
        lines.append(r'\midrule')
        invalid = acc[f'{name}|invalid']
        for i, (kind, label) in enumerate(TYPES):
            key = f'{name}|{kind}'
            if name == 'Pooled':
                counts = data['step0'][kind]
                pos, n = counts['correct'], counts['valid']
                assert pos == sum(scores[f'{model}|{kind}']['pos'] for model, _ in MODELS)
                auc = ''
            else:
                result = scores[key]
                pos, n = result['pos'], result['n']
                assert (result['auc'] is None) == (pos == 0 or pos == n)
                auc = '--' if result['auc'] is None else f"{result['auc']:.3f}"
                if 0 < min(pos, n - pos) < 30:
                    auc += r'$^\dagger$'
            assert n == acc[key]['valid'] and abs(pos/n - acc[key]['acc']) < 1e-12
            row = [rf'\multirow{{4}}{{*}}{{{short}}}' if not i else '', label,
                   f'{100*pos/n:.1f}', auc, f'{pos:,}/{n:,}',
                   rf'\multirow{{4}}{{*}}{{{invalid:,}}}' if not i else '']
            lines.append(' & '.join(row) + r' \\')
    lines.extend([r'\bottomrule', r'\end{tabular*}'])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    TARGET.write_text(render(json.loads((HERE / 'appendix_tables.json').read_text())))

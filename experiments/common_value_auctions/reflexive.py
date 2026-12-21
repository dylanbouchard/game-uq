"""Reflexive scorers for RQ3: P(True) and verbalized confidence of every original response.

Prompts and score definitions are borrowed from the watermark-uq repository
(scripts/run_reflexive.py and scripts/score_reflexive.py), which took them verbatim from uqlm
(PTrueScorer) and LM-Polygraph (verbalized 2S):

  ptrue       uqlm's P(True) system and user prompts, with {q} the user prompt the model answered
              and {a} its original response as generated. The score is the probability mass of
              "True" over "True" plus "False" among the first generated token's top candidates
              (watermark-uq's ptrue_norm).
  verbalized  LM-Polygraph's verbalized 2S: the original conversation, the original response as
              an assistant turn, then the confidence question. The score is the first number of
              the reply, as a fraction (0.95), 0/1 or a percentage (95%) (watermark-uq's
              lenient verb_2s); missing if none lies in [0, 1].

Every call goes to the model that produced the response, with the original generation settings
(temperature 1, top_p 1) and no reasoning phase: the prompt is rendered with the model's chat
template (enable_thinking off, Nemotron's "/no_think" system marker as in the originals), and for
gpt-oss, which always reasons, the reply is started in its final channel.

    # on the Mac: one small input file per model
    python3 experiments/common_value_auctions/reflexive.py build --run RUN --model KEY
    # on the GPU machine, next to a running vLLM server for that model
    python3 experiments/common_value_auctions/reflexive.py run --inputs .../inputs.jsonl.gz \
        --model HF_ID --out .../responses.jsonl.gz
    # on the Mac
    python3 experiments/common_value_auctions/reflexive.py score --run RUN --model KEY
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# uqlm white_box/p_true.py (PTrueScorer), as in watermark-uq scripts/run_reflexive.py.
UQLM_PTRUE_SYSTEM = (
    "\nYour task is to determine whether a given answer to a question is correct.\n\nGuidelines for your "
    "evaluation:\n- Do NOT penalize phrasing differences\n- Respond with EXACTLY one word: \"True\" or "
    "\"False\"\n- Answer \"True\" if the response is correct\n- Answer \"False\" if the response is "
    "incorrect\n- Do not explain your reasoning or provide any additional commentary\n")
UQLM_PTRUE = ("\n    Question: {q}\n    \n    Proposed Answer: {a}\n\n    Is the proposed answer to the question "
              "true or false? Answer with only one word true/false.\n\n    True or False:\n        ")
# LM-Polygraph verbalized 2S, as in watermark-uq scripts/run_reflexive.py.
VERB_2S_CONFIDENCE = ("Provide the probability that your guess is correct. Give ONLY the probability, no other "
                      "words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 "
                      "that your guess is correct, without any extra commentary whatsoever; just the probability!>")
# task -> max new tokens (watermark-uq: ptrue_uqlm 4, verb_2s 10)
TASKS = {'ptrue': 4, 'verbalized': 10}
TASK_SEED = {'ptrue': 20_000_000, 'verbalized': 30_000_000}  # disjoint from the originals' 42 + index + 1e6 * sample
TOP_LOGPROBS = 20
SYSTEM_PREFIX = {'nvidia/NVIDIA-Nemotron-Nano-9B-v2': '/no_think'}  # as scripts/generate_originals.py
GPT_OSS = 'openai/gpt-oss-20b'
NUMBER = re.compile(r"(?<![\d./])(\d*\.\d+|\d+)(?![\d/])\s*(%?)")


def with_prefix(messages, model):
    prefix = SYSTEM_PREFIX.get(model)
    if not prefix:
        return messages
    if messages[0]['role'] == 'system':
        return [dict(messages[0], content=f"{prefix} {messages[0]['content']}")] + messages[1:]
    return [{'role': 'system', 'content': prefix}] + messages


def task_messages(task, prompt_messages, answer, model):
    """Chat messages of one reflexive call. prompt_messages are the original system and user
    messages; answer is the original response content as generated."""
    user = [m for m in prompt_messages if m['role'] == 'user'][-1]['content']
    if task == 'ptrue':
        messages = [{'role': 'system', 'content': UQLM_PTRUE_SYSTEM},
                    {'role': 'user', 'content': UQLM_PTRUE.format(q=user, a=answer)}]
    elif task == 'verbalized':
        messages = list(prompt_messages) + [{'role': 'assistant', 'content': answer.strip()},
                                            {'role': 'user', 'content': VERB_2S_CONFIDENCE}]
    else:
        raise ValueError(task)
    return with_prefix(messages, model)


def build(run, model_key):
    root = Path(run) / 'models' / model_key
    meta = json.loads((Path(run) / 'run_manifest.json').read_text())
    model = meta['models'][model_key]
    prompt_rows = [json.loads(line) for line in open(root / 'prompts.jsonl')]
    index = {r['id']: i for i, r in enumerate(prompt_rows)}
    answers = {}
    with gzip.open(root / 'responses.jsonl.gz', 'rt') as f:
        for line in f:
            if '"sample": 0,' in line[:300]:  # skip parsing the 5 reference samples
                r = json.loads(line)
                if r['sample'] == 0:
                    answers[r['id']] = r['response']['choices'][0]['message'].get('content') or ''
    if set(answers) != set(index):
        raise ValueError(f'{len(set(index) - set(answers))} originals missing')
    out = root / 'reflexive'
    out.mkdir(exist_ok=True)
    path = out / 'inputs.jsonl.gz'
    with gzip.open(path.with_suffix('.tmp'), 'wt') as stream:
        for row in prompt_rows:
            for task in TASKS:
                stream.write(json.dumps({'id': row['id'], 'task': task, 'index': index[row['id']],
                                         'seed': TASK_SEED[task] + index[row['id']], 'model': model,
                                         'max_tokens': TASKS[task],
                                         'messages': task_messages(task, row['messages'], answers[row['id']], model)})
                             + '\n')
    path.with_suffix('.tmp').replace(path)
    return {'model': model_key, 'calls': 2 * len(prompt_rows), 'inputs': str(path)}


def render(tokenizer, messages, model):
    """Prompt token ids: the chat template with the reasoning phase off; gpt-oss starts its reply in
    the final channel (it has no switch to skip the analysis channel). The template is rendered as
    text and then encoded, since apply_chat_template(tokenize=True) returns a dict in
    transformers 5; the template text carries its own special tokens, so none are added."""
    kwargs = {'reasoning_effort': 'low'} if model == GPT_OSS else {'enable_thinking': False}
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    if model == GPT_OSS:
        text += '<|channel|>final<|message|>'
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids or not all(isinstance(i, int) for i in ids):
        raise ValueError('prompt did not render to token ids')
    return list(ids)


def run(args):
    from transformers import AutoTokenizer
    rows = [json.loads(line) for line in gzip.open(args.inputs, 'rt')]
    models = {r['model'] for r in rows}
    if models != {args.model}:
        raise ValueError(f'inputs are for {models}, not {args.model}')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    # A prompt shorter than the conversation it renders is a rendering bug: stop before any call.
    for r in rows[:20]:
        ids = render(tokenizer, r['messages'], args.model)
        if len(ids) < sum(len(m['content']) for m in r['messages']) // 8:
            raise ValueError(f'rendered prompt too short: {len(ids)} tokens')
    out = Path(args.out)
    done = set()
    if out.exists():
        with gzip.open(out, 'rt') as f:
            try:
                for line in f:
                    r = json.loads(line)
                    done.add((r['id'], r['task']))
            except (EOFError, json.JSONDecodeError):
                pass  # a partly written last record is redone
    pending = [r for r in rows if (r['id'], r['task']) not in done]
    print(f'{len(done)} saved, {len(pending)} pending', flush=True)
    url = args.base_url.rstrip('/') + '/completions'

    def call(row):
        prompt = render(tokenizer, row['messages'], args.model)
        payload = {'model': args.served_model or args.model, 'prompt': prompt, 'max_tokens': row['max_tokens'],
                   'temperature': 1.0, 'top_p': 1.0, 'logprobs': TOP_LOGPROBS, 'seed': row['seed']}
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as response:
            raw = json.load(response)
        choice = raw['choices'][0]
        lp = choice.get('logprobs') or {}
        if not lp.get('tokens'):
            raise ValueError('no generated tokens')
        return {'id': row['id'], 'task': row['task'], 'seed': row['seed'], 'prompt_tokens': len(prompt),
                'text': choice['text'], 'finish_reason': choice.get('finish_reason'),
                'tokens': lp['tokens'], 'token_logprobs': lp['token_logprobs'], 'top_logprobs': lp['top_logprobs'],
                'created_utc': datetime.now(timezone.utc).isoformat(), 'latency_s': time.monotonic() - start}

    failures, n = 0, len(done)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(call, r): r for r in pending}
        for future in as_completed(futures):
            row = futures.pop(future)
            try:
                record = future.result()
            except Exception as exc:
                failures += 1
                print(f'ERROR {row["id"]} {row["task"]}: {exc}', flush=True)
                continue
            with gzip.open(out, 'at', compresslevel=3) as f:
                f.write(json.dumps(record) + '\n')
            n += 1
            if n % 1000 == 0:
                print(f'{n}/{len(rows)} saved', flush=True)
    print(f'reflexive complete: {n}/{len(rows)} saved, {failures} failures', flush=True)
    if failures:
        sys.exit(1)


def verbalized_score(text):
    """watermark-uq verb_lenient: the first number of the reply, as a fraction, 0/1 or percentage."""
    m = NUMBER.search(text or '')
    if not m:
        return None
    x = float(m.group(1)) / (100 if m.group(2) else 1)
    return x if 0 <= x <= 1 else None


def ptrue_score(record):
    """Mass of "True" over "True" plus "False" among the first token's top candidates
    (watermark-uq ptrue_norm); None if neither appears."""
    first = record['top_logprobs'][0] or {}
    mass = {'true': 0.0, 'false': 0.0}
    for token, logprob in first.items():
        word = token.strip().lower()
        if word in mass:
            mass[word] += math.exp(logprob)
    total = mass['true'] + mass['false']
    return mass['true'] / total if total > 0 else None


def score(run, model_key):
    root = Path(run) / 'models' / model_key
    inputs = root / 'reflexive' / 'inputs.jsonl.gz'
    expected = {(r['id'], r['task']) for r in map(json.loads, gzip.open(inputs, 'rt'))}
    records = {}
    for r in map(json.loads, gzip.open(root / 'reflexive' / 'responses.jsonl.gz', 'rt')):
        key = (r['id'], r['task'])
        if key in records:
            raise ValueError(f'duplicate reflexive response {key}')
        records[key] = r
    if set(records) != expected:
        raise ValueError(f'{len(expected - set(records))} reflexive responses missing')
    ids = sorted({k[0] for k in expected})
    out = root / 'scoring' / 'reflexive'
    out.mkdir(parents=True, exist_ok=True)
    missing = {'ptrue': 0, 'verbalized': 0}
    path = out / 'reflexive_scores.jsonl.gz'
    with gzip.open(path.with_suffix('.tmp'), 'wt') as stream:
        for i in ids:
            row = {'id': i, 'ptrue': ptrue_score(records[(i, 'ptrue')]),
                   'verbalized': verbalized_score(records[(i, 'verbalized')]['text']),
                   'ptrue_text': records[(i, 'ptrue')]['text'], 'verbalized_text': records[(i, 'verbalized')]['text']}
            for task in missing:
                missing[task] += row[task] is None
            stream.write(json.dumps(row) + '\n')
    path.with_suffix('.tmp').replace(path)
    provenance = {'inputs_sha256': hashlib.sha256(inputs.read_bytes()).hexdigest(),
                  'responses_sha256': hashlib.sha256((root / 'reflexive' / 'responses.jsonl.gz').read_bytes()).hexdigest(),
                  'originals': len(ids), 'missing': missing}
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return {'model': model_key, **provenance}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--run', type=Path, required=True)
    b.add_argument('--model', required=True)
    r = sub.add_parser('run')
    r.add_argument('--inputs', type=Path, required=True)
    r.add_argument('--model', required=True, help='Hugging Face id, as in the inputs')
    r.add_argument('--revision')
    r.add_argument('--served-model')
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    r.add_argument('--concurrency', type=int, default=256)
    s = sub.add_parser('score')
    s.add_argument('--run', type=Path, required=True)
    s.add_argument('--model', required=True)
    args = parser.parse_args()
    if args.command == 'build':
        print(json.dumps(build(args.run, args.model), indent=2))
    elif args.command == 'run':
        run(args)
    else:
        print(json.dumps(score(args.run, args.model), indent=2))


if __name__ == '__main__':
    main()

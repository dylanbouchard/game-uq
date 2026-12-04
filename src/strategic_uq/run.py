"""Run a strategic-decision experiment from a JSON config.

  PYTHONPATH=src python3 -m strategic_uq.run --config configs/pilot.json --plan
  PYTHONPATH=src python3 -m strategic_uq.run --config configs/pilot.json \
      --env-file ../cost-optimization/.env

Outputs go to <output_dir>/<run_name>/:
  config.json        the resolved config
  instances.jsonl    one line per game instance (state, prompt, best action/value)
  decisions.jsonl    one line per model answer (parsed action, regret, confidence, logprobs)
  errors.jsonl       failed API calls (these are retried on the next invocation)
  summary.csv        per (label, model) aggregates
Re-running the same config resumes: finished decisions are skipped.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .games import get_game
from .llm import ModelSpec, ModelUnavailable, TogetherClient, load_api_key
from .summarize import print_table, summarize, write_csv

SYSTEM_PROMPT = (
    "You are a careful, rational decision-maker whose only goal is to maximize your own "
    "expected payoff. Reason as needed, then finish with a final line of exactly this form:\n"
    "{answer_format}"
)
CONFIDENCE_PROMPT = (
    "\nAfter that line, add one more line of the form CONFIDENCE: <0-100>, giving your "
    "probability (in percent) that your answer achieves the best possible expected payoff "
    "(within 1% of it)."
)

TOP_LEVEL_DEFAULTS = {
    "run_name": "run",
    "output_dir": "results",
    "seed": 0,
    "concurrency": 8,
    "n_instances": 20,
    "n_samples": 1,
    "verbalized_confidence": False,
    "save_reasoning": False,
    "system_prompt": SYSTEM_PROMPT,
    "model_defaults": {},
}


# ---------------------------------------------------------------------------------------
def extract_answer(text: str):
    """(text after the last 'ANSWER:', found?). No tag -> (None, False): scored as invalid,
    never guessed from the reasoning, so truncated responses cannot leak bogus actions."""
    clean = (text or "").replace("**", "").replace("`", "")
    hits = re.findall(r"ANSWER\s*[:：]\s*(.+)", clean, re.I)
    return (hits[-1].strip(), True) if hits else (None, False)


def extract_confidence(text: str):
    hits = re.findall(r"CONFIDENCE\s*[:：=]\s*(\d+(?:\.\d+)?)", (text or "").replace("**", ""), re.I)
    if not hits:
        return None
    c = float(hits[-1])
    return c / 100 if 0 <= c <= 100 else None


def expand_games(cfg):
    """Turn each games[] entry (plus its optional sweep) into concrete experiment cells."""
    cells, seen = [], set()
    for g in cfg["games"]:
        sweep = g.get("sweep") or {}
        keys = list(sweep)
        for combo in itertools.product(*[sweep[k] for k in keys]) if keys else [()]:
            difficulty = g.get("difficulty")
            params = dict(g.get("params") or {})
            suffix = []
            for k, v in zip(keys, combo):
                if k == "difficulty":
                    difficulty = v
                    suffix.append(f"d{v}")
                else:
                    params[k] = v
                    suffix.append(re.sub(r"[^A-Za-z0-9._]+", "", f"{k}{v}"))
            base = g.get("label") or g["game"]
            if difficulty is not None and "difficulty" not in keys and not g.get("label"):
                base += f"_d{difficulty}"
            label = "_".join([base] + suffix)
            if label in seen:
                raise ValueError(f"duplicate label {label!r}; give the games entry a 'label'")
            seen.add(label)
            cells.append({"label": label, "game": g["game"], "difficulty": difficulty,
                          "params": params,
                          "n_instances": g.get("n_instances", cfg["n_instances"]),
                          "n_samples": g.get("n_samples", cfg["n_samples"]),
                          "models": g.get("models")})
    return cells


def mock_text(game, inst, kind, rng):
    if kind == "mock:best" or (kind == "mock:noisy" and rng.random() < 0.5):
        action, conf = inst.best_action, 90
    else:
        action, conf = game.random_action(inst.state, rng), 40
    return f"Some reasoning.\nANSWER: {game.format_action(action)}\nCONFIDENCE: {conf}"


# ---------------------------------------------------------------------------------------
def run(cfg: dict, plan_only=False, show_prompts=False, env_file=None):
    cfg = {**TOP_LEVEL_DEFAULTS, **cfg}
    models = [ModelSpec.from_config(m, cfg["model_defaults"]) for m in cfg["models"]]
    if len({m.label for m in models}) != len(models):
        raise ValueError("model labels must be unique (set 'label' to run one model twice)")
    cells = expand_games(cfg)
    out = Path(cfg["output_dir"]) / cfg["run_name"]

    # --- build instances (deterministic per seed/label/index, so identical across models)
    instances, jobs, inst_lines = {}, [], []
    t0 = time.time()
    for c in cells:
        game = get_game(c["game"])
        params = game.resolve_params(c["difficulty"], c["params"])
        cell_models = models
        if c["models"]:
            cell_models = [m for m in models if m.label in c["models"] or m.name in c["models"]]
        for i in range(c["n_instances"]):
            inst = game.make_instance(random.Random(f"{cfg['seed']}|{c['label']}|{i}"), params)
            instances[(c["label"], i)] = (inst, c)
            inst_lines.append({"label": c["label"], "instance_id": i, "game": c["game"],
                               "difficulty": c["difficulty"], "params": params,
                               "state": inst.state, "prompt": inst.prompt,
                               "best_action": game.format_action(inst.best_action),
                               "best_value": inst.best_value, "baseline_value": inst.baseline_value})
            for m in cell_models:
                for s in range(c["n_samples"]):
                    jobs.append((c["label"], i, m, s))
    print(f"built {len(instances)} instances in {time.time() - t0:.1f}s", file=sys.stderr)

    if show_prompts:
        shown = set()
        for (label, _), (inst, _) in instances.items():
            if label not in shown:
                shown.add(label)
                fmt = get_game(inst.game).ANSWER_FORMAT
                print(f"\n===== {label}  (best: {get_game(inst.game).format_action(inst.best_action)}, "
                      f"value {inst.best_value:.4g}, baseline {inst.baseline_value:.4g})\n"
                      f"[system] {cfg['system_prompt'].format(answer_format=fmt)}\n[user]\n{inst.prompt}")
    if plan_only:
        counts = {}
        for label, _, m, _ in jobs:
            counts[(label, m.label)] = counts.get((label, m.label), 0) + 1
        print(f"\n{'label':32s} {'model':40s} calls")
        for (label, ml), n in counts.items():
            print(f"{label:32s} {ml:40s} {n}")
        print(f"total API calls: {sum(1 for j in jobs if not j[2].is_mock)}")
        return None

    # --- outputs and resume
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    with open(out / "instances.jsonl", "w") as f:
        for line in inst_lines:
            f.write(json.dumps(line) + "\n")
    done = set()
    dec_path = out / "decisions.jsonl"
    if dec_path.exists():
        for line in dec_path.open():
            r = json.loads(line)
            done.add((r["label"], r["instance_id"], r["model"], r["sample"]))
    todo = [j for j in jobs if (j[0], j[1], j[2].label, j[3]) not in done]
    print(f"{len(jobs)} decisions planned, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run", file=sys.stderr)

    client, pricing = None, {}
    if any(not m.is_mock for _, _, m, _ in todo):
        key = load_api_key(env_file)
        if not key:
            sys.exit("TOGETHER_API_KEY not found (set it or pass --env-file)")
        client = TogetherClient(key)
        try:
            pricing = client.pricing()
        except Exception as e:  # pricing is only for cost reporting
            print(f"warning: could not fetch pricing: {e}", file=sys.stderr)

    lock, dead = threading.Lock(), set()
    stats = {"n": 0, "cost": 0.0, "t0": time.time()}
    conf_suffix = CONFIDENCE_PROMPT if cfg["verbalized_confidence"] else ""

    def work(job):
        label, i, m, s = job
        if m.label in dead:
            return
        inst, cell = instances[(label, i)]
        game = get_game(inst.game)
        system = cfg["system_prompt"].format(answer_format=game.ANSWER_FORMAT) + conf_suffix
        messages = [{"role": "system", "content": system}, {"role": "user", "content": inst.prompt}]
        try:
            if m.is_mock:
                rng = random.Random(f"{cfg['seed']}|{label}|{i}|{m.label}|{s}")
                resp = {"text": mock_text(game, inst, m.name, rng), "reasoning": None,
                        "finish_reason": "stop", "usage": {}, "logprobs": None, "latency_s": 0.0}
            else:
                resp = client.chat(m, messages)
        except ModelUnavailable as e:
            with lock:
                if m.label not in dead:
                    dead.add(m.label)
                    print(f"\n!! {m.name} unavailable, skipping its jobs: {e}", file=sys.stderr)
            return
        except Exception as e:
            with lock, open(out / "errors.jsonl", "a") as f:
                f.write(json.dumps({"label": label, "instance_id": i, "model": m.label,
                                    "sample": s, "error": str(e)}) + "\n")
            return
        answer, found = extract_answer(resp["text"])
        action = game.parse(answer, inst.state) if answer is not None else None
        value = regret = norm = None
        if action is not None:
            value = game.value(action, inst.state)
            regret, norm = inst.regret(value)
        usage = resp["usage"] or {}
        pin, pout = pricing.get(m.name, (0.0, 0.0))
        cost = (usage.get("prompt_tokens", 0) * pin + usage.get("completion_tokens", 0) * pout) / 1e6
        rec = {"label": label, "instance_id": i, "game": inst.game,
               "difficulty": cell["difficulty"], "model": m.label, "model_name": m.name,
               "sample": s, "temperature": m.temperature,
               "answer_raw": answer, "answer_found": found,
               "action": game.format_action(action) if action is not None else None,
               "valid": action is not None, "value": value,
               "best_action": game.format_action(inst.best_action),
               "best_value": inst.best_value, "baseline_value": inst.baseline_value,
               "regret": regret, "norm_regret": norm,
               "confidence": extract_confidence(resp["text"]),
               "response": resp["text"], "finish_reason": resp["finish_reason"],
               "truncated": resp["finish_reason"] == "length",
               "logprobs": resp["logprobs"], "usage": usage, "cost_usd": cost,
               "latency_s": resp["latency_s"]}
        if cfg["save_reasoning"]:
            rec["reasoning"] = resp["reasoning"]
        with lock:
            with open(dec_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["n"] += 1
            stats["cost"] += cost
            if stats["n"] % 25 == 0 or stats["n"] == len(todo):
                print(f"  {stats['n']}/{len(todo)} done, {time.time() - stats['t0']:.0f}s, "
                      f"${stats['cost']:.4f}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=int(cfg["concurrency"])) as pool:
        for fut in as_completed([pool.submit(work, j) for j in todo]):
            fut.result()

    n_err = sum(1 for _ in open(out / "errors.jsonl")) if (out / "errors.jsonl").exists() else 0
    if n_err:
        print(f"warning: {out / 'errors.jsonl'} has {n_err} failed calls (all runs so far); "
              f"re-run to retry them", file=sys.stderr)
    if not dec_path.exists():
        print("no successful decisions", file=sys.stderr)
        return []
    rows = summarize(dec_path)
    write_csv(rows, out / "summary.csv")
    print_table(rows)
    print(f"\nresults in {out}", file=sys.stderr)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--env-file", help=".env file to read TOGETHER_API_KEY from")
    ap.add_argument("--plan", action="store_true", help="build instances, count calls, no API use")
    ap.add_argument("--show-prompts", action="store_true", help="print one example prompt per cell")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override a top-level config key, e.g. --set n_samples=3")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    run(cfg, plan_only=a.plan, show_prompts=a.show_prompts, env_file=a.env_file)


if __name__ == "__main__":
    main()

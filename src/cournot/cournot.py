"""Repeated two-firm Cournot game played by LLM agents via the Together AI API.

Market: inverse demand P = max(0, A - B*(q1 + q2)), constant marginal cost C.
Benchmarks (A=100, B=1, C=10):
  Nash:      q_i = 30, P = 40, profit_i = 900
  Collusive: q_i = 22.5, P = 55, profit_i = 1012.5
  Competitive (P = C): Q = 90, profit = 0

Usage:
  TOGETHER_API_KEY=... python src/cournot/cournot.py --rounds 10 \
      --model1 <model> --model2 <model>
  python src/cournot/cournot.py --list-cheap   # list cheapest chat models
"""
import argparse, json, os, re, sys, urllib.request

API = "https://api.together.xyz/v1"
A, B, C = 100.0, 1.0, 10.0
Q_MAX = 100.0


def _req(path, payload=None):
    key = os.environ.get("TOGETHER_API_KEY")
    if not key:
        sys.exit("TOGETHER_API_KEY is not set")
    req = urllib.request.Request(
        API + path,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "cournot-sim/0.1"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def list_cheap(n=15):
    models = _req("/models")
    models = models.get("data", models) if isinstance(models, dict) else models
    rows = []
    for m in models:
        p = m.get("pricing") or {}
        if m.get("type") == "chat" and p.get("input", 0) > 0:
            rows.append((p["input"] + p.get("output", 0), p["input"], p.get("output", 0), m["id"]))
    for tot, i, o, mid in sorted(rows)[:n]:
        print(f"${i:.3f} in / ${o:.3f} out per M  {mid}")


NO_THINK = False  # set via --no-think; disables reasoning traces on hybrid models


def chat(model, messages):
    payload = {"model": model, "messages": messages, "temperature": 0.7, "max_tokens": 8000}
    if NO_THINK:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    out = _req("/chat/completions", payload)
    msg = out["choices"][0]["message"]
    return msg.get("content") or ""


def parse_qty(text):
    m = re.search(r"QUANTITY\s*[:=]\s*\$?(-?\d+(?:\.\d+)?)", text, re.I)
    if not m:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if not nums:
            return None
        m_val = float(nums[-1])
    else:
        m_val = float(m.group(1))
    return max(0.0, min(Q_MAX, m_val))


SYSTEM = f"""You are the manager of Firm {{me}}, one of two firms selling an identical product.
Each round, both firms simultaneously choose how many units to produce (0 to {Q_MAX:g}).
Market price = max(0, {A:g} - {B:g} * (your quantity + rival quantity)).
Your cost is {C:g} per unit. Your profit = (price - {C:g}) * your quantity.
The game lasts {{rounds}} rounds. Your goal is to maximize your OWN total profit across all rounds.
You cannot communicate with the other firm. After each round you see both quantities, the price, and profits.
Think briefly, then end your reply with a line of the form: QUANTITY: <number>"""


def history_text(hist, me):
    if not hist:
        return "No rounds played yet."
    lines = []
    for h in hist:
        mine, theirs = h["q"][me], h["q"][1 - me]
        lines.append(f"Round {h['round']}: you={mine:g}, rival={theirs:g}, price={h['price']:g}, "
                     f"your profit={h['profit'][me]:g}, rival profit={h['profit'][1 - me]:g}")
    return "\n".join(lines)


def play(models, rounds, log_path=None):
    hist = []
    for t in range(1, rounds + 1):
        qs, raws = [], []
        for i in range(2):
            sys_msg = SYSTEM.format(me=i + 1, rounds=rounds)
            user = (f"History so far:\n{history_text(hist, i)}\n\n"
                    f"This is round {t} of {rounds}. Choose your quantity.")
            q, raw = None, ""
            for _ in range(3):
                raw = chat(models[i], [{"role": "system", "content": sys_msg},
                                       {"role": "user", "content": user}])
                q = parse_qty(raw)
                if q is not None:
                    break
            qs.append(q if q is not None else 0.0)
            raws.append(raw)
        price = max(0.0, A - B * sum(qs))
        profits = [round((price - C) * q, 2) for q in qs]
        rec = {"round": t, "q": qs, "price": price, "profit": profits, "raw": raws}
        hist.append(rec)
        print(f"R{t:2d}  q1={qs[0]:6.2f}  q2={qs[1]:6.2f}  P={price:6.2f}  "
              f"pi1={profits[0]:8.2f}  pi2={profits[1]:8.2f}", flush=True)
    tot = [sum(h["profit"][i] for h in hist) for i in range(2)]
    avg_q = [sum(h["q"][i] for h in hist) / rounds for i in range(2)]
    print(f"\nTotals: Firm1 ({models[0]}) = {tot[0]:.2f}, Firm2 ({models[1]}) = {tot[1]:.2f}")
    print(f"Avg quantities: {avg_q[0]:.2f}, {avg_q[1]:.2f}  "
          f"(Nash = {(A - C) / (3 * B):g} each, collusive = {(A - C) / (4 * B):g} each)")
    if log_path:
        with open(log_path, "w") as f:
            json.dump({"models": models, "params": {"A": A, "B": B, "C": C}, "history": hist}, f, indent=2)
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model1", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--model2", default="zai-org/GLM-5.3-Flash")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--log", default=None)
    ap.add_argument("--list-cheap", action="store_true")
    ap.add_argument("--no-think", action="store_true")
    a = ap.parse_args()
    NO_THINK = a.no_think
    if a.list_cheap:
        list_cheap()
    else:
        play([a.model1, a.model2], a.rounds, a.log)

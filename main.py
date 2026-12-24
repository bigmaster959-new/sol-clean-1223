"""Clean hourly Solana paper bot, built for a quiet tape.

Protocol recap: a hello line opens the run (universe, caps, fees), then
batch lines stream in, each with that hour's bar for every symbol and the
account snapshot; the bot answers each batch with one reply line of orders
and stops at done. Fills land at the following bar's open, never the close
that inspired them, so sizing stays modest and slippage caps stay honest.

The idea: prefer coins whose 6h and 16h gains are large relative to their
own hourly wobble (a Sharpe-flavoured ranking), hold up to four, let the
share of rising coins set total exposure, exit anything 4.5% under cost,
and rotate every six bars. Deterministic, long only, standard library only.
"""

import json
import math
import sys

SHORT_H = 6
LONG_H = 16
ROTATE_H = 6
MAX_NAMES = 4
CUT_AT = -0.045
WOBBLE_WEIGHT = 0.9
ACCEPT_BPS = 350
WARM_BARS = 6
NEED_TRADES = 10
FORCE_FROM = 36


def pct_change(closes, span):
    if len(closes) <= span:
        return None
    a, b = closes[-1 - span], closes[-1]
    if not a or not b:
        return None
    return b / a - 1.0


def wobble(closes, span=14):
    """Population st-dev of the last `span` hourly log steps."""
    steps = []
    window = closes[-(span + 1):]
    for before, after in zip(window, window[1:]):
        if before and after:
            steps.append(math.log(after / before))
    if len(steps) < 3:
        return 0.012
    avg = sum(steps) / len(steps)
    return max(0.0015, math.sqrt(sum((s - avg) ** 2 for s in steps) / len(steps)))


def new_state(hello):
    return {
        "hello": hello,
        "names": [s["symbol"] for s in hello["symbols"]],
        "meta": {s["symbol"]: s for s in hello["symbols"]},
        "history": {s["symbol"]: [] for s in hello["symbols"]},
        "last_bar": {},
        "cash": int(hello["capital"]["quote_units"]),
        "equity": int(hello["capital"]["quote_units"]),
        "held": {},
        "warmup": int(hello.get("warmup_bars", 0)),
        "fills_seen": 0,
        "orders_sent": 0,
        "queued": None,
        "rotate_at": None,
        "tag": 0,
    }


def tag(state):
    state["tag"] += 1
    return "c%d" % state["tag"]


def ingest(state, batch):
    fresh = {bar["symbol"]: bar for bar in batch.get("bars", [])}
    for name in state["names"]:
        bar = fresh.get(name)
        if bar is not None:
            state["last_bar"][name] = bar
        state["history"][name].append(int(bar["c"]) if bar else None)
    state["fills_seen"] += sum(1 for f in batch.get("fills", []) if f.get("status") == "filled")
    acct = batch["account"]
    state["cash"] = int(acct["cash_quote_units"])
    state["equity"] = int(acct["equity_quote_units"])
    state["held"] = {
        p["symbol"]: {"qty": int(p["qty"]), "cost": int(p["cost_quote_units"])}
        for p in acct.get("positions", []) if int(p["qty"]) > 0
    }


def position_value(state, name):
    pos = state["held"].get(name)
    bar = state["last_bar"].get(name)
    if not pos or not bar:
        return 0
    meta = state["meta"][name]
    num = pos["qty"] * int(bar["c"]) * 10 ** int(state["hello"]["capital"]["quote_scale"])
    return num // 10 ** (int(meta["qty_scale"]) + int(meta["price_scale"]))


def leaderboard(state):
    """Coins ranked by gain per unit of wobble; also returns market breadth."""
    rows = []
    risers = 0
    counted = 0
    for name in state["names"]:
        closes = state["history"][name]
        quick = pct_change(closes, SHORT_H)
        slower = pct_change(closes, LONG_H)
        tape = pct_change(closes, 10)
        if tape is not None:
            counted += 1
            risers += 1 if tape > 0 else 0
        if quick is None:
            continue
        slower = quick if slower is None else slower
        noise = wobble(closes)
        # Reward steady climbs, punish coins that only look good because
        # they swing wildly; a small raw-momentum term breaks near-ties.
        quality = (0.58 * quick + 0.42 * slower) / (noise * math.sqrt(SHORT_H) + 0.004)
        score = quality - WOBBLE_WEIGHT * noise + 0.35 * quick
        rows.append({"name": name, "score": score, "quick": quick, "noise": noise})
    rows.sort(key=lambda r: (-r["score"], r["name"]))
    breadth = risers / counted if counted else 0.5
    return rows, breadth


def exposure_for(breadth, rows):
    """Total invested fraction and the score a coin must beat to be bought."""
    typical = sorted(r["quick"] for r in rows)[len(rows) // 2] if rows else 0.0
    if breadth >= 0.62 and typical > 0:
        return 0.82, 0.0
    if breadth >= 0.42:
        return 0.55, 0.08
    if breadth >= 0.28:
        return 0.34, 0.22
    return 0.16, 0.40


def open_positions(state, targets, exposure):
    caps = state["hello"]["caps"]
    minimum = int(state["hello"]["fees"]["min_notional_quote_units"])
    slots = min(MAX_NAMES, int(caps["max_open_positions"])) - len(state["held"])
    fresh = [n for n in targets if n not in state["held"] and n in state["last_bar"]]
    fresh = fresh[:max(0, slots)]
    if not fresh:
        return []
    invested = sum(position_value(state, n) for n in state["held"])
    headroom = min(state["cash"], max(0, int(state["equity"] * exposure) - invested))
    per_name = headroom // len(fresh)
    per_name = min(per_name, int(int(caps["max_weight_bps"]) * state["equity"] // 10000 * 0.95))
    if per_name < minimum:
        return []
    return [
        {"side": "buy", "client_id": tag(state), "symbol": n,
         "notional_quote_units": str(per_name), "max_slippage_bps": ACCEPT_BPS}
        for n in fresh
    ]


def close_position(state, name):
    return {"side": "sell", "client_id": tag(state), "symbol": name,
            "qty": str(state["held"][name]["qty"]), "max_slippage_bps": ACCEPT_BPS}


def choose_orders(state, seq):
    if seq < state["warmup"]:
        return []
    if state["queued"] is not None:
        targets, exposure = state["queued"]
        state["queued"] = None
        return open_positions(state, targets, exposure)

    # Hard exits before anything clever: a holding deep under water goes.
    exits = [n for n in sorted(state["held"])
             if state["held"][n]["cost"] > 0
             and position_value(state, n) / state["held"][n]["cost"] - 1.0 <= CUT_AT]
    if exits:
        return [close_position(state, n) for n in exits]

    if state["rotate_at"] is None:
        state["rotate_at"] = max(WARM_BARS, state["warmup"])
    behind = seq >= FORCE_FROM and state["fills_seen"] + state["orders_sent"] < NEED_TRADES
    if seq < state["rotate_at"] and not behind:
        return []
    state["rotate_at"] = seq + ROTATE_H

    rows, breadth = leaderboard(state)
    if not rows:
        return []
    exposure, hurdle = exposure_for(breadth, rows)
    targets = [r["name"] for r in rows[:MAX_NAMES] if r["score"] > hurdle and r["quick"] > -0.01]
    if behind and len(targets) < 3:
        # Minimum-trade guardrail: take the three steadiest names at a
        # modest size instead of finishing the window nearly idle.
        targets = [r["name"] for r in rows[:3]]
        exposure = max(exposure, 0.42)
    dropping = [n for n in sorted(state["held"]) if n not in targets]
    if behind and not dropping and state["held"]:
        outsider = next((r["name"] for r in rows if r["name"] not in state["held"]), None)
        weakest = next((r["name"] for r in reversed(rows) if r["name"] in state["held"]), None)
        if outsider and weakest:
            dropping = [weakest]
            targets = [n for n in targets if n != weakest] + [outsider]
    if dropping:
        state["queued"] = (targets, exposure)
        return [close_position(state, n) for n in dropping]
    return open_positions(state, targets, exposure)


def run():
    state = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        message = json.loads(line)
        if message.get("type") == "hello":
            state = new_state(message)
        elif message.get("type") == "batch" and state is not None:
            ingest(state, message)
            orders = choose_orders(state, int(message["seq"]))
            orders = orders[:int(state["hello"]["caps"]["max_orders_per_bar"])]
            state["orders_sent"] += len(orders)
            sys.stdout.write(json.dumps(
                {"type": "reply", "seq": int(message["seq"]), "orders": orders},
                separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif message.get("type") == "done":
            break


if __name__ == "__main__":
    run()

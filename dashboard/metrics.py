"""Calculations behind the dashboard. No Streamlit or Alpaca imports, so they can be tested alone."""
import pandas as pd

LOCAL_TZ = "America/Los_Angeles"
SCAN_GAP = pd.Timedelta(minutes=10)   # a longer pause between rows means a new scan
BAR_LENGTH = pd.Timedelta(hours=4)

# The current BUY model's training label (champion_params_20260718_155350.json)
TARGET_GAIN = 0.010
TARGET_LOSS = 0.008
TARGET_BARS = 12


def exit_reason(order_type):
    """Name an exit from the sell order that filled.

    Bracket legs are stop or limit orders. The bot's own exits (SELL signal or
    maximum holding time) go through close_position(), a market order.
    """
    if order_type in ("stop", "stop_limit", "trailing_stop"):
        return "🛑 Stop Loss"
    if order_type == "limit":
        return "✅ Take Profit"
    return "🤖 Bot Sell"


def match_trades(fills):
    """Pair buys with sells per symbol, oldest shares first, by quantity.

    Returns one row per matched piece, plus one row per unsold remainder (no
    exit). Sold shares whose buy isn't in `fills` are ignored.
    """
    trades = []
    for symbol, group in fills.sort_values("filled_at", kind="stable").groupby("symbol"):
        lots = []
        for f in group.itertuples():
            if f.side == "buy":
                lots.append([f, f.qty])
                continue
            left = f.qty
            while left > 1e-9 and lots:
                buy, available = lots[0]
                qty = min(left, available)
                trades.append(_trade(symbol, buy, qty, f))
                left -= qty
                lots[0][1] -= qty
                if lots[0][1] <= 1e-9:
                    lots.pop(0)
        trades += [_trade(symbol, buy, qty, None) for buy, qty in lots]
    return pd.DataFrame(trades)


def _trade(symbol, buy, qty, sell):
    closed = sell is not None
    return {
        "symbol": symbol,
        "qty": qty,
        "buy_order_id": buy.order_id,
        "entry_at": buy.filled_at,
        "entry_price": buy.fill_price,
        "exit_at": sell.filled_at if closed else pd.NaT,
        "exit_price": sell.fill_price if closed else float("nan"),
        "pl": (sell.fill_price - buy.fill_price) * qty if closed else float("nan"),
        "pl_pct": (sell.fill_price / buy.fill_price - 1) * 100 if closed else float("nan"),
        "exit_via": exit_reason(sell.order_type) if closed else "⏳ Open",
    }


def current_model_signals(signals):
    """Rows logged since the current BUY model went live, with a scan number.

    Each model has its own threshold, so the last threshold change marks the start.
    """
    signals = signals.sort_values("timestamp", kind="stable")
    buys = signals[signals["side"] == "BUY"]
    if buys.empty:
        return signals.assign(scan=pd.Series(dtype=int))
    older = buys[buys["threshold"] != buys["threshold"].iloc[-1]]
    if not older.empty:
        signals = signals[signals["timestamp"] > older["timestamp"].iloc[-1]]
    return signals.assign(scan=(signals["timestamp"].diff() > SCAN_GAP).cumsum())


def hit_target(bars, signal_at, now):
    """Did the price rise TARGET_GAIN before falling TARGET_LOSS, within TARGET_BARS?

    Entry is the open of the first bar that starts after the signal. Returns
    None until every bar in the window has finished. A bar that touches both
    levels counts as a miss, as it does in training.
    """
    start = bars.index.searchsorted(signal_at)
    window = bars.iloc[start:start + TARGET_BARS]
    if len(window) < TARGET_BARS or window.index[-1] + BAR_LENGTH > now:
        return None
    entry = window["open"].iloc[0]
    for high, low in zip(window["high"], window["low"]):
        if low <= entry * (1 - TARGET_LOSS):
            return False
        if high >= entry * (1 + TARGET_GAIN):
            return True
    return False


def add_outcomes(buys, bars_by_symbol, now):
    """Add a `hit` column: True, False, or None when it can't be judged yet."""
    hits = [
        hit_target(bars_by_symbol[r.symbol], r.timestamp, now) if r.symbol in bars_by_symbol else None
        for r in buys.itertuples()
    ]
    return buys.assign(hit=pd.Series(hits, index=buys.index, dtype=object))


def hit_rate_by_score(buys, threshold):
    """Hit rate per score band. The last band is everything at or above the threshold."""
    judged = buys[buys["hit"].notna()]
    edges = [e for e in (0, 0.5, 0.6, 0.7, 0.75) if e < threshold] + [threshold, 1.01]
    rows = []
    for low, high in zip(edges, edges[1:]):
        band = judged[(judged["probability"] >= low) & (judged["probability"] < high)]
        cleared = low == threshold
        label = f"{threshold:.2f} and up" if cleared else f"{low:.2f}–{high:.2f}"
        rows.append({
            "band": label,
            "cleared": cleared,
            "scores": len(band),
            "hits": int(band["hit"].sum()),
            "rate": band["hit"].mean() * 100 if len(band) else float("nan"),
        })
    return pd.DataFrame(rows)

"""
Simulate stock-picking rules as the live bot would trade them.

walk_forward.py scores every bar's top 5 picks as separate trades. This replays
one account through time with the bot's limits instead:

  - two scans a day (closes of the 12:00 and 16:00 UTC 4h bars), up to 5 buys each
  - 20 position slots, $1,000 per position, 7-day cooldown after leaving a stock
  - -2% stop / +2.5% target; a bar that opens past the stop fills at the open
  - max hold: after 12 bars, sold at the next scan if flat or losing
  - --sell-gain 0.005 sells at any scan showing +0.5%, which is how the live SELL
    model behaves in practice (it has said "sell" every time it was asked)

Rules (--rule): calm = lowest trailing 30-bar volatility, wild = highest,
random = random picks (the control), or a scores file from walk_forward.py
--save-scores (each of its models is simulated on its own).

Known limits: 4h bars include some pre-market and after-hours trading, where real
bracket orders don't fire; ties inside a bar go to the stop; stocks come from the
training data, which holds only some of the names the live screener returns.

Usage:
    poetry run python ml/portfolio_sim.py --universe 12
    poetry run python ml/portfolio_sim.py --rule calm wild random --cost-bps 5
    poetry run python ml/portfolio_sim.py --write-names saved_data/liquid_names.csv
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_collection.bar_filters import regular_hours_only
from data_collection.non_stocks import NON_STOCKS

STOP, TARGET, MAX_HOLD = 0.02, 0.025, 12
SLOTS, BUYS_PER_SCAN, COOLDOWN_DAYS, SIZE = 20, 5, 7, 1000.0
SCAN_HOURS = (12, 16)        # UTC start hour of the bars whose close is a scan
MIN_PRICE, MIN_DOLLAR_VOLUME = 10, 100_000_000
STALE_BARS = 10              # no bars for this long = delisted: close at the last price


def _load(path):
    raw = pd.read_parquet(path, columns=['open', 'high', 'low', 'close', 'volume'])
    day = raw.index.tz_convert('America/New_York').normalize()
    daily = pd.DataFrame({'v': raw['volume'].groupby(day).sum(), 'c': raw['close'].groupby(day).last()})
    return os.path.basename(path)[:-8], regular_hours_only(raw).astype(float), daily


def load_market(data_dir):
    """Wide (bar x symbol) arrays plus the daily volume and close tables."""
    files = [f for f in sorted(glob.glob(f"{data_dir}/*.parquet"))
             if os.path.basename(f)[:-8] not in NON_STOCKS]
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_load, files, chunksize=16))
    wide = {c: pd.DataFrame({s: b[c] for s, b, _ in parts}) for c in ('open', 'high', 'low', 'close')}
    vol = pd.DataFrame({s: np.log(b['close']).diff().rolling(30).std() for s, b, _ in parts})
    vol = vol.reindex(wide['close'].index)
    return wide, vol, pd.DataFrame({s: d['v'] for s, _, d in parts}), pd.DataFrame({s: d['c'] for s, _, d in parts})


def eligible_names(index, columns, daily_volume, daily_close, universe):
    """Names the bot could buy on each bar, from the previous day's figures: $10+,
    $100M+ traded, and (universe > 0) among the top N by shares traded."""
    v, c = daily_volume.shift(1), daily_close.shift(1)
    ok = (c >= MIN_PRICE) & (v * c >= MIN_DOLLAR_VOLUME)
    if universe:
        ok &= v.where(ok).rank(axis=1, ascending=False) <= universe
    return ok.reindex(index.tz_convert('America/New_York').normalize())[columns].fillna(False).values


def simulate(wide, scores, eligible, start, cost_bps=3.0, sell_gain=None):
    """Replay one account. `scores`: bar x symbol array, highest bought first.
    Costs apply to buys, stops and market sells; the target is a limit order.
    Returns (trades DataFrame, Series of account profit in $ at each bar)."""
    index, names = wide['close'].index, wide['close'].columns
    O, H, L, C = (wide[k].values for k in ('open', 'high', 'low', 'close'))
    cost = cost_bps / 1e4
    held, last_exit, trades, realized, curve = {}, {}, [], 0.0, []

    def close(j, price, i, why, charged=True):
        nonlocal realized
        p = held.pop(j)
        ret = price * (1 - cost if charged else 1) / p['paid'] - 1
        realized += SIZE * ret
        last_exit[j] = index[i]
        trades.append((names[j], index[p['i']], index[i], ret, p['bars'], why))

    for i in range(index.searchsorted(start), len(index)):
        for j in list(held):
            p = held[j]
            if np.isnan(C[i, j]):
                p['missing'] += 1
                if p['missing'] >= STALE_BARS:
                    close(j, p['last'], i, 'delisted')
                continue
            p['missing'], p['bars'] = 0, p['bars'] + 1
            stop, target = p['entry'] * (1 - STOP), p['entry'] * (1 + TARGET)
            if O[i, j] >= target:
                close(j, O[i, j], i, 'target', charged=False)
            elif L[i, j] <= stop:
                close(j, min(stop, O[i, j]), i, 'stop')
            elif H[i, j] >= target:
                close(j, target, i, 'target', charged=False)
            else:
                p['last'] = C[i, j]
        if index[i].hour in SCAN_HOURS:
            for j in list(held):
                p = held[j]
                gain = p['last'] / p['entry'] - 1
                if p['bars'] >= MAX_HOLD and gain <= 0:
                    close(j, p['last'], i, 'max_hold')
                elif sell_gain is not None and p['bars'] > 0 and gain >= sell_gain:
                    close(j, p['last'], i, 'sell_gain')
            room = min(BUYS_PER_SCAN, SLOTS - len(held))
            if room > 0:
                ok = eligible[i] & ~np.isnan(scores[i]) & ~np.isnan(C[i])
                for j in np.argsort(-np.where(ok, scores[i], -np.inf), kind='stable'):
                    if room == 0 or not ok[j]:
                        break
                    if j in held or (j in last_exit and
                                     index[i] - last_exit[j] < pd.Timedelta(days=COOLDOWN_DAYS)):
                        continue
                    held[j] = {'entry': C[i, j], 'paid': C[i, j] * (1 + cost), 'last': C[i, j],
                               'i': i, 'bars': 0, 'missing': 0}
                    room -= 1
        curve.append((index[i], realized + sum(SIZE * (p['last'] / p['paid'] - 1) for p in held.values()),
                      len(held)))
    curve = pd.DataFrame(curve, columns=['time', 'profit', 'held']).set_index('time')
    return pd.DataFrame(trades, columns=['symbol', 'bought', 'sold', 'ret', 'bars', 'why']), curve


def summarize(trades, curve):
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    capital = SLOTS * SIZE
    by_year = curve['profit'].groupby(curve.index.year).last().diff()
    by_year.iloc[0] = curve['profit'].groupby(curve.index.year).last().iloc[0]
    return {
        'trades': len(trades), 'win_rate': (trades['ret'] > 0).mean(), 'per_trade': trades['ret'].mean() * 100,
        'profit': curve['profit'].iloc[-1], 'per_year': curve['profit'].iloc[-1] / capital / years * 100,
        'worst_drop': (curve['profit'] - curve['profit'].cummax().clip(lower=0)).min() / capital * 100,
        'slots_used': curve['held'].mean(), 'by_year': by_year.round(0).to_dict(),
    }


def main():
    ap = argparse.ArgumentParser(description="Simulate picking rules with the live bot's limits")
    ap.add_argument('--data-dir', default='saved_data/historical_4h_202612')
    ap.add_argument('--rule', nargs='+', default=['calm', 'random'], help='calm, wild, random, or a scores file')
    ap.add_argument('--universe', type=int, default=0, help='Top N by shares traded; 0 = every $100M+ name')
    ap.add_argument('--start', default='2023-02-04')
    ap.add_argument('--cost-bps', type=float, default=3.0, help='Cost per side in basis points')
    ap.add_argument('--sell-gain', type=float, default=None, help='Sell at any scan showing this gain')
    ap.add_argument('--random-runs', type=int, default=20)
    ap.add_argument('--names', help='CSV with a symbol column: only trade these stocks')
    ap.add_argument('--write-names', help='Save the stocks available on 20+ days to this CSV and stop')
    args = ap.parse_args()

    wide, vol, dvol, dclose = load_market(args.data_dir)
    index, cols = wide['close'].index, wide['close'].columns
    ok = eligible_names(index, cols, dvol, dclose, args.universe)
    start = pd.Timestamp(args.start, tz='UTC')
    if args.write_names:
        days = pd.DataFrame(ok[index >= start], index=index[index >= start]).groupby(lambda t: t.date()).any().sum()
        names = cols[(days >= 20).values]
        pd.DataFrame({'symbol': names}).to_csv(args.write_names, index=False)
        print(f"{len(names)} names saved to {args.write_names}")
        return
    if args.names:
        ok &= cols.isin(pd.read_csv(args.names, keep_default_na=False)['symbol'])
    print(f"{ok[index >= start].sum(axis=1).mean():.0f} names available per scan, {args.start} to {index[-1].date()}, "
          f"{args.cost_bps:g} bps per side, sell-gain {args.sell_gain}")
    for rule in args.rule:
        runs = args.random_runs if rule == 'random' else 1
        if rule not in ('calm', 'wild', 'random'):
            saved = pd.read_parquet(rule)
            runs = sum(c.startswith('score') for c in saved.columns)
        out = []
        for seed in range(runs):
            if rule in ('calm', 'wild'):
                scores = vol.values * (-1 if rule == 'calm' else 1)
            elif rule == 'random':
                scores = np.random.default_rng(seed).random(vol.shape)
            else:
                scores = saved.pivot(index='time', columns='symbol', values=f'score{seed}').reindex(
                    index=index, columns=cols).values
            out.append(summarize(*simulate(wide, scores, ok, start, args.cost_bps, args.sell_gain)))
        o = pd.DataFrame(out)
        m = o.drop(columns='by_year').mean()
        extra = f"  (runs: {o['per_year'].min():+.1f}% to {o['per_year'].max():+.1f}%)" if runs > 1 else f"  {out[0]['by_year']}"
        print(f"{os.path.basename(rule):>10}: {m['per_year']:+.1f}%/yr on ${SLOTS * SIZE:,.0f}, {m['trades']:.0f} trades, "
              f"{m['per_trade']:+.3f}%/trade, {m['win_rate']:.0%} wins, worst drop {m['worst_drop']:.1f}%, "
              f"{m['slots_used']:.1f} slots used{extra}")


if __name__ == '__main__':
    main()

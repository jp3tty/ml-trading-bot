"""
Walk-Forward Validation for the BUY Detector

binary_search.py splits train/test with train_test_split(shuffle=False) on rows
concatenated symbol-by-symbol, so its "test set" is the last ~20% of *symbols*
over the same dates as training — market-wide moves leak across the split.
This script instead splits by date:

  - Expanding-window folds: train on everything before a test window, test on
    the next `--test-months` months, step forward, repeat.
  - Purge: a training row is dropped if its label window (the next `horizon`
    bars) reaches into the test window, so no training label sees test prices.

For comparison it also re-runs the legacy symbol-ordered split on the same data,
so the size of the leak is visible directly.

Per fold it reports ROC-AUC, PR-AUC (and lift over the base rate), precision at
the champion's frozen threshold, and top-k-per-bar precision — the closest
offline analogue of the live bot buying the top 5 scored names per run.

It also reports the *live-rules return* of those top-k picks: what each pick
would have returned under the live bracket (LIVE_TP / LIVE_SL, exiting at the
close after `LIVE_HOLD` bars otherwise). Unlike ROC-AUC this doesn't depend on
the training label, so it is the yardstick for comparing models trained on
different labels (--take-profit/--stop-loss/--horizon overrides).

Usage:
    poetry run python ml/walk_forward.py                       # latest champion params, 400 random symbols
    poetry run python ml/walk_forward.py --max-files 0         # all symbols (training PC)
    poetry run python ml/walk_forward.py --params models/binary_search_results/champion_params_<ts>.json
    poetry run python ml/walk_forward.py --take-profit 0.025 --stop-loss 0.02 --min-price 10   # live-aligned labels
"""

import argparse
import glob
import json
import logging
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.binary_feature_builder import BinaryFeatureBuilder
from ml.binary_search import BinaryHyperparameterSearch
from data_collection.bar_filters import LEGACY_DIRS, regular_hours_only, wants_regular_hours
from data_collection.non_stocks import NON_STOCKS

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

RESULTS_DIR = "models/walk_forward_results"
CACHE_DIR = "saved_data/feature_cache"

VOL_WINDOW = 30   # bars of trailing realized vol for the volatility-only control

# Live bracket (ml_trader.py STOP_LOSS_PCT / TAKE_PROFIT_PCT) and max-hold bars
LIVE_TP, LIVE_SL, LIVE_HOLD = 0.025, 0.020, 12


def latest_champion_params(results_dir="models/binary_search_results"):
    files = sorted(glob.glob(f"{results_dir}/champion_params_*.json"))
    if not files:
        raise FileNotFoundError(f"No champion_params_*.json in {results_dir}")
    return files[-1]


def _cache_key(p):
    return (f"v2_w{p['window_size']}_h{p['horizon']}_"
            f"tp{p['take_profit']}_sl{p['stop_loss']}_combined")


def live_rules_returns(close, high, low):
    """Return per bar if bought at that bar's close under the live bracket:
    +LIVE_TP if the take-profit is touched first, -LIVE_SL if the stop is
    (same-bar ties go to the stop), else close-to-close after LIVE_HOLD bars.
    NaN where fewer than LIVE_HOLD future bars exist."""
    n = len(close)
    out = np.full(n, np.nan)
    for i in range(n - LIVE_HOLD):
        hu = np.flatnonzero(high[i + 1:i + 1 + LIVE_HOLD] >= close[i] * (1 + LIVE_TP))
        hd = np.flatnonzero(low[i + 1:i + 1 + LIVE_HOLD] <= close[i] * (1 - LIVE_SL))
        fu = hu[0] if len(hu) else LIVE_HOLD
        fd = hd[0] if len(hd) else LIVE_HOLD
        if fd < LIVE_HOLD and fd <= fu:
            out[i] = -LIVE_SL
        elif fu < LIVE_HOLD:
            out[i] = LIVE_TP
        else:
            out[i] = close[i + LIVE_HOLD] / close[i] - 1
    return out


def build_symbol(args):
    """Build features for one parquet file.
    Returns (symbol, X, y, times, label_end, price, live_ret) or None.

    `times` is each sample's label-bar timestamp; `label_end` is the timestamp of
    the last bar its triple-barrier label looked at (used for purging); `price`
    is the close at that bar; `live_ret` is its live-rules return.
    """
    filepath, params, cache_dir = args
    symbol = os.path.splitext(os.path.basename(filepath))[0]
    data_tag = os.path.basename(os.path.dirname(os.path.abspath(filepath)))
    rth = wants_regular_hours(data_tag)
    key = _cache_key(params) + ('' if data_tag in LEGACY_DIRS else f"_{data_tag}_rth")
    cache_path = os.path.join(cache_dir, key, f"{symbol}.npz") if cache_dir else None

    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        return symbol, d['X'], d['y'], d['times'], d['label_end'], d['price'], d['live_ret']

    try:
        df = pd.read_parquet(filepath)
        if rth:
            df = regular_hours_only(df)
        if len(df) < 100:
            return None
        fb = BinaryFeatureBuilder(
            window_size=params['window_size'],
            horizon=params['horizon'],
            take_profit=params['take_profit'],
            stop_loss=params['stop_loss'],
            feature_mode='combined',
        )
        X, y = fb.build_features(df)
        if len(X) == 0:
            return None

        idx = pd.DatetimeIndex(df.index)
        times = pd.DatetimeIndex(fb.sample_times)
        pos = idx.get_indexer(times)
        end_pos = np.minimum(pos + params['horizon'], len(idx) - 1)
        cols = {c.lower(): c for c in df.columns}
        close = df[cols['close']].values.astype(float)
        live = live_rules_returns(close, df[cols['high']].values.astype(float),
                                  df[cols['low']].values.astype(float))

        out = (
            symbol,
            X.reshape(len(X), -1).astype(np.float32),
            y.astype(np.int8),
            times.asi8,
            idx[end_pos].asi8,
            close[pos].astype(np.float32),
            live[pos].astype(np.float32),
        )
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez(cache_path, X=out[1], y=out[2], times=out[3], label_end=out[4],
                     price=out[5], live_ret=out[6])
        return out
    except Exception as e:
        logging.warning(f"{symbol}: {e}")
        return None


def trailing_vol(parquet_path, times_ns):
    """30-bar realized vol of log close returns at each sample time (NaN if unknown)."""
    try:
        df = pd.read_parquet(parquet_path, columns=['close'])
        if wants_regular_hours(os.path.dirname(parquet_path)):
            df = regular_hours_only(df)
    except Exception:
        return np.full(len(times_ns), np.nan)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize('UTC') if idx.tz is None else idx.tz_convert('UTC')
    vol = np.log(df['close'].astype(float)).diff().rolling(VOL_WINDOW).std().values
    pos = idx.get_indexer(pd.to_datetime(times_ns, utc=True))
    out = np.full(len(times_ns), np.nan)
    ok = pos >= 0
    out[ok] = vol[pos[ok]]
    return out


def market_columns(context_dir):
    """Market conditions at each regular-hours bar, from SPY and VIXY 4h bars:
    SPY trailing vol, SPY return over VOL_WINDOW bars (~2 weeks), SPY distance from
    its 130-bar average (~11 weeks), and VIXY return over 10 bars (~4 days)."""
    close = {s: regular_hours_only(pd.read_parquet(f"{context_dir}/4h/{s}.parquet"))['close'].astype(float)
             for s in ('SPY', 'VIXY')}
    spy, vixy = close['SPY'], close['VIXY'].reindex(close['SPY'].index).ffill()
    return pd.DataFrame({
        'spy_vol': np.log(spy).diff().rolling(VOL_WINDOW).std(),
        'spy_ret': spy.pct_change(VOL_WINDOW),
        'spy_vs_avg': spy / spy.rolling(130).mean() - 1,
        'vixy_ret': vixy.pct_change(10),
    })


def extra_features(kind, times, vol, context_dir=None):
    """Step 5 columns that need other symbols' bars, so they can't live in the
    per-symbol cache. Uses only the bar being scored and earlier ones.

    market:   the market_columns() of the bar. The same for every stock on a bar, so
              they can only help by changing how the model reads its other features.

    vol-rank: (1) the stock's trailing-vol percentile among all names on the bar
              (0 = calmest, 1 = most volatile), (2) log of its vol / the bar's median.
    noise:    two random columns. A placebo: shows how far results move when the
              added columns carry no information.
    """
    if kind == 'noise':
        return np.random.default_rng(42).random((len(times), 2), dtype=np.float32)
    if kind == 'market':
        mkt = market_columns(context_dir)
        pos = mkt.index.get_indexer(pd.to_datetime(times, utc=True))
        if (pos < 0).mean() > 0.001:
            raise ValueError(f"{(pos < 0).mean():.1%} of samples have no SPY bar in {context_dir}; "
                             "does it cover the same dates as --data-dir?")
        cols = mkt.values[pos]
        cols[pos < 0] = np.nan
        return cols.astype(np.float32)
    df = pd.DataFrame({'t': times, 'v': vol})
    bar = df.groupby('t')['v']
    rank = (bar.rank() - 1) / (bar.transform('count') - 1).clip(lower=1)
    floor = 1e-6   # a price that never moved has vol 0
    vs_median = np.log(df['v'].clip(lower=floor) / bar.transform('median').clip(lower=floor))
    return np.column_stack([rank, vs_median]).astype(np.float32)


def topk_per_bar(times, y_true, y_proba, live_ret, k):
    """At each bar timestamp, take the k highest-scored symbols. Returns their
    label hit rate and mean live-rules return, the all-symbol equivalents over
    the same bars, and the number of picks."""
    df = pd.DataFrame({'t': times, 'y': y_true, 'p': y_proba, 'r': live_ret})
    df = df[df.groupby('t')['t'].transform('size') > k]   # only bars with a real choice
    if df.empty:
        return np.nan, np.nan, np.nan, np.nan, 0
    top = df.sort_values('p', ascending=False).groupby('t').head(k)
    return top['y'].mean(), df['y'].mean(), top['r'].mean(), df['r'].mean(), len(top)


def topk_calm_half(times, y_proba, vol, live_ret, k):
    """Model top-k drawn only from each bar's calmer half (vol <= that bar's median).
    Same bars as topk_per_bar (bars with more than k names); names with unknown
    vol are excluded. Returns (mean live-rules return of the picks, number of picks)."""
    df = pd.DataFrame({'t': times, 'p': y_proba, 'v': vol, 'r': live_ret})
    df = df[df.groupby('t')['t'].transform('size') > k]
    if df.empty:
        return np.nan, 0
    calm = df[df['v'] <= df.groupby('t')['v'].transform('median')]
    top = calm.sort_values('p', ascending=False).groupby('t').head(k)
    return top['r'].mean(), len(top)


def predict_scores(searcher, params, X_tr, y_tr, X_te, ensemble):
    """Test-set scores from each of `ensemble` models, shape (ensemble, n_test).

    One model is the champion setup unchanged. With more, each member uses its own
    seed and a random 80% of rows and columns per tree. XGBoost is deterministic
    without that sampling, so changing the seed alone would give identical models.
    """
    scores = []
    for seed in range(ensemble):
        model = searcher.get_classifier(params['classifier'], params['n_estimators'], params['max_depth'])
        if ensemble > 1:
            model.set_params(random_state=seed)
            if 'subsample' in model.get_params():
                model.set_params(subsample=0.8, colsample_bytree=0.8)
        model.fit(X_tr, y_tr)
        scores.append(model.predict_proba(X_te)[:, 1])
    return np.array(scores)


def evaluate(searcher, params, threshold, X_tr, y_tr, X_te, y_te, t_te, r_te, v_te, top_k, ensemble=1, keep_scores=None):
    scaler = StandardScaler(copy=False)   # scales the caller's arrays in place, to save memory
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    scores = predict_scores(searcher, params, X_tr, y_tr, X_te, ensemble)
    proba = scores.mean(axis=0)
    if keep_scores is not None:
        keep_scores.append(scores)

    base = y_te.mean()
    pr_auc = average_precision_score(y_te, proba)
    fired = proba >= threshold
    topk_prec, topk_base, topk_ret, topk_ret_base, topk_n = topk_per_bar(t_te, y_te, proba, r_te, top_k)
    # Each member on its own: how much the edge moves by luck of the seed
    members = {f'member{m}_top{top_k}_live_edge': topk_per_bar(t_te, y_te, s, r_te, top_k)[2] - topk_ret_base
               for m, s in enumerate(scores)} if ensemble > 1 else {}
    # Volatility-only control: same bars, ranked by trailing vol instead of the model
    _, _, v_ret, _, _ = topk_per_bar(t_te, y_te, v_te, r_te, top_k)
    # Low-volatility control: the same ranking flipped (least volatile first)
    _, _, lv_ret, _, _ = topk_per_bar(t_te, y_te, -v_te, r_te, top_k)
    # Combined: model ranking, restricted to each bar's calmer half
    c_ret, c_n = topk_calm_half(t_te, proba, v_te, r_te, top_k)
    return {
        'n_train': len(y_tr),
        'n_test': len(y_te),
        'base_rate': base,
        'roc_auc': roc_auc_score(y_te, proba),
        'pr_auc': pr_auc,
        'pr_lift': pr_auc / base if base > 0 else np.nan,
        'signals_at_thresh': int(fired.sum()),
        'precision_at_thresh': y_te[fired].mean() if fired.any() else np.nan,
        f'top{top_k}_precision': topk_prec,
        f'top{top_k}_base_rate': topk_base,
        f'top{top_k}_lift': topk_prec - topk_base,
        f'top{top_k}_n': topk_n,
        f'top{top_k}_live_ret': topk_ret,
        f'top{top_k}_live_ret_base': topk_ret_base,
        f'top{top_k}_live_edge': topk_ret - topk_ret_base,
        f'vol_top{top_k}_live_ret': v_ret,
        f'vol_top{top_k}_live_edge': v_ret - topk_ret_base,
        f'lowvol_top{top_k}_live_ret': lv_ret,
        f'lowvol_top{top_k}_live_edge': lv_ret - topk_ret_base,
        f'combo_top{top_k}_live_ret': c_ret,
        f'combo_top{top_k}_live_edge': c_ret - topk_ret_base,
        f'combo_top{top_k}_n': c_n,
        **members,
    }


def make_folds(t_min, t_max, min_train_months, test_months):
    folds = []
    start = (t_min + pd.DateOffset(months=min_train_months)).normalize()
    while start < t_max:
        end = start + pd.DateOffset(months=test_months)
        folds.append((start, min(end, t_max + pd.Timedelta(seconds=1))))
        start = end
    return folds


def main():
    ap = argparse.ArgumentParser(description="Walk-forward validation for the BUY detector")
    ap.add_argument('--params', default=None, help='champion_params_*.json (default: latest)')
    ap.add_argument('--take-profit', type=float, help='Override the label take-profit')
    ap.add_argument('--stop-loss', type=float, help='Override the label stop-loss')
    ap.add_argument('--horizon', type=int, help='Override the label horizon (bars)')
    ap.add_argument('--min-price', type=float, default=0,
                    help='Drop samples whose close is below this, in train and test (live watchlist: 10)')
    ap.add_argument('--data-dir', default='saved_data/historical_4h')
    ap.add_argument('--max-files', type=int, default=400, help='Random sample of symbols; 0 = all')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--min-train-months', type=int, default=12)
    ap.add_argument('--test-months', type=int, default=3)
    ap.add_argument('--top-k', type=int, default=5, help='Names bought per bar in the top-k metric (live: 5)')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--no-cache', action='store_true')
    ap.add_argument('--exclude-funds', action='store_true',
                    help='Drop ETFs, closed-end funds and preferreds (data_collection/non_stocks.py)')
    ap.add_argument('--features', choices=['vol-rank', 'market', 'noise'],
                    help='Step 5: extra columns to add (see extra_features)')
    ap.add_argument('--context-dir', default='saved_data/market_context_202612',
                    help='SPY/VIXY bars for --features market')
    ap.add_argument('--ensemble', type=int, default=1,
                    help='Average the scores of this many models per fold (steadier, N times slower)')
    ap.add_argument('--names', help='CSV with a symbol column: use only these stocks')
    ap.add_argument('--save-scores', action='store_true', help='Keep test-fold scores for portfolio_sim.py')
    ap.add_argument('--skip-legacy', action='store_true', help='Skip the legacy symbol-split comparison')
    args = ap.parse_args()

    params_path = args.params or latest_champion_params()
    with open(params_path) as f:
        champ = json.load(f)
    params, threshold = dict(champ['params']), champ['threshold']
    for k in ('take_profit', 'stop_loss', 'horizon'):
        if getattr(args, k) is not None:
            params[k] = getattr(args, k)
    if params != champ['params']:
        logging.info(f"Label overrides: tp={params['take_profit']} sl={params['stop_loss']} "
                     f"h={params['horizon']} (frozen threshold no longer meaningful)")
    logging.info(f"Params: {params_path}  threshold={threshold:.4f}")

    files = sorted(glob.glob(f"{args.data_dir}/*.parquet"))
    if args.names:
        wanted = set(pd.read_csv(args.names, keep_default_na=False)['symbol'])
        files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in wanted]
    if args.max_files and args.max_files < len(files):
        files = sorted(random.Random(args.seed).sample(files, args.max_files))
    excluded = []
    if args.exclude_funds:
        # After sampling, so the remaining stocks match a run without this flag
        symbol = lambda f: os.path.splitext(os.path.basename(f))[0]
        excluded = [symbol(f) for f in files if symbol(f) in NON_STOCKS]
        files = [f for f in files if symbol(f) not in NON_STOCKS]
        logging.info(f"Excluded {len(excluded)} funds/preferreds: {' '.join(excluded)}")
    logging.info(f"Building features for {len(files)} symbols ({args.workers} workers)...")

    cache_dir = None if args.no_cache else CACHE_DIR
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        built = [r for r in ex.map(build_symbol, [(f, params, cache_dir) for f in files], chunksize=4) if r]

    X = np.concatenate([b[1] for b in built])
    y = np.concatenate([b[2] for b in built])
    times = np.concatenate([b[3] for b in built])
    label_end = np.concatenate([b[4] for b in built])
    price = np.concatenate([b[5] for b in built])
    live_ret = np.concatenate([b[6] for b in built])
    symbols = np.concatenate([np.full(len(b[2]), b[0]) for b in built])
    built = [(b[0], None, None, b[3]) for b in built]   # free the per-symbol feature copies
    logging.info("Computing trailing volatility for the vol-only control...")
    vol = np.concatenate([trailing_vol(f"{args.data_dir}/{b[0]}.parquet", b[3]) for b in built])

    keep = ~np.isnan(live_ret) & (price >= args.min_price)
    symbols = symbols[keep]
    X, y, times, label_end, live_ret, vol = (X[keep], y[keep], times[keep], label_end[keep],
                                             live_ret[keep], vol[keep])
    if args.features:
        X = np.hstack([X, extra_features(args.features, times, vol, args.context_dir)])
        logging.info(f"Added '{args.features}' columns: {X.shape[1]} features")
    t_idx = pd.to_datetime(times, utc=True)
    end_idx = pd.to_datetime(label_end, utc=True)
    logging.info(f"{len(built)} symbols, {len(y):,} samples, base rate {y.mean():.1%}, "
                 f"{t_idx.min().date()} → {t_idx.max().date()}")

    searcher = BinaryHyperparameterSearch.__new__(BinaryHyperparameterSearch)
    rows, saved = [], []

    if not args.skip_legacy:
        # Legacy split: symbol-ordered concatenation, last 20% of rows as test
        cut = int(len(y) * 0.8)
        logging.info("Fold legacy (symbol-ordered 80/20, same dates in train and test)...")
        r = evaluate(searcher, params, threshold, X[:cut].copy(), y[:cut], X[cut:].copy(), y[cut:], times[cut:],
                     live_ret[cut:], vol[cut:], args.top_k, args.ensemble)
        rows.append({'fold': 'legacy_symbol_split', 'test_start': t_idx[cut:].min().date(),
                     'test_end': t_idx[cut:].max().date(), 'purged': 0, **r})
        logging.info(f"  ROC-AUC {r['roc_auc']:.3f}  PR-lift {r['pr_lift']:.2f}x")

    for i, (start, end) in enumerate(make_folds(t_idx.min(), t_idx.max(),
                                                args.min_train_months, args.test_months)):
        test = (t_idx >= start) & (t_idx < end)
        before = t_idx < start
        train = before & (end_idx < start)     # purge labels that peek into the test window
        if test.sum() < 1000 or y[test].min() == y[test].max():
            logging.info(f"Fold {i}: {start.date()} – {end.date()} skipped ({test.sum()} test rows)")
            continue
        logging.info(f"Fold {i}: test {start.date()} – {end.date()}, "
                     f"train {train.sum():,} (purged {(before & ~train).sum():,}), test {test.sum():,}")
        fold_scores = []
        r = evaluate(searcher, params, threshold, X[train], y[train], X[test], y[test], times[test],
                     live_ret[test], vol[test], args.top_k, args.ensemble, fold_scores)
        if args.save_scores:
            saved.append(pd.DataFrame({'time': t_idx[test], 'symbol': symbols[test],
                                       **{f'score{m}': s for m, s in enumerate(fold_scores[0])}}))
        rows.append({'fold': i, 'test_start': start.date(), 'test_end': end.date(),
                     'purged': int((before & ~train).sum()), **r})
        logging.info(f"  ROC-AUC {r['roc_auc']:.3f}  PR-lift {r['pr_lift']:.2f}x  "
                     f"top{args.top_k} {r[f'top{args.top_k}_precision']:.1%} vs base "
                     f"{r[f'top{args.top_k}_base_rate']:.1%}  live ret {r[f'top{args.top_k}_live_ret']*100:+.3f}% "
                     f"vs {r[f'top{args.top_k}_live_ret_base']*100:+.3f}%  "
                     f"(edge {r[f'top{args.top_k}_live_edge']*100:+.3f}, "
                     f"vol-only edge {r[f'vol_top{args.top_k}_live_edge']*100:+.3f}, "
                     f"low-vol edge {r[f'lowvol_top{args.top_k}_live_edge']*100:+.3f}, "
                     f"model-in-calm-half edge {r[f'combo_top{args.top_k}_live_edge']*100:+.3f})")

    res = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = f"{RESULTS_DIR}/walk_forward_{ts}.csv"
    res.to_csv(out_csv, index=False)

    if saved:
        scores_path = f"saved_data/scores_{ts}.parquet"
        pd.concat(saved).to_parquet(scores_path)
        logging.info(f"Scores for ml/portfolio_sim.py: {scores_path}")

    wf = res[res['fold'] != 'legacy_symbol_split']
    k = args.top_k
    summary = {
        'params_file': params_path,
        'params': params,
        'min_price': args.min_price,
        'threshold': threshold,
        'data_dir': args.data_dir,
        'excluded_symbols': excluded,
        'extra_features': args.features,
        'ensemble': args.ensemble,
        'n_symbols': len(built),
        'n_samples': int(len(y)),
        'date_range': [str(t_idx.min().date()), str(t_idx.max().date())],
        'n_folds': int(len(wf)),
        'roc_auc_mean': float(wf['roc_auc'].mean()),
        'roc_auc_min': float(wf['roc_auc'].min()),
        'roc_auc_max': float(wf['roc_auc'].max()),
        'pr_lift_mean': float(wf['pr_lift'].mean()),
        f'top{k}_lift_mean': float(wf[f'top{k}_lift'].mean()),
        f'top{k}_lift_positive_folds': int((wf[f'top{k}_lift'] > 0).sum()),
        f'top{k}_live_ret_mean': float(wf[f'top{k}_live_ret'].mean()),
        f'top{k}_live_edge_mean': float(wf[f'top{k}_live_edge'].mean()),
        f'top{k}_live_edge_positive_folds': int((wf[f'top{k}_live_edge'] > 0).sum()),
        f'vol_top{k}_live_edge_mean': float(wf[f'vol_top{k}_live_edge'].mean()),
        f'vol_top{k}_live_edge_positive_folds': int((wf[f'vol_top{k}_live_edge'] > 0).sum()),
        f'model_beats_vol_folds': int((wf[f'top{k}_live_edge'] > wf[f'vol_top{k}_live_edge']).sum()),
        f'lowvol_top{k}_live_edge_mean': float(wf[f'lowvol_top{k}_live_edge'].mean()),
        f'lowvol_top{k}_live_edge_positive_folds': int((wf[f'lowvol_top{k}_live_edge'] > 0).sum()),
        f'model_beats_lowvol_folds': int((wf[f'top{k}_live_edge'] > wf[f'lowvol_top{k}_live_edge']).sum()),
        f'combo_top{k}_live_ret_mean': float(wf[f'combo_top{k}_live_ret'].mean()),
        f'combo_top{k}_live_edge_mean': float(wf[f'combo_top{k}_live_edge'].mean()),
        f'combo_top{k}_live_edge_positive_folds': int((wf[f'combo_top{k}_live_edge'] > 0).sum()),
        f'combo_beats_lowvol_folds': int((wf[f'combo_top{k}_live_edge'] > wf[f'lowvol_top{k}_live_edge']).sum()),
        f'combo_beats_model_folds': int((wf[f'combo_top{k}_live_edge'] > wf[f'top{k}_live_edge']).sum()),
    }
    if not args.skip_legacy:
        summary['legacy_roc_auc'] = float(res.loc[res['fold'] == 'legacy_symbol_split', 'roc_auc'].iloc[0])
    with open(f"{RESULTS_DIR}/walk_forward_{ts}.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    pd.set_option('display.width', 200)
    cols = ['fold', 'test_start', 'test_end', 'n_test', 'base_rate', 'roc_auc', 'pr_lift',
            'precision_at_thresh', f'top{k}_precision', f'top{k}_base_rate',
            f'top{k}_live_ret', f'top{k}_live_ret_base', f'top{k}_live_edge', f'vol_top{k}_live_edge', f'lowvol_top{k}_live_edge', f'combo_top{k}_live_edge']
    print("\n" + res[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWalk-forward ROC-AUC: mean {summary['roc_auc_mean']:.3f} "
          f"(min {summary['roc_auc_min']:.3f}, max {summary['roc_auc_max']:.3f}) over {len(wf)} folds")
    if 'legacy_roc_auc' in summary:
        print(f"Legacy symbol-split ROC-AUC: {summary['legacy_roc_auc']:.3f}")
    print(f"Top-{k}-per-bar lift: mean {summary[f'top{k}_lift_mean']*100:+.1f} pts, "
          f"positive in {summary[f'top{k}_lift_positive_folds']}/{len(wf)} folds")
    print(f"Top-{k} live-rules return: mean {summary[f'top{k}_live_ret_mean']*100:+.3f}%/trade, "
          f"edge vs all names {summary[f'top{k}_live_edge_mean']*100:+.3f} pts, "
          f"positive in {summary[f'top{k}_live_edge_positive_folds']}/{len(wf)} folds")
    print(f"Vol-only control (top-{k} by trailing {VOL_WINDOW}-bar vol): edge "
          f"{summary[f'vol_top{k}_live_edge_mean']*100:+.3f} pts, positive in "
          f"{summary[f'vol_top{k}_live_edge_positive_folds']}/{len(wf)} folds; "
          f"model beats it in {summary['model_beats_vol_folds']}/{len(wf)} folds")
    print(f"Low-vol control (top-{k} by lowest trailing {VOL_WINDOW}-bar vol): edge "
          f"{summary[f'lowvol_top{k}_live_edge_mean']*100:+.3f} pts, positive in "
          f"{summary[f'lowvol_top{k}_live_edge_positive_folds']}/{len(wf)} folds; "
          f"model beats it in {summary['model_beats_lowvol_folds']}/{len(wf)} folds")
    print(f"Model within calmer half: mean {summary[f'combo_top{k}_live_ret_mean']*100:+.3f}%/trade, edge "
          f"{summary[f'combo_top{k}_live_edge_mean']*100:+.3f} pts, positive in "
          f"{summary[f'combo_top{k}_live_edge_positive_folds']}/{len(wf)} folds; beats low-vol in "
          f"{summary['combo_beats_lowvol_folds']}/{len(wf)}, beats model in "
          f"{summary['combo_beats_model_folds']}/{len(wf)} folds")
    if args.ensemble > 1:
        means = [wf[f'member{m}_top{k}_live_edge'].mean() * 100 for m in range(args.ensemble)]
        print(f"Averaged {args.ensemble} models. Edge of each one alone: "
              f"{' '.join(f'{v:+.3f}' for v in means)} pts "
              f"(average {np.mean(means):+.3f}, spread {np.std(means, ddof=1):.3f})")
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()

"""
Phase 7 step 3a — train on the live-rules return directly.

Instead of classifying a triple-barrier label, fit an XGBoost *regressor* on
each bar's live-rules return (the -2% / +2.5% bracket with a 12-bar max hold,
see walk_forward.live_rules_returns) and rank names by predicted return.

Same walk-forward folds, purging and top-k-per-bar yardstick as
ml/walk_forward.py, so the numbers compare directly with baseline A
(walk_forward_20261012_154920: top-5 live edge +0.016 pts, 5/8 folds).

Also reports two controls on the same test bars:
  * vol-only   — rank by trailing 30-bar realized volatility (the plan's
                 volatility control; a model must beat this, not just "all names")
  * IC         — mean per-bar Spearman correlation of score vs realized return

Reads features from the walk_forward.py cache only (run walk_forward.py once
first if the cache is missing). Memory-lean: rows are stored sorted by label
end time so every fold's training set is a zero-copy prefix slice, which lets
the full 395-symbol set fit in a few GB.

Usage:
    poetry run python ml/walk_forward_regression.py --min-price 10
    poetry run python ml/walk_forward_regression.py --min-price 10 --max-depth 4 --n-estimators 400
"""

import argparse
import glob
import json
import logging
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.walk_forward import RESULTS_DIR, make_folds, topk_per_bar
from data_collection.bar_filters import regular_hours_only, wants_regular_hours

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DEFAULT_CACHE = "saved_data/feature_cache/v2_w30_h12_tp0.01_sl0.008_combined"
VOL_WINDOW = 30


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


def per_bar_ic(times, score, ret):
    df = pd.DataFrame({'t': times, 's': score, 'r': ret})
    df = df[df.groupby('t')['t'].transform('size') >= 10]
    if df.empty:
        return np.nan
    df['sr'] = df.groupby('t')['s'].rank()
    df['rr'] = df.groupby('t')['r'].rank()
    ics = df.groupby('t')[['sr', 'rr']].corr().unstack().iloc[:, 1]
    return float(ics.mean())


def load_sorted(cache_dir, data_dir, min_price):
    """Two passes over the cache: metadata first, then features written straight
    into a preallocated array in label_end order (no full-size temporary copy)."""
    files = sorted(glob.glob(f"{cache_dir}/*.npz"))
    if not files:
        sys.exit(f"No cached features in {cache_dir}; run ml/walk_forward.py first")

    meta, keeps = [], []
    for f in files:
        d = np.load(f)
        keep = ~np.isnan(d['live_ret']) & (d['price'] >= min_price)
        keeps.append(keep)
        if not keep.any():
            meta.append(None)
            continue
        sym = os.path.splitext(os.path.basename(f))[0]
        t = d['times'][keep]
        meta.append({
            't': t, 'end': d['label_end'][keep], 'y': d['y'][keep],
            'r': d['live_ret'][keep].astype(np.float64),
            'vol': trailing_vol(f"{data_dir}/{sym}.parquet", t),
        })
    n_feat = np.load(files[0])['X'].shape[1]

    cat = lambda k: np.concatenate([m[k] for m in meta if m is not None])
    t, end, y, r, vol = cat('t'), cat('end'), cat('y'), cat('r'), cat('vol')
    order = np.argsort(end, kind='stable')
    dest = np.empty_like(order)
    dest[order] = np.arange(len(order))

    X = np.empty((len(order), n_feat), dtype=np.float32)
    off = 0
    for f, keep, m in zip(files, keeps, meta):
        if m is None:
            continue
        n = int(keep.sum())
        X[dest[off:off + n]] = np.load(f)['X'][keep]
        off += n
    n_sym = sum(m is not None for m in meta)
    return X, t[order], end[order], y[order], r[order], vol[order], n_sym


def main():
    ap = argparse.ArgumentParser(description="Walk-forward test of a live-return regressor (step 3a)")
    ap.add_argument('--cache-dir', default=DEFAULT_CACHE)
    ap.add_argument('--data-dir', default='saved_data/historical_4h')
    ap.add_argument('--min-price', type=float, default=10)
    ap.add_argument('--n-estimators', type=int, default=200)
    ap.add_argument('--max-depth', type=int, default=10)
    ap.add_argument('--learning-rate', type=float, default=0.1)
    ap.add_argument('--min-train-months', type=int, default=12)
    ap.add_argument('--test-months', type=int, default=3)
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    args = ap.parse_args()
    k = args.top_k

    X, t_ns, end_ns, y, r, vol, n_sym = load_sorted(args.cache_dir, args.data_dir, args.min_price)
    t_idx = pd.to_datetime(t_ns, utc=True)
    logging.info(f"{n_sym} symbols, {len(y):,} samples × {X.shape[1]} features "
                 f"({X.nbytes / 1e9:.2f} GB), {t_idx.min().date()} → {t_idx.max().date()}")

    rows = []
    for i, (start, stop) in enumerate(make_folds(t_idx.min(), t_idx.max(),
                                                 args.min_train_months, args.test_months)):
        n_train = int(np.searchsorted(end_ns, start.value, side='left'))  # label_end < start
        test = np.flatnonzero((t_idx >= start) & (t_idx < stop))
        if len(test) < 1000:
            logging.info(f"Fold {i}: {start.date()} – {stop.date()} skipped ({len(test)} test rows)")
            continue
        purged = int((t_idx < start).sum()) - n_train
        logging.info(f"Fold {i}: test {start.date()} – {stop.date()}, train {n_train:,} "
                     f"(purged {purged:,}), test {len(test):,}")

        model = XGBRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth,
                             learning_rate=args.learning_rate, tree_method='hist',
                             random_state=42, n_jobs=args.threads,
                             max_cached_hist_node=128)  # caps RAM; same model
        model.fit(X[:n_train], r[:n_train])
        pred = model.predict(X[test])
        del model

        tt, yt, rt, vt = t_ns[test], y[test], r[test], vol[test]
        m_prec, base_prec, m_ret, base_ret, m_n = topk_per_bar(tt, yt, pred, rt, k)
        okv = ~np.isnan(vt)
        _, _, v_ret, v_base, _ = topk_per_bar(tt[okv], yt[okv], vt[okv], rt[okv], k)
        row = {
            'fold': i, 'test_start': start.date(), 'test_end': stop.date(),
            'n_train': n_train, 'n_test': len(test), 'purged': purged,
            'roc_auc_vs_label': roc_auc_score(yt, pred),
            'ic': per_bar_ic(tt, pred, rt),
            f'top{k}_precision': m_prec, f'top{k}_base_rate': base_prec, f'top{k}_n': m_n,
            f'top{k}_live_ret': m_ret, f'top{k}_live_ret_base': base_ret,
            f'top{k}_live_edge': m_ret - base_ret,
            f'vol_top{k}_live_edge': v_ret - v_base,
            'mean_ret_test': float(rt.mean()),
        }
        rows.append(row)
        logging.info(f"  IC {row['ic']:+.4f}  top{k} live ret {m_ret*100:+.3f}% vs all "
                     f"{base_ret*100:+.3f}%  edge {row[f'top{k}_live_edge']*100:+.3f} pts  "
                     f"(vol-only edge {row[f'vol_top{k}_live_edge']*100:+.3f})")

    res = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = f"{RESULTS_DIR}/walk_forward_reg_{ts}.csv"
    res.to_csv(out_csv, index=False)
    edge = res[f'top{k}_live_edge']
    summary = {
        'step': '3a_regression_on_live_return',
        'cache_dir': args.cache_dir, 'min_price': args.min_price,
        'model': {'n_estimators': args.n_estimators, 'max_depth': args.max_depth,
                  'learning_rate': args.learning_rate},
        'n_symbols': n_sym, 'n_samples': int(len(y)),
        'date_range': [str(t_idx.min().date()), str(t_idx.max().date())],
        'n_folds': int(len(res)),
        'ic_mean': float(res['ic'].mean()),
        'roc_auc_vs_label_mean': float(res['roc_auc_vs_label'].mean()),
        f'top{k}_live_ret_mean': float(res[f'top{k}_live_ret'].mean()),
        f'top{k}_live_edge_mean': float(edge.mean()),
        f'top{k}_live_edge_positive_folds': int((edge > 0).sum()),
        f'vol_top{k}_live_edge_mean': float(res[f'vol_top{k}_live_edge'].mean()),
    }
    with open(f"{RESULTS_DIR}/walk_forward_reg_{ts}.json", 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    pd.set_option('display.width', 200)
    cols = ['fold', 'test_start', 'n_test', 'ic', f'top{k}_live_ret', f'top{k}_live_ret_base',
            f'top{k}_live_edge', f'vol_top{k}_live_edge']
    print("\n" + res[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nIC mean {summary['ic_mean']:+.4f}")
    print(f"Top-{k} live-rules return {summary[f'top{k}_live_ret_mean']*100:+.3f}%/trade, edge vs all "
          f"{summary[f'top{k}_live_edge_mean']*100:+.3f} pts, positive in "
          f"{summary[f'top{k}_live_edge_positive_folds']}/{len(res)} folds "
          f"(vol-only control {summary[f'vol_top{k}_live_edge_mean']*100:+.3f} pts)")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()

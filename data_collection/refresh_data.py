"""
Phase 7 step 4 — refresh 4-hour data through today and add market-context ETFs.

Writes to NEW folders so the Nov-2024 snapshot (and every result built on it)
stays reproducible:

    saved_data/historical_4h_2026/   stocks: every ticker in saved_data/historical_4h/
                                     except funds (same name filter as the live
                                     watchlist, alpaca_trading._FUND_NAME_RE)
    saved_data/market_context/4h/    SPY, QQQ, IWM, DIA, 11 sector SPDRs, VIXY
    saved_data/market_context/1d/    same tickers, daily bars

Full history is re-downloaded (not appended): bars use adjustment='all', so any
split or dividend since Nov 2024 changes the adjusted prices of old bars too.

Feed: tries Alpaca's SIP feed (all exchanges — real volume) on one SPY request;
if the account can't use it, falls back to IEX for everything, so every file
comes from the same feed. The feed used is recorded in _manifest.json.

Usage:
    poetry run python data_collection/refresh_data.py --dry-run   # feed check + symbol list, no download
    poetry run python data_collection/refresh_data.py             # full refresh
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca_trade_api.rest import TimeFrame, TimeFrameUnit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from alpaca_trading import AlpacaConnection, _FUND_NAME_RE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

MARKET_CONTEXT = [
    'SPY', 'QQQ', 'IWM', 'DIA',                                   # broad market
    'XLK', 'XLF', 'XLE', 'XLV', 'XLY', 'XLP', 'XLI', 'XLB', 'XLU', 'XLRE', 'XLC',  # sectors
    'VIXY',                                                       # volatility proxy
]
WINDOWS_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                    *(f'LPT{i}' for i in range(1, 10))}
TF_4H = TimeFrame(4, TimeFrameUnit.Hour)
TF_1D = TimeFrame.Day


def pick_feed(api, requested):
    """Return 'sip' or 'iex'. With 'auto', probe SIP once on SPY."""
    if requested != 'auto':
        return requested
    end = datetime.now(timezone.utc) - timedelta(minutes=20)   # SIP needs >15 min delay on free plans
    try:
        bars = api.get_bars('SPY', TF_1D, start=(end - timedelta(days=10)).isoformat(),
                            end=end.isoformat(), feed='sip').df
        if bars.empty:
            raise RuntimeError("empty response")
        logging.info("SIP feed available — using SIP (full consolidated volume)")
        return 'sip'
    except Exception as e:
        logging.warning(f"SIP feed not available ({e}) — falling back to IEX for all symbols")
        return 'iex'


def known_funds(manifest_path):
    """Funds excluded by an earlier refresh; empty if there is no manifest."""
    if not os.path.exists(manifest_path):
        return set()
    with open(manifest_path) as f:
        return set(json.load(f)['funds_excluded'])


def stock_universe(api, src_dir, known=frozenset()):
    """Tickers from the existing 4h folder minus funds. Returns (keep, funds, inactive).

    `known` funds stay excluded even after they close: a closed fund leaves
    Alpaca's active list, so the name filter can no longer recognize it.
    """
    symbols = sorted(f[:-8] for f in os.listdir(src_dir) if f.endswith('.parquet'))
    names = {a.symbol: a.name or '' for a in api.list_assets(status='active', asset_class='us_equity')}
    funds = [s for s in symbols if s in known or _FUND_NAME_RE.search(names.get(s, ''))]
    inactive = [s for s in symbols if s not in names]   # delisted/renamed: name unknown, kept and tried
    fund_set = set(funds)
    return [s for s in symbols if s not in fund_set], funds, inactive


def fetch_batch(api, batch, timeframe, start, end, feed, retries=3):
    """One multi-symbol request (the SDK pages internally). Returns {symbol: df}."""
    for attempt in range(1, retries + 1):
        try:
            bars = api.get_bars(batch, timeframe, start=start, end=end,
                                feed=feed, adjustment='all').df
            if bars.empty:
                return {}
            return {s: g.drop(columns=['symbol']) for s, g in bars.groupby('symbol')}
        except Exception as e:
            wait = 5 * attempt
            logging.warning(f"  attempt {attempt}/{retries} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    logging.error(f"  batch starting {batch[0]} failed after {retries} attempts")
    return None


def download(api, symbols, timeframe, start, end, feed, out_dir, batch_size):
    """Fetch and save one parquet per symbol. Returns (saved, failed, empty)."""
    os.makedirs(out_dir, exist_ok=True)
    saved, failed, empty = {}, [], []
    n_batches = (len(symbols) - 1) // batch_size + 1
    for i in range(0, len(symbols), batch_size):
        batch = symbols[i:i + batch_size]
        logging.info(f"{out_dir}: batch {i // batch_size + 1}/{n_batches} ({len(batch)} symbols)")
        data = fetch_batch(api, batch, timeframe, start, end, feed)
        if data is None:
            failed += batch
            continue
        for s in batch:
            df = data.get(s)
            if df is None or df.empty:
                empty.append(s)
            elif s.upper() in WINDOWS_RESERVED:
                failed.append(s)
            else:
                df.sort_index().to_parquet(f"{out_dir}/{s}.parquet")
                saved[s] = (df.index.min(), df.index.max(), len(df))
        time.sleep(0.5)   # rate limiting, same as the original collector
    return saved, failed, empty


def main():
    ap = argparse.ArgumentParser(description="Refresh 4h stock data + market-context ETFs (Phase 7 step 4)")
    ap.add_argument('--start', default='2022-01-01')
    ap.add_argument('--end', default=None, help='Default: now minus 20 minutes')
    ap.add_argument('--src-dir', default='saved_data/historical_4h', help='Ticker list comes from here')
    ap.add_argument('--out-dir', default='saved_data/historical_4h_2026')
    ap.add_argument('--context-dir', default='saved_data/market_context')
    ap.add_argument('--known-funds', default='saved_data/historical_4h_2026/_manifest.json',
                    help='Manifest of an earlier refresh; its excluded funds stay excluded')
    ap.add_argument('--feed', choices=['auto', 'sip', 'iex'], default='auto')
    ap.add_argument('--batch-size', type=int, default=100)
    ap.add_argument('--dry-run', action='store_true', help='Feed check and symbol list only')
    args = ap.parse_args()

    end = args.end or (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat()
    api = AlpacaConnection(paper=True).api

    feed = pick_feed(api, args.feed)
    stocks, funds, inactive = stock_universe(api, args.src_dir, known_funds(args.known_funds))
    logging.info(f"{len(stocks)} stocks to fetch; {len(funds)} funds excluded; "
                 f"{len(inactive)} not in Alpaca's active list (tried anyway)")
    logging.info(f"Funds excluded: {' '.join(funds)}")
    logging.info(f"Market context: {' '.join(MARKET_CONTEXT)}")
    if args.dry_run:
        logging.info(f"Dry run — would fetch {args.start} → {end} on feed '{feed}'. Nothing downloaded.")
        return

    t0 = time.time()
    ctx4, ctx4_fail, ctx4_empty = download(api, MARKET_CONTEXT, TF_4H, args.start, end, feed,
                                           f"{args.context_dir}/4h", args.batch_size)
    ctx1, ctx1_fail, ctx1_empty = download(api, MARKET_CONTEXT, TF_1D, args.start, end, feed,
                                           f"{args.context_dir}/1d", args.batch_size)
    saved, failed, empty = download(api, stocks, TF_4H, args.start, end, feed,
                                    args.out_dir, args.batch_size)

    # Stocks whose data stops well before today are probably delisted / acquired
    cutoff = pd.Timestamp(end) - pd.Timedelta(days=30)
    stale = sorted(s for s, (_, last, _) in saved.items() if last < cutoff)

    manifest = {
        'run_at': datetime.now().isoformat(timespec='seconds'),
        'feed': feed, 'start': args.start, 'end': end, 'adjustment': 'all',
        'stocks': {'requested': len(stocks), 'saved': len(saved), 'failed': failed,
                   'no_data': empty, 'stale_over_30d': stale},
        'funds_excluded': funds,
        'inactive_tried': inactive,
        'market_context': {'4h_saved': sorted(ctx4), '1d_saved': sorted(ctx1),
                           'failed_or_empty': sorted(set(ctx4_fail + ctx4_empty + ctx1_fail + ctx1_empty))},
        'minutes': round((time.time() - t0) / 60, 1),
    }
    with open(f"{args.out_dir}/_manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2)

    firsts = [v[0] for v in saved.values()]
    lasts = [v[1] for v in saved.values()]
    print(f"\nFeed: {feed}   Took {manifest['minutes']} min")
    print(f"Stocks: {len(saved)}/{len(stocks)} saved to {args.out_dir}  "
          f"(first bar {min(firsts).date() if firsts else '-'}, latest {max(lasts).date() if lasts else '-'})")
    print(f"  failed: {len(failed)}   no data: {len(empty)}   stale >30d (likely delisted): {len(stale)}")
    print(f"Market context: {len(ctx4)}/{len(MARKET_CONTEXT)} 4h, {len(ctx1)}/{len(MARKET_CONTEXT)} daily "
          f"→ {args.context_dir}/")
    if manifest['market_context']['failed_or_empty']:
        print(f"  missing: {' '.join(manifest['market_context']['failed_or_empty'])}")
    print(f"Details: {args.out_dir}/_manifest.json")


if __name__ == "__main__":
    main()

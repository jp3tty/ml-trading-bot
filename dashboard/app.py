import os
from datetime import datetime, time, timedelta, timezone

import pandas as pd
import plotly.express as px
import streamlit as st
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

import metrics
import model_behavior

st.set_page_config(page_title="ML Trading Dashboard", layout="wide", page_icon="📈")
st.title("ML Trading Dashboard")

st.markdown("""
<style>
.stTabs button[role="tab"][aria-selected="true"],
.stTabs button[role="tab"][aria-selected="true"] *,
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] * {
    color: inherit !important;
    background-color: transparent !important;
}
.stTabs button[role="tab"][aria-selected="false"],
.stTabs button[role="tab"][aria-selected="false"] *,
.stTabs [data-baseweb="tab"][aria-selected="false"],
.stTabs [data-baseweb="tab"][aria-selected="false"] * {
    color: #888888 !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-testid="stTabsHighlight"] {
    background-color: #888888 !important;
    background: #888888 !important;
}
.stTabs button[data-focus-visible],
.stTabs button[data-focus-visible] *,
.stTabs button:focus-visible,
.stTabs button:focus {
    outline: none !important;
    box-shadow: none !important;
    border-color: #888888 !important;
    background: transparent !important;
    background-color: transparent !important;
    color: inherit !important;
}
</style>
""", unsafe_allow_html=True)


# ── Alpaca connection ──────────────────────────────────────────────────────────

def get_keys():
    key    = st.secrets.get("ALPACA_API_KEY")    or os.getenv("ALPACA_API_KEY")
    secret = st.secrets.get("ALPACA_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        st.error("Alpaca credentials not found. Add ALPACA_API_KEY and ALPACA_SECRET_KEY to Streamlit Secrets.")
        st.stop()
    return key, secret

def get_client():
    key, secret = get_keys()
    return TradingClient(api_key=key, secret_key=secret, paper=True)


# ── Data helpers ───────────────────────────────────────────────────────────────

@st.cache_data(ttl=60)
def fetch_account():
    a = get_client().get_account()
    return {
        'portfolio_value': float(a.portfolio_value),
        'buying_power':    float(a.buying_power),
        'equity':          float(a.equity),
        'last_equity':     float(a.last_equity),
    }

@st.cache_data(ttl=60)
def fetch_positions():
    rows = []
    for p in get_client().get_all_positions():
        rows.append({
            'symbol':        p.symbol,
            'qty':           float(p.qty),
            'entry_price':   float(p.avg_entry_price),
            'current_price': float(p.current_price),
            'unrealized_pl': float(p.unrealized_pl),
            'pl_pct':        float(p.unrealized_plpc) * 100,
        })
    return pd.DataFrame(rows, columns=['symbol', 'qty', 'entry_price', 'current_price', 'unrealized_pl', 'pl_pct'])

@st.cache_data(ttl=300)
def fetch_filled_orders():
    # Alpaca returns at most 500 orders per call, newest first: page back to the start
    client, orders, until = get_client(), {}, None
    while True:
        page = client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=500, until=until))
        new = [o for o in page if o.id not in orders]
        orders.update((o.id, o) for o in new)
        if len(page) < 500 or not new:
            break
        until = min(o.submitted_at for o in page)
    rows = []
    for o in orders.values():
        if o.filled_avg_price is None:
            continue
        rows.append({
            'order_id':   str(o.id),
            'symbol':     o.symbol,
            'side':       o.side.value,
            'qty':        float(o.filled_qty or 0),
            'fill_price': float(o.filled_avg_price),
            'filled_at':  pd.to_datetime(o.filled_at or o.submitted_at, utc=True),
            'order_type': o.type.value if o.type else '',
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame()

@st.cache_data(ttl=300)
def load_orders_log():
    path = "paper_trade_log/orders.csv"
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=['timestamp'])

@st.cache_data(ttl=300)
def load_signals_log():
    path = "paper_trade_log/signals.csv"
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=['timestamp'])
    df['timestamp'] = df['timestamp'].dt.tz_localize('UTC')  # GitHub Actions logs in UTC
    return df

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_bars(symbols, start):
    """4-hour bars per symbol from the feed the BUY model uses, and the symbols without any."""
    key, secret = get_keys()
    client = StockHistoricalDataClient(key, secret)
    bars = {}
    for i in range(0, len(symbols), 50):
        request = StockBarsRequest(
            symbol_or_symbols=list(symbols[i:i + 50]),
            timeframe=TimeFrame(4, TimeFrameUnit.Hour),
            start=datetime.combine(start, time(), timezone.utc),
            adjustment=Adjustment.ALL,
            feed=DataFeed.IEX,
        )
        try:
            df = client.get_stock_bars(request).df
        except Exception as e:
            print(f"Could not load bars for {symbols[i:i + 50]}: {e}")
            continue
        if not df.empty:
            bars.update((s, g.droplevel('symbol').sort_index()) for s, g in df.groupby(level='symbol'))
    return bars, [s for s in symbols if s not in bars]


# ── Load data ──────────────────────────────────────────────────────────────────

positions  = fetch_positions()
orders_log = load_orders_log()
filled     = fetch_filled_orders()
signals    = load_signals_log()

all_symbols = sorted(set().union(*(df['symbol'] for df in (positions, filled, signals) if not df.empty)))

all_dates = pd.concat([
    df[col].dt.tz_convert(metrics.LOCAL_TZ)
    for df, col in ((filled, 'filled_at'), (signals, 'timestamp')) if not df.empty
] or [pd.Series(dtype=f'datetime64[ns, {metrics.LOCAL_TZ}]')])
if not all_dates.empty:
    min_date = all_dates.min().date()
    max_date = all_dates.max().date()
else:
    max_date = pd.Timestamp.now(tz=metrics.LOCAL_TZ).date()
    min_date = max_date - timedelta(days=30)


# ── Sidebar: filters & controls ─────────────────────────────────────────────────

with st.sidebar:
    st.header("Filters")

    if st.button("🔄 Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    symbol_filter = st.multiselect("Symbols", options=all_symbols, default=[],
                                    help="Leave empty to show all symbols.")

    date_range = st.date_input("Date range (model, history & signals)",
                                value=(min_date, max_date),
                                min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        range_start, range_end = date_range
    else:
        range_start, range_end = min_date, max_date

    st.divider()
    st.caption("Paper Trading · Data refreshes every 60s (account/positions) or 5 min (orders/signals). Times are Pacific.")


def in_symbols(df, col='symbol'):
    return df if not symbol_filter else df[df[col].isin(symbol_filter)]

def in_date_range(df, col):
    days = df[col].dt.tz_convert(metrics.LOCAL_TZ).dt.date
    return df[(days >= range_start) & (days <= range_end)]


# ── Account Summary ────────────────────────────────────────────────────────────

try:
    acct    = fetch_account()
    day_pl  = acct['equity'] - acct['last_equity']
    day_pct = day_pl / acct['last_equity'] * 100 if acct['last_equity'] else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio Value", f"${acct['portfolio_value']:,.2f}")
    c2.metric("Buying Power",    f"${acct['buying_power']:,.2f}")
    c3.metric("Day P&L",         f"${day_pl:+,.2f}", delta=f"{day_pct:+.2f}%")
    c4.metric("Open Positions",  len(positions))
except Exception as e:
    st.error(f"Could not load account data: {e}")

st.divider()


tab_model, tab_history, tab_positions, tab_signals = st.tabs(
    ["🧠 Model Behavior", "📜 Trade History", "📊 Active Positions", "🔔 Recent Signals"]
)


# ── Model Behavior ─────────────────────────────────────────────────────────────

with tab_model:
    if signals.empty:
        st.info("No signals logged yet.")
    else:
        model_signals = metrics.current_model_signals(signals)
        st.caption(f"Current buy model, live since {model_signals['timestamp'].min():%b %d, %Y}.")
        model_behavior.render(in_date_range(in_symbols(model_signals), 'timestamp'), fetch_bars)


# ── Active Positions ───────────────────────────────────────────────────────────

with tab_positions:
    view = in_symbols(positions)

    if not view.empty:
        display = view.copy()

        # RSI, momentum and confidence logged with the buy that opened each position
        if not orders_log.empty and not filled.empty:
            last_buy = filled[filled['side'] == 'buy'].sort_values('filled_at').groupby('symbol')['order_id'].last()
            logged = orders_log[orders_log['side'] == 'BUY'].drop_duplicates('order_id').set_index('order_id')
            for col in ('rsi', 'momentum', 'confidence'):
                display[col] = display['symbol'].map(last_buy).map(logged[col])

        display['entry_price']   = display['entry_price'].map('${:.2f}'.format)
        display['current_price'] = display['current_price'].map('${:.2f}'.format)
        display['unrealized_pl'] = display['unrealized_pl'].map('${:+,.2f}'.format)
        display['pl_pct']        = display['pl_pct'].map('{:+.1f}%'.format)
        display.columns          = [c.replace('_', ' ').title() for c in display.columns]

        st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("No open positions.")


# ── Trade History ──────────────────────────────────────────────────────────────

with tab_history:
    trades = metrics.match_trades(filled) if not filled.empty else pd.DataFrame()
    if not trades.empty:
        trades = in_symbols(trades)
        # Closed trades count on the day they closed, open ones on the day they were bought
        trades = trades.assign(last_at=trades['exit_at'].fillna(trades['entry_at']))
        trades = in_date_range(trades, 'last_at')

    if not trades.empty:
        closed = trades[trades['exit_at'].notna()].sort_values('exit_at')
        if len(closed) >= 2:
            curve = pd.DataFrame({
                'Exit Date': closed['exit_at'].dt.tz_convert(metrics.LOCAL_TZ).dt.tz_localize(None),
                'Cumulative P&L ($)': closed['pl'].cumsum(),
            })
            fig = px.line(curve, x='Exit Date', y='Cumulative P&L ($)',
                          title='Cumulative P&L — Closed Trades', height=380)
            fig.add_hline(y=0, line_dash='dash', line_color='gray')
            st.plotly_chart(fig, use_container_width=True)

        # Order IDs tie each trade to the row the bot logged when it placed that buy
        if orders_log.empty:
            logged = pd.DataFrame(columns=['confidence', 'rsi', 'momentum'])
        else:
            logged = orders_log[orders_log['side'] == 'BUY'].drop_duplicates('order_id').set_index('order_id')

        def show(values, fmt):
            return ['—' if pd.isna(v) else fmt.format(v) for v in values]

        def when(ts):
            return ['—' if pd.isna(t) else t.strftime('%Y-%m-%d %H:%M')
                    for t in ts.dt.tz_convert(metrics.LOCAL_TZ)]

        trades = trades.sort_values('entry_at', ascending=False)
        ids = trades['buy_order_id']
        st.dataframe(pd.DataFrame({
            'Symbol':         trades['symbol'].values,
            'Qty':            trades['qty'].values,
            'Entry Date':     when(trades['entry_at']),
            'Exit Date':      when(trades['exit_at']),
            'Entry Price':    show(trades['entry_price'], '${:.2f}'),
            'Exit Price':     show(trades['exit_price'], '${:.2f}'),
            'Price Diff':     show(trades['exit_price'] - trades['entry_price'], '${:+.2f}'),
            'P&L':            show(trades['pl'], '${:+.2f}'),
            'P&L %':          show(trades['pl_pct'], '{:+.1f}%'),
            'Exit Via':       trades['exit_via'].values,
            'Confidence':     show(ids.map(logged['confidence']), '{:.3f}'),
            'RSI at Entry':   show(ids.map(logged['rsi']), '{:.1f}'),
            'Mom % at Entry': show(ids.map(logged['momentum']), '{:.4f}'),
        }), use_container_width=True, hide_index=True)
    else:
        st.info("No trade history in the selected filters.")


# ── Signal Log ─────────────────────────────────────────────────────────────────

with tab_signals:
    signals_view = in_symbols(signals) if not signals.empty else signals
    signals_view = in_date_range(signals_view, 'timestamp') if not signals_view.empty else signals_view

    if not signals_view.empty:
        recent = signals_view.sort_values('timestamp', ascending=False).head(200)
        recent = recent.assign(timestamp=recent['timestamp'].dt.tz_convert(metrics.LOCAL_TZ).dt.tz_localize(None))
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info("No signals logged for the selected filters.")

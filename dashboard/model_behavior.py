"""The Model Behavior tab: what the BUY and SELL models said, and how it turned out."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import metrics

BLUE, GRAY, LINE = "#257de0", "#9a9eab", "#808495"
MIN_SCORES = 20   # below this, a percentage says more about luck than the model

SELL_OUTCOMES = {
    "PNL_GATE": "Held back: gain under 0.5%",
    "EARLY_SELL_OFF": "Ignored: early selling is off",
    "SELL_ORDER": "Sell order placed",
    "MAX_HOLD_ORDER": "Closed: held too long",
    "NO_ACTION": "No action",
}


def render(signals, load_bars):
    """`signals`: filtered rows from current_model_signals(). `load_bars(symbols, start)`: 4-hour bars."""
    buys = signals[signals["side"] == "BUY"]
    if buys.empty:
        st.info("The current buy model has no scores for the selected filters.")
    else:
        threshold = buys["threshold"].iloc[-1]
        with st.spinner("Checking how the picks turned out…"):
            bars, missing = load_bars(tuple(sorted(buys["symbol"].unique())),
                                      buys["timestamp"].min().date())
        buys = metrics.add_outcomes(buys, bars, pd.Timestamp.now(tz="UTC"))

        _summary(buys)
        _scores_over_time(buys, threshold)
        left, right = st.columns(2, gap="large")
        with left:
            _confidence_vs_results(buys, threshold, missing)
        with right:
            _one_scan(buys, threshold)
    _sell_model(signals[signals["side"] == "SELL"])


def _ordered(buys):
    return buys["action_taken"] == "BUY_ORDER"


def _summary(buys):
    ordered = _ordered(buys)
    judged = buys[buys["hit"].notna()]
    picks = judged[_ordered(judged)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Buy scores", f"{len(buys):,}")
    c1.caption(f"Stocks scored: {buys['symbol'].nunique()}")
    c2.metric("Got a buy order", f"{ordered.mean() * 100:.1f}%")
    c2.caption(f"Buy orders: {ordered.sum()}")
    enough = len(picks) >= MIN_SCORES
    c3.metric("Buy picks that hit the target", f"{picks['hit'].mean() * 100:.0f}%" if enough else "Too few")
    c3.caption(f"All scores: {judged['hit'].mean() * 100:.0f}%" if enough
               else f"Picks old enough to judge: {len(picks)}")


def _scores_over_time(buys, threshold):
    st.subheader("What did the buy model score, and what did it buy?")
    st.caption(f"Each dot is one stock in one scan. The dashed line is the {threshold:.3f} threshold for buying. "
               "Times are Pacific.")
    ordered = _ordered(buys)
    fig = go.Figure()
    for rows, name, color, size, opacity in (
        (buys[~ordered], "Passed", GRAY, 5, 0.45),
        (buys[ordered], "Buy order placed", BLUE, 9, 1),
    ):
        fig.add_scatter(
            x=rows["timestamp"].dt.tz_convert(metrics.LOCAL_TZ).dt.tz_localize(None),
            y=rows["probability"], text=rows["symbol"], mode="markers", name=name,
            marker=dict(color=color, size=size, opacity=opacity),
            hovertemplate="%{text}: %{y:.3f}<br>%{x|%b %d, %I:%M %p}<extra>" + name + "</extra>",
        )
    fig.add_hline(y=threshold, line_dash="dash", line_color=LINE)
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0), yaxis_range=[0, 1.02],
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    st.plotly_chart(fig, use_container_width=True, key="scores_over_time")


def _confidence_vs_results(buys, threshold, missing):
    st.subheader("Does higher confidence mean better picks?")
    st.caption(f"Share of scores that hit the model's own target: up {metrics.TARGET_GAIN:.1%} before "
               f"down {metrics.TARGET_LOSS:.1%}, within {metrics.TARGET_BARS} four-hour bars.")
    judged = buys[buys["hit"].notna()]
    if judged.empty:
        st.info("None of these scores is old enough to judge yet, or Alpaca prices were unavailable.")
    else:
        bands = metrics.hit_rate_by_score(buys, threshold)
        average = judged["hit"].mean() * 100
        enough = bands["scores"] >= MIN_SCORES
        fig = _bars(
            labels=[f"{b.band} ({b.scores:,})" for b in bands.itertuples()],
            values=bands["rate"].where(enough, 0),
            text=[f"{b.rate:.0f}%" if ok else "too few" for b, ok in zip(bands.itertuples(), enough)],
            highlight=bands["cleared"],
            hover=[f"{b.hits:,} of {b.scores:,} hit the target" for b in bands.itertuples()],
        )
        fig.add_vline(x=average, line_dash="dash", line_color=LINE,
                      annotation_text=f"Average {average:.0f}%", annotation_position="top")
        fig.update_xaxes(range=[0, 100])
        st.plotly_chart(fig, use_container_width=True, key="confidence_vs_results")
        st.caption("The number of scores is in brackets. If confidence is a good guide, the bars get "
                   "longer down the list. Entry is the first bar to open after the scan.")
    if missing:
        st.warning(f"No Alpaca prices for {len(missing)} stock(s), left out here: {', '.join(missing[:10])}"
                   + ("…" if len(missing) > 10 else "") + " If that looks wrong, try **Refresh data**.")


def _one_scan(buys, threshold):
    st.subheader("One scan, ranked")
    started = buys.groupby("scan")["timestamp"].min().dt.tz_convert(metrics.LOCAL_TZ)
    orders = _ordered(buys).groupby(buys["scan"]).sum()

    def label(scan):
        n = orders[scan]
        return f"{started[scan]:%b %d, %I:%M %p} · {n or 'no'} buy order{'' if n == 1 else 's'}"

    scan = st.selectbox("Scan", options=list(started.index[::-1]), format_func=label)
    rows = buys[buys["scan"] == scan].sort_values("probability", ascending=False)
    fig = _bars(
        labels=rows["symbol"], values=rows["probability"],
        text=[f"{p:.2f}" for p in rows["probability"]], highlight=_ordered(rows),
        hover=[f"{r.probability:.3f} at ${r.price:,.2f}" for r in rows.itertuples()],
    )
    fig.add_vline(x=threshold, line_dash="dash", line_color=LINE,
                  annotation_text=f"Threshold {threshold:.3f}", annotation_position="top")
    fig.update_xaxes(range=[0, 1.1])
    st.plotly_chart(fig, use_container_width=True, key="one_scan")


def _sell_model(sells):
    st.subheader("Is the sell model making a choice?")
    if sells.empty:
        st.info("No held positions were checked for the selected filters.")
        return
    said_sell = sells["signal_fired"].astype(str).str.lower().eq("true")
    st.write(f"It said “sell” in {said_sell.sum():,} of {len(sells):,} checks of held positions. "
             "This is what the bot did after each check:")
    counts = sells["action_taken"].map(SELL_OUTCOMES).fillna("Other").value_counts()
    fig = _bars(labels=counts.index, values=counts, text=counts.astype(str),
                highlight=counts.index == SELL_OUTCOMES["SELL_ORDER"],
                hover=[f"{n / len(sells):.0%} of checks" for n in counts])
    fig.update_xaxes(range=[0, counts.max() * 1.12])
    st.plotly_chart(fig, use_container_width=True, key="sell_model")


def _bars(labels, values, text, highlight, hover):
    fig = go.Figure(go.Bar(
        x=list(values), y=list(labels), orientation="h",
        marker_color=[BLUE if h else GRAY for h in highlight],
        hovertext=list(hover), hovertemplate="%{y}: %{hovertext}<extra></extra>",
    ))
    # Values sit in a column on the right, clear of the bars and reference lines
    for label, value in zip(labels, text):
        fig.add_annotation(x=1, xref="paper", xanchor="right", y=label, text=value, showarrow=False)
    fig.update_layout(height=70 + 36 * len(labels), margin=dict(l=0, r=0, t=30, b=0), bargap=0.4)
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(autorange="reversed", type="category")
    return fig

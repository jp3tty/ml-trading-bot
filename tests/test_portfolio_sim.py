"""Hand-worked trades for ml/portfolio_sim.py."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.portfolio_sim import simulate


def run(bars, n_names=1, **kw):
    """bars: list of (open, high, low, close); every name gets the same prices."""
    days = pd.bdate_range('2024-07-01', periods=len(bars) // 2 + 1, tz='UTC')
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in (12, 16)][:len(bars)])
    cols = [f'S{k}' for k in range(n_names)]
    a = np.array(bars, dtype=float)
    wide = {c: pd.DataFrame({s: a[:, k] for s in cols}, index=index)
            for k, c in enumerate(('open', 'high', 'low', 'close'))}
    shape = (len(bars), n_names)
    return simulate(wide, np.ones(shape), np.ones(shape, bool), index[0], **{'cost_bps': 0, **kw})


FLAT = (100, 100.5, 99.5, 100)


@pytest.mark.parametrize('bar, ret, why', [
    ((100, 103, 99.5, 102), 0.025, 'target'),
    ((100, 101, 97, 98), -0.02, 'stop'),
    ((95, 96, 94, 95), -0.05, 'stop'),        # opened below the stop: filled at the open
    ((104, 105, 97, 100), 0.04, 'target'),    # opened above the target: filled at the open
    ((100, 103, 97, 100), -0.02, 'stop'),     # both touched: counts as the stop
])
def test_exits(bar, ret, why):
    t, _ = run([FLAT, bar])
    assert (t.iloc[0]['why'], t.iloc[0]['ret']) == (why, pytest.approx(ret))


def test_max_hold_sells_flat_but_keeps_winners():
    t, _ = run([FLAT] * 13)
    assert (t.iloc[0]['why'], t.iloc[0]['bars']) == ('max_hold', 12)
    t, _ = run([FLAT] + [(101, 101.5, 100.5, 101)] * 15)
    assert t.empty


def test_sell_gain_and_costs():
    t, _ = run([FLAT, (100, 101, 99.5, 100.6)], sell_gain=0.005)
    assert t.iloc[0]['ret'] == pytest.approx(0.006)
    t, _ = run([FLAT, (100, 101, 97, 98)], cost_bps=10)
    assert t.iloc[0]['ret'] == pytest.approx(98 * 0.999 / (100 * 1.001) - 1)


def test_limits_and_cooldown():
    _, c = run([FLAT] * 8, n_names=30)
    assert c['held'].tolist() == [5, 10, 15, 20, 20, 20, 20, 20]
    stop = (100, 101, 97, 100)
    t, _ = run([FLAT, stop] + [FLAT] * 12 + [stop])
    assert len(t) == 2
    assert t.iloc[1]['bought'] - t.iloc[0]['sold'] >= pd.Timedelta(days=7)

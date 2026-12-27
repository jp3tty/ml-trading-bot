"""Tests for the dashboard calculations.

Run from the project folder: poetry run python -m unittest tests.test_dashboard_metrics
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import metrics  # noqa: E402

T0 = pd.Timestamp("2026-12-01T12:00", tz="UTC")


def fills(*rows):
    return pd.DataFrame([
        dict(order_id=str(i), symbol="X", side=side, qty=qty, fill_price=price,
             order_type=kind, filled_at=T0 + pd.Timedelta(hours=i))
        for i, (side, qty, price, kind) in enumerate(rows)
    ])


def bars(moves):
    """Bars that open at 100 and reach the given (high, low), padded with flat bars."""
    moves = moves + [(100, 100)] * (metrics.TARGET_BARS - len(moves))
    index = pd.date_range(T0, periods=len(moves), freq="4h")
    return pd.DataFrame([dict(open=100, high=h, low=l) for h, l in moves], index=index)


class MatchTrades(unittest.TestCase):
    def test_one_sale_closes_two_buys(self):
        t = metrics.match_trades(fills(("buy", 10, 10, "limit"), ("buy", 5, 11, "limit"),
                                       ("sell", 15, 12, "market")))
        self.assertEqual(list(t["pl"]), [20, 5])
        self.assertEqual(set(t["exit_via"]), {"🤖 Bot Sell"})

    def test_second_buy_is_not_given_the_first_sale(self):
        t = metrics.match_trades(fills(("buy", 10, 10, "limit"), ("sell", 10, 9, "stop"),
                                       ("buy", 10, 9, "limit"), ("sell", 10, 10, "limit")))
        self.assertEqual(list(t["pl"]), [-10, 10])
        self.assertEqual(list(t["exit_via"]), ["🛑 Stop Loss", "✅ Take Profit"])

    def test_part_sold_leaves_the_rest_open(self):
        t = metrics.match_trades(fills(("buy", 10, 10, "limit"), ("sell", 4, 11, "limit")))
        self.assertEqual(list(t["qty"]), [4, 6])
        self.assertTrue(pd.isna(t["exit_at"].iloc[1]))

    def test_sale_without_a_known_buy_is_ignored(self):
        self.assertTrue(metrics.match_trades(fills(("sell", 4, 11, "limit"))).empty)


class HitTarget(unittest.TestCase):
    later = T0 + pd.Timedelta(days=30)

    def test_outcomes(self):
        self.assertTrue(metrics.hit_target(bars([(100.5, 99.5), (101, 99.5)]), T0, self.later))
        self.assertFalse(metrics.hit_target(bars([(100, 99.2), (102, 100)]), T0, self.later))
        self.assertFalse(metrics.hit_target(bars([(102, 99)]), T0, self.later))  # both: a miss
        self.assertFalse(metrics.hit_target(bars([]), T0, self.later))           # neither in time

    def test_not_judged_until_the_window_ends(self):
        end = T0 + metrics.TARGET_BARS * metrics.BAR_LENGTH
        self.assertIsNone(metrics.hit_target(bars([(102, 100)]), T0, end - pd.Timedelta(minutes=1)))
        self.assertTrue(metrics.hit_target(bars([(102, 100)]), T0, end))


class CurrentModel(unittest.TestCase):
    def test_starts_after_the_last_threshold_change(self):
        s = pd.DataFrame({
            "timestamp": [T0 + pd.Timedelta(minutes=m) for m in (0, 60, 61, 180)],
            "side": ["BUY", "BUY", "SELL", "BUY"],
            "threshold": [0.7, 0.8, 0.5, 0.8],
        })
        out = metrics.current_model_signals(s)
        self.assertEqual(list(out["threshold"]), [0.8, 0.5, 0.8])
        self.assertEqual(list(out["scan"]), [0, 0, 1])


if __name__ == "__main__":
    unittest.main()

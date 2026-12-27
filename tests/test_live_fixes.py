"""Tests for the market-hours guard and the unfilled-buy check.

Run from the project folder: poetry run python -m unittest tests.test_live_fixes
Nothing here contacts Alpaca.
"""
import csv
import os
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace as NS
from unittest import mock

import pandas as pd

import ml_trader
import paper_trade_validator as ptv
from alpaca_trading import regular_session_open


def clock(now, close, is_open=True):
    tz = "America/New_York"
    return NS(is_open=is_open, timestamp=pd.Timestamp(now, tz=tz), next_close=pd.Timestamp(close, tz=tz))


class SessionGuard(unittest.TestCase):
    def test_hours(self):
        close = "2026-12-28 16:00"
        self.assertTrue(regular_session_open(clock("2026-12-28 09:30", close)))
        self.assertTrue(regular_session_open(clock("2026-12-28 15:45", close)))
        self.assertFalse(regular_session_open(clock("2026-12-28 15:46", close)))
        self.assertFalse(regular_session_open(clock("2026-12-28 12:00", close, is_open=False)))
        # Even if the clock ever reports overnight trading as open
        self.assertFalse(regular_session_open(clock("2026-12-28 22:15", "2026-12-29 20:00")))

    def test_early_close(self):
        close = "2026-12-24 13:00"
        self.assertTrue(regular_session_open(clock("2026-12-24 12:00", close)))
        self.assertFalse(regular_session_open(clock("2026-12-24 12:50", close)))

    def test_closed_scan_does_nothing(self):
        with mock.patch.object(ptv, "AlpacaConnection") as conn, \
             mock.patch.object(ptv, "MLTrader") as trader, \
             mock.patch.object(ptv, "ensure_log_files"):
            conn.return_value.can_trade_now.return_value = False
            ptv.run_scan()
            trader.assert_not_called()
            conn.return_value.place_bracket_order.assert_not_called()


class LogTest(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        self.addCleanup(os.remove, self.path)
        for mod in (ptv, ml_trader):
            p = mock.patch.object(mod, "ORDER_LOG", self.path)
            p.start()
            self.addCleanup(p.stop)

    def write(self, *rows):
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ptv.ORDER_FIELDS)
            w.writeheader()
            for ts, sym, side, qty, oid in rows:
                w.writerow(dict(timestamp=ts, symbol=sym, side=side, qty=qty, entry_price=10, order_id=oid))

    def sync(self, order=None, history=(), held=()):
        api = mock.Mock()
        if order is None:
            api.get_order.side_effect = RuntimeError("network down")
        else:
            api.get_order.return_value = order
        api.list_orders.return_value = list(history)
        conn = mock.Mock(api=api)
        conn.get_live_price.return_value = 11.0
        with open(self.path, newline="") as f:
            before = len(list(csv.DictReader(f)))
        ptv.sync_bracket_exits(conn, set(held))
        with open(self.path, newline="") as f:
            return list(csv.DictReader(f))[before:]

    BUY = ("2026-12-28T15:00:00", "NVDA", "BUY", 7, "b1")

    def test_waiting_buy_is_left_alone(self):
        self.write(self.BUY)
        for status in ("new", "accepted", "pending_new", "held", "partially_filled"):
            self.assertEqual(self.sync(NS(status=status, filled_qty="0", legs=None)), [])

    def test_unreachable_alpaca_is_not_a_sale(self):
        self.write(self.BUY)
        self.assertEqual(self.sync(None), [])

    def test_never_filled_is_cancel_without_cooldown(self):
        self.write(self.BUY)
        order = NS(status="canceled", filled_qty="0", legs=None)
        rows = self.sync(order)
        self.assertEqual([(r["side"], r["qty"]) for r in rows], [("CANCEL", "7")])
        self.assertEqual(self.sync(order), [])  # logged once only
        self.assertEqual(ml_trader.MLTrader._symbols_in_cooldown(None, 36500), {})

    def test_real_exit_is_logged(self):
        self.write(self.BUY)
        leg = NS(id="s1", side="sell", status="filled", filled_avg_price="12.5", filled_qty="7")
        rows = self.sync(NS(status="filled", filled_qty="7", legs=[leg]))
        self.assertEqual([(r["side"], r["qty"], r["entry_price"], r["order_id"]) for r in rows],
                         [("SELL", "7", "12.5", "s1")])

    def test_partial_fill_exit(self):
        self.write(self.BUY)
        sell = NS(id="s1", side="sell", symbol="NVDA", filled_avg_price="12.5", filled_qty="4")
        rows = self.sync(NS(status="canceled", filled_qty="4", legs=None), history=[sell])
        self.assertEqual([(r["side"], r["qty"]) for r in rows], [("SELL", "4")])

    def test_double_logged_sale_does_not_hide_next_exit(self):
        self.write(("2026-08-26T18:56:38", "SPCX", "BUY", 7, "a"),
                   ("2026-08-27T23:20:44", "SPCX", "SELL", 7, "N/A"),
                   ("2026-08-28T01:15:24", "SPCX", "SELL", 7, "N/A"),
                   ("2026-09-25T18:08:46", "SPCX", "BUY", 6, "b"))
        leg = NS(id="s2", side="sell", status="filled", filled_avg_price="9", filled_qty="6")
        self.assertEqual(len(self.sync(NS(status="filled", filled_qty="6", legs=[leg]))), 1)

    def test_entry_time_is_latest_buy(self):
        self.write(("2026-10-13T21:42:49", "SPCX", "BUY", 6, "a"),
                   ("2026-12-23T21:48:18", "SPCX", "BUY", 6, "b"))
        t = ml_trader.MLTrader._get_position_entry_time(None, "SPCX")
        self.assertEqual(t, datetime(2026, 12, 23, 21, 48, 18))


if __name__ == "__main__":
    unittest.main()

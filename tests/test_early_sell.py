"""Tests that the SELL model no longer closes positions, while max hold still does.

Run from the project folder: poetry run python -m unittest tests.test_early_sell
Nothing here contacts Alpaca.
"""
import unittest
from datetime import datetime
from types import SimpleNamespace as NS
from unittest import mock

import pandas as pd

import ml_trader
import paper_trade_validator as ptv

BARS = pd.DataFrame({"close": [100.0] * 120},
                    index=pd.date_range("2026-11-01", periods=120, freq="4h", tz="UTC"))
OLD, RECENT = datetime(2026, 11, 2), datetime(2026, 11, 20, 12)
SELL = {"is_sell": True, "probability": 0.9, "threshold": 0.04}


class ScheduledBot(unittest.TestCase):
    """paper_trade_validator.run_scan, the script GitHub runs."""

    def scan(self, entry_price, entry_time, early_sell=False):
        trader = mock.Mock(max_hold_bars=12)
        trader.get_held_positions.return_value = {"XYZ": NS(avg_entry_price=str(entry_price), qty="5")}
        trader.fetch_recent_data.return_value = BARS
        trader.sell_detector.predict.return_value = SELL
        trader._get_position_entry_time.return_value = entry_time
        trader._symbols_in_cooldown.return_value = {}
        conn = mock.Mock()
        conn.can_trade_now.return_value = True
        conn.get_pending_buys.return_value = set()
        conn.api.list_orders.return_value = [NS(id="stop"), NS(id="target")]
        with mock.patch.multiple(ptv, AlpacaConnection=mock.Mock(return_value=conn),
                                 MLTrader=mock.Mock(return_value=trader), EARLY_SELL=early_sell,
                                 ensure_log_files=mock.DEFAULT, print_model_info=mock.DEFAULT,
                                 sync_bracket_exits=mock.DEFAULT, print_open_positions=mock.DEFAULT,
                                 log_order=mock.DEFAULT, log_signal=mock.DEFAULT) as m:
            ptv.run_scan(symbols=[])
        return conn.api, m["log_signal"].call_args[0][3]

    def test_winner_keeps_its_stop_and_target(self):
        api, action = self.scan(98.5, RECENT)  # up 1.5%
        self.assertEqual(action, "EARLY_SELL_OFF")
        api.close_position.assert_not_called()
        api.cancel_order.assert_not_called()

    def test_old_loser_is_still_closed(self):
        api, action = self.scan(101, OLD)
        self.assertEqual(action, "MAX_HOLD_ORDER")
        api.close_position.assert_called_once_with("XYZ")

    def test_recent_loser_is_left_alone(self):
        api, action = self.scan(101, RECENT)
        self.assertEqual(action, "PNL_GATE")
        api.close_position.assert_not_called()

    def test_switch_turns_it_back_on(self):
        api, action = self.scan(98.5, RECENT, early_sell=True)
        self.assertEqual(action, "SELL_ORDER")
        api.close_position.assert_called_once_with("XYZ")


class ManualBot(unittest.TestCase):
    """ml_trader.run, the same rules for manual runs."""

    def sells(self, entry_price, entry_time, early_sell=False):
        bot = ml_trader.MLTrader.__new__(ml_trader.MLTrader)
        bot.conn, bot.max_hold_bars = mock.Mock(), 12
        bot.conn.can_trade_now.return_value = True
        bot.conn.get_pending_buys.return_value = set()
        held = {"XYZ": NS(avg_entry_price=str(entry_price), qty="5")}
        with mock.patch.multiple(bot, create=True, get_held_positions=mock.Mock(return_value=held),
                                 fetch_recent_data=mock.Mock(return_value=BARS),
                                 should_sell=mock.Mock(return_value=(True, 0.9)),
                                 _get_position_entry_time=mock.Mock(return_value=entry_time),
                                 _symbols_in_cooldown=mock.Mock(return_value={}),
                                 execute_trade=mock.Mock()), \
             mock.patch.multiple(ml_trader, EARLY_SELL=early_sell, _log_order=mock.DEFAULT):
            bot.run(symbols=[])
            return [c.args[:2] for c in bot.execute_trade.call_args_list]

    def test_rules(self):
        self.assertEqual(self.sells(98.5, RECENT), [])
        self.assertEqual(self.sells(101, OLD), [("XYZ", "SELL")])
        self.assertEqual(self.sells(98.5, RECENT, early_sell=True), [("XYZ", "SELL")])


class Shipped(unittest.TestCase):
    def test_switch_is_off(self):
        self.assertIs(ml_trader.EARLY_SELL, False)
        self.assertIs(ptv.EARLY_SELL, False)


if __name__ == "__main__":
    unittest.main()

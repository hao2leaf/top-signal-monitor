from unittest.mock import Mock

import pandas as pd
import pytest

from mrna_monitor.config import load_config
from mrna_monitor.path_options import sessions
from mrna_monitor.short_puts import put_expiry, simulate_put, statistics


def prices():
    days = sessions(2024)
    dates = days[(days >= "2024-01-05") & (days <= "2024-01-23")]
    return pd.DataFrame({"Open": 100.0, "Close": 100.0, "rv20": 0.30}, index=dates)


def test_entry_uses_next_open_and_previous_close_volatility():
    cfg, frame = load_config(), prices()
    frame.loc["2024-01-08", ["Open", "Close", "rv20"]] = [105.0, 80.0, 0.75]
    atm = simulate_put(frame, 0, 0.0, cfg)
    otm = simulate_put(frame, 0, 0.03, cfg)
    assert atm["entry"] == "2024-01-08" and atm["strike"] == 105.0
    assert otm["strike"] == pytest.approx(105 * 0.97)
    assert atm["entry_iv"] == otm["entry_iv"] == pytest.approx(0.30 * 1.2)
    assert atm["premium"] > otm["premium"]


def test_week_gate_break_even_and_first_profitable_close(monkeypatch):
    frame, cfg = prices(), load_config()
    # Even an early large profit cannot close the trade during week one.
    frame.loc["2024-01-10", "Close"] = 60.0
    frame.loc["2024-01-16", "Close"] = 97.0
    frame.loc["2024-01-17", "Close"] = 96.0

    # Entry debit = 3.0. First eligible close nets exactly 3.0, next nets 3.5.
    def quote(_, spot, rv, days):
        return (2.5 if days == 14 else {60.0: 40.0, 97.0: 3.5, 96.0: 4.0}[spot]), 0.5

    pricing = Mock(side_effect=quote)
    monkeypatch.setattr("mrna_monitor.short_puts.quote", pricing)
    result = simulate_put(frame, 0, 0, cfg)
    assert pricing.call_count == 3
    assert result["eligible_from"] == "2024-01-15"  # Closed for MLK Day.
    assert result["first_check"] == "2024-01-16" and result["first_roi"] == 0
    assert result["exit"] == "2024-01-17" and result["reason"] == "随后转盈"
    assert result["pnl_usd"] == 50.0


def test_first_eligible_win_is_taken_even_if_the_stock_falls_further():
    cfg, frame = load_config(), prices()
    frame.loc["2024-01-16", "Close"] = 80.0
    frame.loc["2024-01-17", "Close"] = 50.0
    trade = simulate_put(frame, 0, 0.0, cfg)
    assert (
        trade["reason"] == "首检盈利"
        and trade["exit"] == trade["first_check"] == "2024-01-16"
    )
    assert trade["first_roi"] == trade["roi"] > 0


def test_expiry_is_intrinsic_and_cannot_lose_more_than_debit():
    cfg, frame = load_config(), prices()
    out = simulate_put(frame, 0, 0.03, cfg)
    assert out["exit"] == out["expiry"] == "2024-01-22"
    assert out["roi"] == -1 and out["net_proceeds"] == 0 and out["reason"] == "到期结算"
    frame.loc["2024-01-22", "Close"] = 75.0
    itm = simulate_put(frame, 0, 0.03, cfg)
    assert itm["exit_mid"] == 22.0 and itm["exit_cost"] == pytest.approx(22 * 0.05)
    assert itm["pnl_usd"] == pytest.approx((22 * 0.95 - itm["debit"]) * 100)


def test_unfinished_pair_does_not_enter_mature_sample():
    cfg, frame = load_config(), prices().loc[:"2024-01-16"].copy()
    wait = simulate_put(frame.iloc[:1], 0, 0.0, cfg)
    assert wait["entry"] is None and wait["reason"] == "等待入场"
    pending = simulate_put(frame, 0, 0.0, cfg)
    assert pending["exit"] is None and pending["roi"] is None and not pending["mature"]
    frame.loc["2024-01-16", "Close"] = 50.0
    early = simulate_put(frame, 0, 0.0, cfg)
    assert early["roi"] > 0 and not early["mature"]
    assert statistics(pd.DataFrame([pending, early]))[0] == 0


def test_nearest_friday_and_holiday_expiry():
    assert put_expiry(pd.Timestamp("2024-03-15"), 14, True) == pd.Timestamp(
        "2024-03-28"
    )
    assert put_expiry(pd.Timestamp("2024-01-09"), 14, False) == pd.Timestamp(
        "2024-01-23"
    )
    assert put_expiry(pd.Timestamp("2024-01-09"), 14, True) == pd.Timestamp(
        "2024-01-26"
    )


def test_payoff_uses_mean_win_over_mean_loss_in_both_units():
    rows = pd.DataFrame(
        {
            "mature": [True] * 3,
            "roi": [0.1, 0.2, -0.25],
            "pnl_usd": [10.0, 20.0, -100.0],
        }
    )
    n, wins, rate, per_premium, per_contract, mean = statistics(rows)
    assert (n, wins, rate) == (3, 2, "66.7%")
    assert (per_premium, per_contract, mean) == ("0.60", "0.15", "1.7%")

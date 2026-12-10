from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from mrna_monitor.baseline_diagnosis import (
    QuoteState,
    break_even,
    call_delta,
    capital_profile,
    delta_stock_position,
    repricing_step,
)
from mrna_monitor.baseline_timing import (
    analyze_timing,
    forward_bars,
    midrank,
    random_metrics,
)
from mrna_monitor.study import option_mark


def test_greek_bridge_reconciles_realized_with_costs_and_zero_recovery():
    k, r = 105, 0.025
    for path in [
        [
            QuoteState(100, 0.6, 18.27),
            QuoteState(105, 0.7, 18),
            QuoteState(135, 0.9, 2.27),
        ],
        [
            QuoteState(100, 0.6, 12.27),
            QuoteState(60, 0.35, 2.27),
            QuoteState(59, 0.4, 0.27),
        ],
    ]:
        mids = [option_mark(q.spot, k, q.iv, r, q.days, 1) for q in path]
        entry_fee = max(mids[0] * 0.05, 0.1)
        exit_fee = min(mids[-1], max(mids[-1] * 0.05, 0.1))
        expected = 100 * (
            max(0, mids[-1] - max(mids[-1] * 0.05, 0.1)) - mids[0] - entry_fee
        )
        parts = [repricing_step(a, b, k, r) for a, b in pairwise(path)]
        assert all(p["gamma"] >= -1e-10 for p in parts)
        attributed = 100 * (sum(sum(p.values()) for p in parts) - entry_fee - exit_fee)
        assert attributed == pytest.approx(expected, rel=1e-9, abs=1e-8)
    initial = QuoteState(100, 0.6, 20)
    linear = repricing_step(initial, initial._replace(spot=108), k, r)
    assert linear["delta"] == pytest.approx(8 * call_delta(initial, k, r))
    assert linear["gamma"] > 0 and linear["theta"] == linear["vega"] == 0
    assert repricing_step(initial, initial._replace(days=10), k, r)["theta"] < 0
    assert repricing_step(initial, initial._replace(iv=0.9), k, r)["vega"] > 0


def test_seeded_random_reference_reproduces_paired_group_sizes_and_ties():
    pool = pd.Series([-0.1, 0.05, 0.12, 0.25, np.nan, 0.5, np.nan])
    signal = pool.iloc[[0, 1, 4]]
    seed, draws = 20261210, 500
    result = random_metrics(pool, signal, np.random.default_rng(seed), draws)
    assert result == random_metrics(pool, signal, np.random.default_rng(seed), draws)
    assert result != random_metrics(
        pool, signal, np.random.default_rng(seed + 1), draws
    )
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        picked = rng.choice([0, 1, 2, 3, 5], 2, replace=False)
        censored = rng.choice([4, 6], 1, replace=False)
        assert len({*picked, *censored}) == len(signal)
        samples.append(pool.loc[picked].mean())
    assert result["mean_random_percentile"] == pytest.approx(midrank(samples, -0.025))
    assert midrank([0, 1, 1, 2], 1) == 50


def test_delta_matched_stock_is_fixed_fractional_shares_per_contract():
    shares, capital = delta_stock_position(0.4175, 2, 100, 50)
    assert shares == pytest.approx(83.5)
    assert capital == pytest.approx(4175)
    assert shares * (58 - 50) == pytest.approx(668)
    assert shares * (58 - 50) / capital == pytest.approx(0.16)
    assert delta_stock_position(0, 2, 100, 50) == (0, 0)


def test_forward_extremes_skip_signal_bar_and_censor_at_frozen_cutoff():
    days = pd.bdate_range("2026-12-01", periods=10)
    close = np.arange(100, 110, dtype=float)
    frame = pd.DataFrame(
        {"Close": close, "High": close + 1, "Low": close - 1}, index=days
    )
    frame.loc[days[0], ["High", "Low"]] = [999, 1]
    move = forward_bars(frame, 2).iloc[0]
    assert move.stock_mfe == pytest.approx(0.03)
    assert move.stock_mae == 0
    assert move.forward_return == pytest.approx(0.02)
    s, detail = analyze_timing(
        frame, [days[0], pd.Timestamp("2026-12-08")], draws=7, horizons=[2]
    )
    oos = s[s.split.eq("oos")].iloc[0]
    assert (oos.candidate_count, oos.observed_count) == (2, 1)
    censored = detail[~detail.complete].iloc[0]
    assert censored.observed_sessions == 1 and np.isnan(censored.stock_mfe)
    assert np.isnan(censored.forward_return) and pd.isna(censored.end_date)


def test_be_prices_recover_entry_cash_at_observed_exit_volatility():
    for debit in [0.75, 4.0]:
        initial, strike, event = 100, 103, QuoteState(104, 0.55, 7.27)
        levels = break_even(debit, initial, strike, event, 0.01, 0.05, 0.10)
        exit_mid = option_mark(
            levels["actual_exit_breakeven_spot"], strike, event.iv, 0.01, event.days, 1
        )
        assert exit_mid - max(exit_mid * 0.05, 0.1) == pytest.approx(debit, abs=1e-10)
        intrinsic = initial * (1 + levels["expiry_net_breakeven_return"]) - strike
        assert intrinsic - max(intrinsic * 0.05, 0.1) == pytest.approx(debit)


def test_capital_netting_and_occupied_calendar_days_including_weekend():
    days = pd.bdate_range("2026-03-06", periods=4)
    trades = pd.DataFrame(
        {
            "entry": [days[0], days[1]],
            "exit": [days[1], days[2]],
            "option_cost_usd": [100, 200],
            "realized_pnl_usd": [10, 30],
        }
    )
    p = capital_profile(trades, days, days[0], days[-1])
    assert p["peak"] == 200 and p["on_peak"] == 0.2
    assert p["invested_sessions"] == 2 and p["sessions"] == 4
    assert p["invested_calendar_days"] == 4 and p["calendar_days"] == 6

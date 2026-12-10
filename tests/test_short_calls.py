import pandas as pd
import pytest

from mrna_monitor.config import load_config
from mrna_monitor.path_options import sessions
from mrna_monitor.short_calls import LIMIT, cluster_conflicts, simulate_call


def market():
    days = sessions(2024)
    days = days[(days >= "2024-02-02") & (days <= "2024-02-29")]
    return pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Close": 100.0, "rv20": 0.30}, index=days
    )


@pytest.fixture
def simple_quotes(monkeypatch):
    # Entry at 100 gives a debit of 10; a net bid of 25 matches the early 150% target exactly.
    config = load_config()
    config["path_study"].update(slip_fraction=0, slip_min=0)
    seen = []

    def quote(book, spot, vol, days):
        seen.append((spot, vol))
        return max(0, spot - 90), 0.0

    monkeypatch.setattr("mrna_monitor.short_calls.quote", quote)
    return config, seen


def test_all_call_strikes_use_next_open_and_previous_close_volatility():
    cfg, frame = load_config(), market()
    frame.loc["2024-02-05", ["Open", "High", "Close", "rv20"]] = [104, 125, 117, 0.90]
    trades = [
        simulate_call(frame, 0, k, cfg, early_target=1.5) for k in (0, 0.03, 0.05)
    ]
    assert all(
        t["entry"] == "2024-02-05" and t["entry_iv"] == pytest.approx(0.36)
        for t in trades
    )
    assert [t["strike"] for t in trades] == pytest.approx([104, 107.12, 109.2])
    assert trades[0]["premium"] > trades[1]["premium"] > trades[2]["premium"]


def test_early_threshold_is_strict_and_entry_day_is_checked(simple_quotes):
    cfg, _ = simple_quotes
    frame = market()
    frame.loc["2024-02-05", "Close"] = 115.0
    frame.loc["2024-02-06", "Close"] = 117.0
    trade = simulate_call(frame, 0, 0, cfg, early_target=1.5)
    assert (trade["exit"], trade["reason"], trade["roi"]) == (
        "2024-02-06",
        "提前达标",
        1.7,
    )
    alternative = simulate_call(frame, 0, 0, cfg, early_target=0.5)
    assert alternative["exit"] == "2024-02-05" and alternative["roi"] == 1.5


@pytest.mark.parametrize(
    "first_close,expected,reason",
    [
        (101, "2024-02-20", "满两周首检盈利"),
        (100, "2024-02-21", "随后转盈"),
    ],
)
def test_first_open_session_after_two_weeks_and_positive_only(
    simple_quotes, first_close, expected, reason
):
    cfg, _ = simple_quotes
    frame = market()
    frame.loc["2024-02-16", "Close"] = 109  # A pre-gate gain below the early target.
    frame.loc["2024-02-20", "Close"] = first_close
    frame.loc["2024-02-21", "Close"] = 103
    trade = simulate_call(frame, 0, 0, cfg, early_target=1.5)
    assert trade["regular_from"] == "2024-02-19"  # NYSE holiday.
    assert trade["exit"] == expected and trade["reason"] == reason


def test_intraday_limit_uses_previous_vol_and_does_not_sell_at_the_high(simple_quotes):
    cfg, seen = simple_quotes
    frame = market()
    frame.loc["2024-02-05", "rv20"] = 0.41
    frame.loc["2024-02-06", ["High", "rv20"]] = [144, 0.99]
    trade = simulate_call(frame, 0, 0, cfg, mode=LIMIT, early_target=1.5)
    assert (144, 0.41) in seen and (144, 0.99) not in seen
    assert trade["exit"] == "2024-02-06" and trade["exit_method"] == "盘中限价"
    assert trade["exit_spot"] is None and trade["net_proceeds"] == pytest.approx(25.01)
    assert simulate_call(frame, 0, 0, cfg, early_target=1.5)["exit"] == "2024-02-26"


def test_intraday_gap_and_post_gate_crossing_fill_differently(simple_quotes):
    cfg, _ = simple_quotes
    frame = market()
    frame.loc["2024-02-06", ["Open", "High"]] = [130, 145]
    gap = simulate_call(frame, 0, 0, cfg, mode=LIMIT, early_target=1.5)
    assert gap["exit_method"] == "开盘" and gap["net_proceeds"] == 40
    frame = market()
    trade = simulate_call(frame, 0, 0, cfg, mode=LIMIT, early_target=1.5)
    assert trade["exit"] == "2024-02-20" and trade["net_proceeds"] == pytest.approx(
        10.01
    )


def test_forced_expiry_and_pending_observations():
    cfg, frame = load_config(), market()
    for m in (0, 0.03, 0.05):
        out = simulate_call(frame, 0, m, cfg, early_target=1.5)
        assert out["expiry"] == out["exit"] == "2024-02-26"
        assert out["roi"] == -1 and out["mature"] and out["reason"] == "到期结算"
    pending = simulate_call(frame.loc[:"2024-02-12"], 0, 0, cfg, early_target=1.5)
    assert not pending["mature"] and "exit" not in pending
    wait = simulate_call(frame.iloc[:1], 0, 0, cfg, early_target=1.5)
    assert not wait["mature"] and "entry" not in wait


def test_cluster_reentry_requires_previous_sale_by_signal_close():
    rows = [
        ("2026-07-17", "2026-07-20", "2026-08-10"),
        ("2026-08-07", "2026-08-10", "2026-08-19"),
        ("2026-08-10", "2026-08-11", None),
        ("2026-08-12", "2026-08-13", "2026-08-14"),
    ]
    ledger = pd.DataFrame(rows, columns=["signal", "entry", "exit"]).assign(
        cluster="2026-07-17",
        otm=0.0,
        early_target=1.5,
        mode="收盘检查",
        expiry_rule="目标到期日",
        iv_factor=1.2,
    )
    conflict = cluster_conflicts(ledger)
    assert pd.isna(conflict[0]) and conflict[1] == "2026-07-17"
    assert pd.isna(conflict[2]) and conflict[3] == "2026-08-10"

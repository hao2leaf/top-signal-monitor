import csv
from datetime import date, datetime, timezone
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import yaml

from mrna_monitor.cli import ROOT, config_at, run
from mrna_monitor.engine import prior_above_count, replay
from mrna_monitor.market import calendar, prices
from mrna_monitor.service import flush, load_state, provisional, queue, record, report_friday, weekly_summary


@pytest.fixture(scope="module")
def cfg():
    return config_at(ROOT)


@pytest.fixture(scope="module")
def schedule(cfg):
    return calendar(cfg, cfg["history_start"], "2026-12-20")


@pytest.mark.parametrize("symbol", ["MRNA", "CRWD", "PANW"])
def test_official_tape_matches_independent_frozen_research(symbol, cfg, schedule):
    bars = prices(ROOT, symbol, cfg, schedule, "2026-12-09", offline=True)
    observations = replay(bars, schedule, cfg, cfg["study_start"])
    actual = [(d, e["kind"][1], "+".join(e["codes"]), e["cluster"], str(e.get("screen", "")))
              for d, row in observations.items() for e in row["events"] if e["kind"] in ("L2", "L3")]
    with (ROOT / "tests/fixtures/r2_events.csv").open(encoding="utf8") as src:
        expected = [(r["date"],r["level"],r["codes"],r["cluster"],r["screen"]) for r in csv.DictReader(src) if r["symbol"] == symbol]
    assert actual == expected


def test_r2_excludes_today_requires_all_ten_valid_and_strictly_above():
    close = pd.Series([2., 2., 2., 2., 1., 1., 1., 1., 1., 1., 100., 2.])
    ma = pd.Series(1., index=close.index)
    assert pd.isna(prior_above_count(close, ma)[9])
    assert prior_above_count(close, ma)[10] == 4
    close[3] = 1.
    assert prior_above_count(close, ma)[10] == 3
    ma[0] = np.nan
    assert pd.isna(prior_above_count(close, ma)[10])
    assert not pd.isna(prior_above_count(close, ma)[11])


def test_saturday_beijing_boundary():
    assert report_friday(datetime(2026,12,12,2,16,tzinfo=timezone.utc)) == date(2026,12,4)
    assert report_friday(datetime(2026,12,12,2,17,tzinfo=timezone.utc)) == date(2026,12,11)


def test_preview_subset_is_independent_of_watchlist_and_cannot_send(tmp_path, monkeypatch, capsys):
    import mrna_monitor.cli as cli
    cfg = config_at(ROOT)
    cfg["symbols"] = ["EXAMPLE"]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    stamp = datetime(2026,12,12,2,17,tzinfo=timezone.utc)
    seen = []
    def fake_prices(root, symbol, *args, **kwargs):
        seen.append(symbol)
        return object()
    days = pd.bdate_range("2026-12-07","2026-12-11")
    monkeypatch.setattr(cli, "prices", fake_prices)
    monkeypatch.setattr(cli, "replay", lambda *args: {str(d.date()): {"close": 20., "events": []} for d in days})
    path = tmp_path / "state.json"
    run(tmp_path, path, "weekly-preview", stamp, selected_symbols=["PANW"])
    assert seen == ["PANW"] and "PANW　本周" in capsys.readouterr().out and not path.exists()
    with pytest.raises(ValueError, match="只适用于"):
        run(tmp_path, path, "weekly", stamp, selected_symbols=["PANW"])


def test_quiet_week_one_smtp_message_all_symbols_and_no_preview_in_week(tmp_path, cfg, schedule):
    path = tmp_path/"state.json"
    state = load_state(path)
    days = schedule.loc["2026-11-23":"2026-11-27"].index.strftime("%Y-%m-%d")
    assert len(days) == 4
    for s in cfg["symbols"]:
        record(state, s, {d: {"close":123., "events":[]} for d in days}, seed=True)
    # A provisional notice alone must not enter the weekly close counts.
    state["symbols"][cfg["symbols"][0]]["preview"]["2026-11-27"] = {"L3":["C3"]}
    title, body = weekly_summary(cfg["symbols"], state, schedule, date(2026,11,27))
    assert body.count("本周无 L2、L3 收盘信号。") == len(cfg["symbols"])
    assert body.count("4/4") == len(cfg["symbols"])
    class Mail:
        count = 0
        def for_email(self, only):
            assert only
            return self
        def send(self, subject, text, *, on_sent, already_sent, **kwargs):
            assert (subject,text) == (title,body)
            self.count += 1
            on_sent("smtp")
            return True
    mail = Mail()
    for _ in range(2):
        queue(state, "weekly/2026-11-27", title, body, "email")
        assert flush(state,path,mail) == []
        state = load_state(path)
    assert mail.count == 1


def test_weekly_lists_events_and_distinguishes_missing_data(tmp_path, cfg, schedule):
    state = load_state(tmp_path/"s.json")
    event = {"kind":"L3","codes":["C1"],"above":5,"low":9.,"cluster":"2026-12-07"}
    first = cfg["symbols"][0]
    record(state,first,{"2026-12-07":{"close":10.,"events":[event]}},seed=True)
    _, body = weekly_summary(cfg["symbols"],state,schedule,date(2026,12,11))
    assert f"{first}　已核实交易日 L2 0 次，L3 1 次" in body
    assert "2026-12-07　L3 C1" in body and body.count("行情待核实") == len(cfg["symbols"])
    assert "本周无 L2、L3" not in body


def test_failed_smtp_remains_pending(tmp_path):
    path = tmp_path/"s.json"
    state = load_state(path)
    queue(state,"weekly/x","subject","body","email")
    dispatcher = Mock()
    dispatcher.for_email.return_value = None
    assert flush(state,path,dispatcher)
    assert "weekly/x" in state["outbox"] and not state["delivered"]


def test_prior_state_does_not_mix_symbols_or_confirm_failed_previews(tmp_path):
    state = load_state(tmp_path/"s.json")
    event = {"kind":"L2","codes":["T1"],"screen":False,"near_high":True,"growth":False,"cluster":"2026-12-10"}
    initial = {"2026-12-09":{"close":11.,"events":[]}}
    for s in ("MRNA","CRWD"):
        record(state,s,initial,seed=True)
    provisional(state,"CRWD","2026-12-10",{"close":10.,"events":[event]})
    record(state,"CRWD",{"2026-12-10":{"close":10.,"events":[]}})
    record(state,"MRNA",{"2026-12-10":{"close":10.,"events":[event]}})
    assert len(state["outbox"]) == 3
    assert any("cancel/CRWD" in k for k in state["outbox"])
    assert any("close/MRNA" in k for k in state["outbox"])


def test_saturday_entry_point_refreshes_and_dispatches_even_with_zero_signals(tmp_path, monkeypatch):
    import mrna_monitor.cli as cli
    root = tmp_path
    cfg = config_at(ROOT)
    if "EXAMPLE" not in cfg["symbols"]:
        cfg["symbols"].append("EXAMPLE")
    (root/"config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    days = pd.bdate_range("2026-12-07","2026-12-11")
    monkeypatch.setattr(cli,"prices",lambda *a,**kw: object())
    monkeypatch.setattr(cli,"replay",lambda *a: {str(d.date()):{"close":10.,"events":[]} for d in days})
    smtp, dispatcher = Mock(), Mock()
    dispatcher.for_email.return_value = smtp
    smtp.send.return_value = True
    stamp = datetime(2026,12,12,2,17,tzinfo=timezone.utc)
    for _ in range(2):
        run(root, root/"state.json", "weekly", stamp, dispatcher=dispatcher)
    assert smtp.send.call_count == 1
    body = smtp.send.call_args.args[1]
    assert body.count("本周无 L2、L3 收盘信号。") == len(cfg["symbols"])
    assert "EXAMPLE　本周 L2 0 次，L3 0 次" in body

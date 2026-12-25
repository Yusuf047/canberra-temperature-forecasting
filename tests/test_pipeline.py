import numpy as np
import pandas as pd
import pytest

from src import pipeline as p


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "w.csv"
    p.synthetic_weather().to_csv(path, index=False)
    return p.load_weather(path)


def test_periods_are_in_order_and_do_not_overlap(df):
    train, val, test = (p.period(df, n) for n in ("train", "validation", "test"))
    assert train["Date"].max() < val["Date"].min() and val["Date"].max() < test["Date"].min()


def test_windows_use_only_the_past(df):
    train, val = p.period(df, "train"), p.period(df, "validation")
    fx, fy = p.fit_scalers(train)
    x, y, dates = p.make_windows(val, train, 30, fx)
    assert dates.iloc[0] == val["Date"].iloc[0]
    assert len(x) == len(val) - p.HORIZON + 1
    assert np.allclose(y[0], val[p.TARGET].iloc[:7], atol=1e-4)
    last_seen = fy.inverse_transform(x[0, -1:, [p.TARGET_INDEX]].reshape(-1, 1))[0, 0]
    assert last_seen == pytest.approx(train[p.TARGET].iloc[-1], abs=1e-3)


def test_scaler_ignores_later_periods(df):
    train = p.period(df, "train")
    altered = df.copy()
    altered.loc[altered["Date"] >= "2024", p.TARGET] = 99
    a, _ = p.fit_scalers(train)
    b, _ = p.fit_scalers(p.period(altered, "train"))
    assert np.array_equal(a.data_max_, b.data_max_)


def test_each_experiment_changes_one_setting():
    keys = ("window", "units", "layers", "dropout")
    base = {e["family"]: e for e in p.EXPERIMENTS if e["factor"] == "Baseline"}
    for e in p.EXPERIMENTS:
        changed = sum(e[k] != base[e["family"]][k] for k in keys)
        assert changed == (0 if e["factor"] == "Baseline" else 1)


def test_calendar_gaps_are_rejected(tmp_path):
    p.synthetic_weather().drop(index=100).to_csv(tmp_path / "gap.csv", index=False)
    with pytest.raises(ValueError, match="gaps"):
        p.load_weather(tmp_path / "gap.csv")


def test_climatology_follows_the_season(df):
    dates = pd.Series(pd.to_datetime(["2024-01-15", "2024-07-15"]))
    c = p.climatology(p.period(df, "development"), dates)
    assert c.shape == (2, 7) and c[0].mean() > c[1].mean() + 10

"""Train the ten configurations, pick one on validation, score it once on test.

    python evaluate.py                       # full run, needs data/canberra_daily.csv
    python evaluate.py --synthetic --epochs 2  # quick smoke run on made-up data
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import pipeline as p

ROOT = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "canberra_daily.csv"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import tensorflow as tf

    out = Path(args.out) if args.out else ROOT / ("reports_smoke" if args.synthetic else "reports")
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        path = out / "synthetic.csv"
        p.synthetic_weather().to_csv(path, index=False)
    else:
        path = Path(args.data)
        if not path.exists():
            raise SystemExit(f"{path} not found. See data/README.md for how to obtain it.")
    df = p.load_weather(path)
    parts = {name: p.period(df, name) for name in p.SPLITS}

    # --- choose a configuration using validation data only
    fx, fy = p.fit_scalers(parts["train"])
    rows, histories = [], {}
    for cfg in p.EXPERIMENTS:
        x_tr, y_tr, _ = p.make_windows(parts["train"], None, cfg["window"], fx)
        x_va, y_va, _ = p.make_windows(parts["validation"], parts["train"], cfg["window"], fx)
        settings = {k: cfg[k] for k in ("family", "window", "units", "layers", "dropout")}
        model = p.build_model(**settings)
        stop = tf.keras.callbacks.EarlyStopping("val_loss", patience=25, restore_best_weights=True)
        began = time.time()
        hist = model.fit(x_tr, fy.transform(y_tr.reshape(-1, 1)).reshape(y_tr.shape),
                         validation_data=(x_va, fy.transform(y_va.reshape(-1, 1)).reshape(y_va.shape)),
                         epochs=args.epochs, batch_size=32, shuffle=False, callbacks=[stop], verbose=0)
        pred = fy.inverse_transform(model.predict(x_va, verbose=0).reshape(-1, 1)).reshape(y_va.shape)
        s = p.score(y_va, pred)
        base = p.score(y_va, p.persistence(x_va, fy))["MAE"]
        rows.append({**cfg, "parameters": model.count_params(),
                     "epochs_run": len(hist.history["loss"]),
                     "best_epoch": int(np.argmin(hist.history["val_loss"])) + 1,
                     "val_MAE": s["MAE"], "val_RMSE": s["RMSE"], "val_R2": s["R2"],
                     "day1_MAE": float(np.abs(y_va[:, 0] - pred[:, 0]).mean()),
                     "day7_MAE": float(np.abs(y_va[:, 6] - pred[:, 6]).mean()),
                     "skill_vs_persistence_pct": 100 * (1 - s["MAE"] / base),
                     "seconds": round(time.time() - began, 1)})
        histories[cfg["id"]] = {k: [round(v, 6) for v in vals] for k, vals in hist.history.items()}
        print(f"{cfg['id']} {cfg['family']:4s} {cfg['factor']:14s} val MAE {s['MAE']:.3f} "
              f"epochs {rows[-1]['epochs_run']} ({rows[-1]['seconds']}s)", flush=True)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "validation_experiments.csv", index=False)
    chosen = p.select_configuration(table)
    cfg = next(c for c in p.EXPERIMENTS if c["id"] == chosen)
    epochs = int(table.set_index("id").loc[chosen, "best_epoch"])

    # --- refit on the whole development period, fixed epochs, then score test once
    gx, gy = p.fit_scalers(parts["development"])
    x_dev, y_dev, _ = p.make_windows(parts["development"], None, cfg["window"], gx)
    x_te, y_te, dates = p.make_windows(parts["test"], parts["development"], cfg["window"], gx)
    model = p.build_model(**{k: cfg[k] for k in ("family", "window", "units", "layers", "dropout")})
    model.fit(x_dev, gy.transform(y_dev.reshape(-1, 1)).reshape(y_dev.shape),
              epochs=epochs, batch_size=32, shuffle=False, verbose=0)
    forecasts = {
        "Persistence": p.persistence(x_te, gy),
        "Climatology": p.climatology(parts["development"], dates),
        "Ridge regression": p.ridge_forecast(x_dev, y_dev, x_te),
        f"{cfg['family']} ({chosen})": gy.inverse_transform(
            model.predict(x_te, verbose=0).reshape(-1, 1)).reshape(y_te.shape),
    }
    pd.DataFrame([{"model": n, **p.score(y_te, f)} for n, f in forecasts.items()]).round(4).to_csv(
        out / "test_metrics.csv", index=False)
    pd.DataFrame([{"day_ahead": h + 1, **{n: float(np.abs(f[:, h] - y_te[:, h]).mean())
                                          for n, f in forecasts.items()}}
                  for h in range(p.HORIZON)]).round(4).to_csv(out / "test_mae_by_day.csv", index=False)
    pred = list(forecasts.values())[-1]

    hot = []
    for label, f in forecasts.items():
        for h in (0, 2, 6):
            was, flag = y_te[:, h] >= 35, f[:, h] >= 35
            hot.append({"model": label, "day_ahead": h + 1, "hot_days": int(was.sum()),
                        "flagged": int(flag.sum()), "correct": int((was & flag).sum()),
                        "mean_error_on_hot_days": round(float((f[was, h] - y_te[was, h]).mean()), 2)
                        if was.any() else None})
    pd.DataFrame(hot).to_csv(out / "heat_day_detection.csv", index=False)

    bands = pd.cut(y_te[:, 0], [-np.inf, 15, 20, 25, 30, np.inf],
                   labels=["<15", "15-20", "20-25", "25-30", ">30"])
    pd.DataFrame({"band": bands, "error": pred[:, 0] - y_te[:, 0]}).groupby("band", observed=True)["error"].agg(
        days="size", mean_error="mean", MAE=lambda e: e.abs().mean()).round(2).to_csv(
        out / "day1_error_by_band.csv")

    lo, hi = p.block_bootstrap_mae(y_te, pred)
    summary = {
        "data": "synthetic" if args.synthetic else "Canberra daily weather, 2010-01-01 to 2026-07-31",
        "seed": p.SEED, "selected": {**cfg, "epochs": epochs},
        "test_forecast_origins": len(y_te), "test_MAE": round(p.score(y_te, pred)["MAE"], 4),
        "test_MAE_95pct_block_bootstrap": [round(lo, 3), round(hi, 3)],
        "forecast_sd_over_observed_sd": {f"day_{h + 1}": round(float(pred[:, h].std() / y_te[:, h].std()), 3)
                                         for h in (0, 6)},
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "training_history.json").write_text(json.dumps(histories[chosen]) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

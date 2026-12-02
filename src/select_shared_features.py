"""Select shared inputs using expanding folds wholly inside Train."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import forecasting as fc


ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "weather": ["Temperature", "Relative Humidity", "Precipitation", "Clouds", "Pressure", "Wind Speed"],
    "pollutants": ["PM10", "NO2", "SO2", "O3"],
    "calendar": ["IsHoliday", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "lag": [f"PM25_lag_{h}" for h in (1, 2, 3, 6, 8, 12, 24, 36, 48, 72, 96, 120, 144, 168)],
    "rolling": [f"PM25_roll_{stat}_{h}" for h in (6, 12, 24, 72) for stat in ("mean", "std")],
    "extremes": [f"PM25_roll_{stat}_{h}" for h in (6, 24) for stat in ("max", "min")],
    "change": ["PM25_diff_1", "PM25_diff_24"],
    "same_hour": ["PM25_same_hour_mean_3d", "PM25_same_hour_mean_7d",
                  "PM25_same_hour_std_7d", "PM25_same_hour_max_7d"],
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check both networks on small samples")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    start, end = fc.load_splits(ROOT)["Train"]
    frame = pd.read_csv(ROOT / "data/processed/feature_data.csv", parse_dates=["Local Time"])
    frame = frame.set_index("Local Time").sort_index().loc[start:end]
    if not frame.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Expected an uninterrupted hourly index")
    names = ["PM25"] + sum(GROUPS.values(), [])
    raw = frame[names].to_numpy(dtype="float32")
    horizons = np.array(fc.HORIZONS)
    windows = [12, 24, 48]
    positions = np.arange(max(windows)-1, len(raw)-max(horizons))
    complete = pd.Series(np.isfinite(raw).all(axis=1)).rolling(max(windows)).sum()
    positions = positions[(complete.to_numpy()[positions] == max(windows))
                          & np.isfinite(raw[positions[:, None]+horizons, 0]).all(axis=1)]
    edges = np.linspace(len(raw)//2, len(raw), 4, dtype=int)
    cache = {}
    records = []

    def evaluate(features, window):
        key = tuple(sorted(features)), window
        if key in cache:
            return cache[key]
        cols = [names.index(name) for name in features]
        fold_scores = []
        for fold, (left, right) in enumerate(zip(edges, edges[1:]), 1):
            train = positions[positions + max(horizons) < left]
            valid = positions[(positions >= left) & (positions + max(horizons) < right)]
            if args.smoke:
                train, valid = train[-64:], valid[:16]
            x = raw[:, cols]
            mu, sd = np.nanmean(x[:left], axis=0), np.nanstd(x[:left], axis=0)
            scaled = (x-mu) / np.maximum(sd, 1e-6)
            offsets = np.arange(1-window, 1)
            targets = raw[train[:, None]+horizons, 0]
            ym, ys = targets.mean(axis=0), targets.std(axis=0).clip(1e-6)
            scores = []
            for kind, builder in fc.BUILDERS.items():
                fc.tf.keras.backend.clear_session()
                fc.set_seed(42)
                model = builder(window, len(cols))
                model.fit(scaled[train[:, None]+offsets], (targets-ym)/ys,
                          epochs=1 if args.smoke else args.epochs, batch_size=256, verbose=0)
                pred = model.predict(scaled[valid[:, None]+offsets], verbose=0)
                mae = np.abs((pred*ys+ym).clip(0) - raw[valid[:, None]+horizons, 0]).mean(axis=0)
                scores.append(mae.mean())
                records.append(dict(features="|".join(features), window=window, fold=fold,
                                    model=kind, **{f"mae_{h}h": float(m) for h,m in zip(horizons,mae)}))
            fold_scores.append(np.mean(scores))
            if args.smoke:
                break
        print(f"{len(features)} features | {window}h | MAE {np.mean(fold_scores):.3f}", flush=True)
        cache[key] = np.array(fold_scores)
        return cache[key]

    selected = ["PM25"]
    if args.smoke:
        evaluate(selected, 12)
        print(pd.DataFrame(records).to_string(index=False))
        return
    remaining = dict(GROUPS)

    def best_window(features):
        return min(windows, key=lambda w: evaluate(features, w).mean())

    window = best_window(selected)
    score = evaluate(selected, window)
    while remaining:
        candidates = []
        for group, extra in remaining.items():
            features = selected + extra
            w = best_window(features)
            candidates.append((evaluate(features,w).mean(), group, w))
        improved = [(m,g,w) for m,g,w in candidates if m < score.mean() and
                    (evaluate(selected+remaining[g], w) < score).sum() >= 2]
        if not improved:
            break
        _, group, window = min(improved)
        selected += remaining.pop(group)
        score = evaluate(selected, window)
    for name in selected[1:].copy():
        features = [f for f in selected if f != name]
        w = best_window(features)
        trial = evaluate(features, w)
        if trial.mean() <= score.mean() and (trial <= score).sum() >= 2:
            selected, window, score = features, w, trial
    out = ROOT / "results/feature_selection"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "experiments.csv", index=False)
    config = dict(selected_features=selected, input_window=window, horizons=fc.HORIZONS,
                  cv_mae=float(score.mean()), epochs=args.epochs, seed=42)
    (out / "feature_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(config)


if __name__ == "__main__":
    main()

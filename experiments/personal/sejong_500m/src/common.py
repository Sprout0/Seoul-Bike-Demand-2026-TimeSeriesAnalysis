"""예측 실험에서 함께 쓰는 기간, 자료, 지표, 실행 함수.

Prophet은 다른 환경에서 실행하므로 이 파일은 numpy와 pandas만 사용한다.
기준은 PROTOCOL.md에 적었다.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA, RESULTS = BASE / "data", BASE / "results"
H = S = 7
START = pd.Timestamp("2025-03-01")
TRAIN_END = pd.Timestamp("2026-04-30")
END = {"select": pd.Timestamp("2026-05-31"), "test": pd.Timestamp("2026-06-28")}
ORIGINS = {
    "tune": pd.date_range("2026-03-02", periods=8, freq="7D"),
    "valid": pd.date_range("2026-05-04", periods=4, freq="7D"),
    "test": pd.date_range("2026-06-01", periods=4, freq="7D"),
}
for _o in ORIGINS.values():
    assert (_o.dayofweek == 0).all()
SELECTION = RESULTS / "selection.json"


def check_stage(stage: str) -> None:
    assert stage in END, "stage는 select 또는 test여야 합니다."
    if stage == "test" and not SELECTION.exists():
        raise SystemExit("results/selection.json이 없습니다. 5월까지의 선택을 먼저 저장해야 합니다.")


def load(stage: str) -> pd.DataFrame:
    """y, city_rest, holiday(평일 공휴일)를 읽는다. select 단계에서는 6월 자료를 읽지 않는다."""
    check_stage(stage)
    t = pd.read_csv(DATA / f"model_daily_to_{END[stage]:%Y%m%d}.csv", parse_dates=["date"]).set_index("date")
    t.index = pd.DatetimeIndex(t.index, freq="D")
    assert t.index[0] == START and t.index[-1] == END[stage] and t.notna().all().all()
    return t.astype(float)


def split(t: pd.DataFrame, origin: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """예측 시작 전날까지의 자료와, 예측할 7일의 공휴일 정보(이용량 제외)를 나눈다."""
    hist = t.loc[: origin - pd.Timedelta(days=1)].copy()
    future = t.loc[origin: origin + pd.Timedelta(days=H - 1), ["holiday"]].copy()
    assert len(future) == H and hist.index[-1] < future.index[0]
    return hist, future


def mase_scale(t: pd.DataFrame) -> float:
    y = t.loc[START:TRAIN_END, "y"]
    return float(y.diff(S).abs().dropna().mean())


def weekday_dummies(index: pd.DatetimeIndex, drop_first: bool = True) -> np.ndarray:
    d = np.eye(7)[index.dayofweek]
    return d[:, 1:] if drop_first else d


def run_one(name, fn, config, t, origin):
    """한 번 예측한다. 실패하면 오류를 기록하고 예측값은 비워 둔다."""
    hist, future = split(t, origin)
    started = time.perf_counter()
    error = ""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yhat = np.asarray(fn(hist, future, **config), float)
            if yhat.shape != (H,) or not np.isfinite(yhat).all():
                raise ValueError(f"잘못된 예측값: {yhat}")
            yhat = np.clip(yhat, 0, None)
        except Exception as e:  # 다른 모델의 값으로 바꾸지 않고 실패로 남긴다
            error, yhat = f"{type(e).__name__}: {e}"[:300], np.full(H, np.nan)
    kinds = sorted({w.category.__name__ for w in caught})
    return pd.DataFrame({
        "model": name, "config": json.dumps(config, ensure_ascii=False), "origin": origin, "date": future.index,
        "h": np.arange(1, H + 1), "yhat": yhat, "error": error, "warnings": ", ".join(kinds),
        "seconds": time.perf_counter() - started})


def execute(tasks, n_jobs=7):
    """tasks: (이름, 함수, 설정, 자료, 시작일) 목록. joblib이 있으면 나눠서 실행한다."""
    try:
        from joblib import Parallel, delayed
    except ImportError:
        return pd.concat([run_one(*a) for a in tasks], ignore_index=True)
    out = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(run_one)(*a) for a in tasks)
    return pd.concat(out, ignore_index=True)


def score(pred: pd.DataFrame, t: pd.DataFrame, by) -> pd.DataFrame:
    p = pred.assign(y=pred["date"].map(t["y"]))
    assert p["y"].notna().all()
    e = p["yhat"] - p["y"]
    p = p.assign(ae=e.abs(), se=e**2)
    g = p.groupby(by, sort=False)
    out = pd.DataFrame({"n": g["yhat"].count(), "n_all": g.size(), "MAE": g["ae"].mean(), "RMSE": np.sqrt(g["se"].mean())})
    out["MASE"] = out["MAE"] / mase_scale(t)
    return out


def run_models(part: str, models: dict, stage: str, n_jobs: int = 7) -> None:
    """models: {이름: {"group", "fn", "grid"}}. 설정을 고르고(tune) 5월을 예측하거나, 고른 설정으로 6월을 예측한다."""
    RESULTS.mkdir(exist_ok=True)
    t = load(stage)
    if stage == "test":
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))["configs"]
        missing = set(models) - set(selection)
        assert not missing, f"선택 파일에 없는 모델: {missing}"
        tasks = [(m, v["fn"], selection[m], t, o) for m, v in models.items() for o in ORIGINS["test"]]
        pred = execute(tasks, n_jobs)
        pred.to_csv(RESULTS / f"pred_test_{part}.csv", index=False, encoding="utf-8-sig")
        print(part, "test", len(pred), "행, 실패", int((pred["error"] != "").sum() / H))
        return

    tune = execute([(m, v["fn"], c, t, o) for m, v in models.items() for c in v["grid"] for o in ORIGINS["tune"]], n_jobs)
    table = score(tune, t, ["model", "config"]).reset_index()
    table["group"] = table["model"].map({m: v["group"] for m, v in models.items()})
    table["complete"] = table["n"] == len(ORIGINS["tune"]) * H
    table["chosen"] = False
    for m in models:
        c = table[(table["model"] == m) & table["complete"]]
        if len(c):  # idxmin은 같은 값이면 먼저 나온 설정을 고른다
            table.loc[c["MASE"].idxmin(), "chosen"] = True
    table.to_csv(RESULTS / f"tuning_{part}.csv", index=False, encoding="utf-8-sig")
    best = table[table["chosen"]].set_index("model")["config"]
    tasks = [(m, v["fn"], json.loads(best[m]), t, o) for m, v in models.items() if m in best.index for o in ORIGINS["valid"]]
    valid = execute(tasks, n_jobs)
    chosen_tune = tune.merge(table.loc[table["chosen"], ["model", "config"]], on=["model", "config"])
    pd.concat([chosen_tune.assign(stage="tune"), valid.assign(stage="valid")]).to_csv(
        RESULTS / f"pred_select_{part}.csv", index=False, encoding="utf-8-sig")
    failed = pd.concat([tune, valid]).query("error != ''")
    print(part, "select: 설정", len(table), "개, 고른 모델", len(best), "개, 실패", len(failed) // H)
    if len(failed):
        print(failed.groupby(["model", "config"])["error"].first().to_string())


def stage_from_args() -> str:
    stage = sys.argv[1] if len(sys.argv) > 1 else "select"
    check_stage(stage)
    return stage

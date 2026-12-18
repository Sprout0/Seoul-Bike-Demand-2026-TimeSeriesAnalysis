"""간단한 예측 실험의 Prophet 부분. Prophet이 설치된 timeseries 환경에서 실행한다.

Prophet은 새 관측값만 반영할 수 없어, 날마다 최근 8주 자료로 다시 학습한 뒤 24시간을 예측한다.
하루 주기는 쉬는 날(주말·공휴일)과 평일을 따로 두고, 일주일 주기도 사용한다. 8주 자료라 연간 주기는 넣지 않는다.
"""
import logging
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# conda 환경을 활성화하지 않고 실행해도 Prophet이 tbb.dll을 찾게 한다. 이 프로세스에만 적용된다.
os.environ["PATH"] = str(Path(sys.prefix) / "Library" / "bin") + os.pathsep + os.environ["PATH"]

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "forecast_pilot"
TRAIN_HOURS = 56 * 24


def predict_day(t: pd.DataFrame, start: int) -> np.ndarray:
    """start는 예측하는 날의 0시 위치다. 그 전의 8주만 학습에 사용한다."""
    from prophet import Prophet
    m = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=False, uncertainty_samples=0)
    m.add_seasonality("daily_off", period=1, fourier_order=6, condition_name="is_off")
    m.add_seasonality("daily_work", period=1, fourier_order=6, condition_name="is_work")
    m.fit(t.iloc[start - TRAIN_HOURS: start])
    future = t.iloc[start: start + 24].drop(columns="y")
    return np.clip(np.expm1(m.predict(future)["yhat"].to_numpy()), 0, None)


def job(args):
    dong, t, starts = args
    warnings.filterwarnings("ignore")
    for name in ("cmdstanpy", "prophet"):
        logging.getLogger(name).setLevel(logging.ERROR)
    begin = time.time()
    p = np.array([predict_day(t, s) for s in starts])
    assert np.isfinite(p).all()
    return dong, p, time.time() - begin


def table(x: pd.DataFrame, dong: str) -> pd.DataFrame:
    return pd.DataFrame({"ds": x.index, "y": np.log1p(x[dong].to_numpy(float)),
                         "is_off": x["off"].to_numpy() == 1, "is_work": x["off"].to_numpy() == 0})


def main(workers: int = 6):
    x = pd.read_csv(OUT / "prophet_input.csv", index_col=0, parse_dates=True)
    dongs = [c for c in x.columns if c != "off"]
    starts = list(range(TRAIN_HOURS, len(x), 24))
    assert len(starts) == 31 and x.index[starts[0]] == pd.Timestamp("2026-05-01")
    preds, info = [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, (dong, p, sec) in enumerate(ex.map(job, [(c, table(x, c), starts) for c in dongs]), 1):
            preds.append(pd.DataFrame({"time": x.index[TRAIN_HOURS:], "dong_cd": dong, "pred": p.ravel(), "model": "Prophet"}))
            info.append({"dong_cd": dong, "model": "Prophet", "seconds": sec, "converged": True})
            print(f"{i}/{len(dongs)}", flush=True)
    pd.concat(preds).to_csv(OUT / "pred_prophet.csv", index=False)
    pd.DataFrame(info).to_csv(OUT / "info_prophet.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["time"]:  # 실행 시간만 잰다 (학습 기간 안에서 하루만 예측하며 정확도는 계산하지 않음)
        x = pd.read_csv(OUT / "timing_input.csv", index_col=0, parse_dates=True)
        print("Prophet 하루 예측:", round(job((x.columns[0], table(x, x.columns[0]), [TRAIN_HOURS]))[2], 1), "초")
    else:
        main()

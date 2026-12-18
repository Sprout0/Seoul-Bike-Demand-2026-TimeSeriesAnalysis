"""Prophet. 실습에서 사용한 timeseries 환경에서 실행한다.

python src/run_prophet.py select / test
"""
import importlib.util
import logging
import os
import sys
import tempfile
from itertools import product
from pathlib import Path

# 실습 자료와 같은 Windows용 DLL 경로와 임시 폴더 설정
if os.name == "nt":
    package_dir = Path(importlib.util.find_spec("prophet").origin).parent
    tbb_dirs = [package_dir / "stan_model", *(package_dir / "stan_model").glob("cmdstan-*/stan/lib/stan_math/lib/tbb"),
                Path(sys.prefix) / "Library" / "bin"]  # conda 환경을 활성화하면 PATH에 들어가는 폴더
    tbb_dir = next((p for p in tbb_dirs if (p / "tbb.dll").is_file()), None)
    if tbb_dir is not None:
        os.environ["PATH"] = str(tbb_dir) + ";" + os.environ.get("PATH", "")
        os.environ["STAN_TBB"] = str(tbb_dir)
    stan_tmp = Path(sys.prefix) / "tmp"
    if not stan_tmp.is_dir():
        stan_tmp = Path(tempfile.gettempdir())
    os.environ["TEMP"] = os.environ["TMP"] = str(stan_tmp)
    tempfile.tempdir = str(stan_tmp)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from prophet import Prophet  # noqa: E402

from common import run_models, stage_from_args  # noqa: E402

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)


def prophet_model(hist, future, changepoint_prior_scale, seasonality_mode, holiday=False):
    """연간 주기는 자료가 짧아 넣지 않는다. 공휴일은 평일 공휴일만 같은 종류로 넣는다."""
    holidays = None
    if holiday:
        flags = pd.concat([hist["holiday"], future["holiday"]])
        holidays = pd.DataFrame({"holiday": "weekday_holiday", "ds": flags.index[flags == 1]})
    model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False, holidays=holidays,
                    changepoint_prior_scale=changepoint_prior_scale, seasonality_mode=seasonality_mode,
                    uncertainty_samples=0)
    model.fit(pd.DataFrame({"ds": hist.index, "y": hist["y"].to_numpy()}), seed=42)
    return np.asarray(model.predict(pd.DataFrame({"ds": future.index}))["yhat"])


GRID = [{"changepoint_prior_scale": c, "seasonality_mode": m} for c, m in product([0.01, 0.05, 0.3], ["additive", "multiplicative"])]
MODELS = {"Prophet": {"group": "심화 통계", "fn": prophet_model, "grid": GRID},
          "Prophet + 공휴일": {"group": "심화 통계", "fn": prophet_model, "grid": [{**g, "holiday": True} for g in GRID]}}

if __name__ == "__main__":
    run_models("prophet", MODELS, stage_from_args())

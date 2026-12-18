"""기준 모델, 회귀, 지수평활, ARIMA, VAR, NNAR, 배깅, 머신러닝. 기본 환경(base)에서 실행한다.

python src/run_statistical_ml.py select   (설정 선택과 5월 예측)
python src/run_statistical_ml.py test     (6월 예측, selection.json 필요)
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL

from common import H, RESULTS, S, TRAIN_END, load, run_models, stage_from_args, weekday_dummies


# ---------------------------------------------------------------- 기준 모델
def mean_model(hist, future):
    return np.full(H, hist["y"].mean())


def naive(hist, future):
    return np.full(H, hist["y"].iloc[-1])


def drift(hist, future):
    y = hist["y"].to_numpy()
    return y[-1] + (y[-1] - y[0]) / (len(y) - 1) * np.arange(1, H + 1)


def seasonal_naive(hist, future):
    return hist["y"].to_numpy()[-S:]


# ---------------------------------------------------------------- 추세 + 요일 회귀
def trend_regression(hist, future, trend):
    n = len(hist)
    time_all = np.arange(n + H) / 100
    cols = [np.ones(n + H), time_all] + ([time_all**2] if trend == "quadratic" else [])
    x = np.column_stack(cols + [weekday_dummies(hist.index.append(future.index))])
    y = hist["y"].to_numpy()
    target = np.log(y) if trend == "exponential" else y
    beta = np.linalg.lstsq(x[:n], target, rcond=None)[0]
    out = x[n:] @ beta
    return np.exp(out) if trend == "exponential" else out


# ---------------------------------------------------------------- 지수평활
def exp_smoothing(hist, future, trend=None, damped=False, seasonal=None):
    fit = ExponentialSmoothing(hist["y"], trend=trend, damped_trend=damped, seasonal=seasonal,
                               seasonal_periods=S if seasonal else None, initialization_method="estimated").fit()
    return fit.forecast(H).to_numpy()


def ets_model(hist, future, error, trend, damped, seasonal):
    fit = ETSModel(hist["y"], error=error, trend=trend, damped_trend=damped, seasonal=seasonal,
                   seasonal_periods=S).fit(disp=False)
    return fit.forecast(H).to_numpy()


def bagged_ets(hist, future, trend, damped, n_boot=30, block=14):
    y = hist["y"]
    stl = STL(y, period=S, seasonal=53).fit()
    base, resid = (stl.trend + stl.seasonal).to_numpy(), stl.resid.to_numpy()
    n = len(y)
    rng = np.random.default_rng(int(hist.index[-1].strftime("%Y%m%d")))
    preds = []
    for b in range(n_boot):
        if b == 0:
            series = y.to_numpy()  # 첫 번째는 원래 시계열
        else:
            starts = rng.integers(0, n - block + 1, n // block + 2)
            boot = np.concatenate([resid[s: s + block] for s in starts])
            offset = rng.integers(0, block)
            series = base + boot[offset: offset + n]
        preds.append(exp_smoothing(pd.DataFrame({"y": series}, index=hist.index), future, trend, damped, "add"))
    return np.mean(preds, axis=0)


# ---------------------------------------------------------------- ARIMA
def arima(hist, future, order, seasonal=(0, 0, 0), weekday=False, holiday=False):
    def exog(t):
        parts = ([weekday_dummies(t.index)] if weekday else []) + ([t[["holiday"]].to_numpy()] if holiday else [])
        return np.column_stack(parts) if parts else None

    seasonal_order = (*seasonal, S) if any(seasonal) else (0, 0, 0, 0)
    fit = ARIMA(hist["y"].to_numpy(), exog=exog(hist), order=tuple(order), seasonal_order=seasonal_order).fit(
        method_kwargs={"maxiter": 300})
    if not fit.mle_retvals.get("converged", True):
        warnings.warn("ARIMA가 수렴하지 않음")
    return fit.forecast(H, exog=exog(future))


def weekday_arima_order():
    """요일 변수 + ARIMA(p,1,q)의 차수를 2025.03~2026.04의 AIC로 정한다."""
    y = load("select").loc[:TRAIN_END, "y"]
    x = weekday_dummies(y.index)
    rows = []
    for p, q in product(range(3), range(3)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(y.to_numpy(), exog=x, order=(p, 1, q)).fit(method_kwargs={"maxiter": 300})
        rows.append({"p": p, "d": 1, "q": q, "AIC": fit.aic, "BIC": fit.bic, "converged": fit.mle_retvals.get("converged")})
    table = pd.DataFrame(rows).sort_values("AIC")
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "weekday_arima_order.csv", index=False, encoding="utf-8-sig")
    best = table[table["converged"]].iloc[0]
    return [int(best.p), 1, int(best.q)]


# ---------------------------------------------------------------- VAR, NNAR
def var_model(hist, future, p):
    levels = hist[["y", "city_rest"]]
    w = levels.diff(S).dropna()
    scale = w.std()
    z = (w / scale).to_numpy()
    fit = VAR(z).fit(p, trend="c")
    ahead = fit.forecast(z[-p:], H)[:, 0] * scale["y"]
    return hist["y"].to_numpy()[-S:] + ahead


def nnar(hist, future, p, P, repeats=20):
    lags = sorted(set(range(1, p + 1)) | {S * k for k in range(1, P + 1)})
    size = max(1, round((p + P + 1) / 2))
    y = hist["y"].to_numpy()
    mu, sd = y.mean(), y.std()
    z = (y - mu) / sd
    m = max(lags)
    x = np.column_stack([z[m - k: len(z) - k] for k in lags])
    paths = []
    for r in range(repeats):
        net = MLPRegressor((size,), activation="logistic", solver="lbfgs", alpha=0.01, max_iter=2000, random_state=r).fit(x, z[m:])
        path = list(z)
        for _ in range(H):
            path.append(net.predict(np.array([[path[-k] for k in lags]]))[0])
        paths.append(path[-H:])
    return np.mean(paths, axis=0) * sd + mu


# ---------------------------------------------------------------- 머신러닝
LOOKBACK = 28


def ml_table(hist, future):
    """예측 시작일마다 7일을 각각 예측하는 표를 만든다. 목표값과 과거 값에서 최근 7일 평균을 뺀다."""
    y = hist["y"].to_numpy()
    n = len(y)
    idx = hist.index.append(future.index)
    hol = np.concatenate([hist["holiday"].to_numpy(), future["holiday"].to_numpy()])
    dow = weekday_dummies(idx, drop_first=False)

    def row(i, h):
        level = y[i - 7: i].mean()
        j = i + h
        past = [y[j - k] - level for k in (7, 14, 21, 28)]
        return [y[i - 1] - level, *past, y[i - 28: i].mean() - level, level, y[i - 7: i].std(), y[i - 28: i].std(),
                h + 1, hol[j], hol[j - 7], *dow[j]], level

    x, target = [], []
    for i in range(LOOKBACK, n):
        for h in range(min(H, n - i)):  # 예측 시작 전에 관측된 값만 학습에 쓴다
            r, level = row(i, h)
            x.append(r)
            target.append(y[i + h] - level)
    ahead = [row(n, h) for h in range(H)]
    return np.array(x), np.array(target), np.array([r for r, _ in ahead]), ahead[0][1]


def ml_model(hist, future, kind, **params):
    x, target, x_new, level = ml_table(hist, future)
    makers = {
        "ols": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(**params)),
        "lasso": lambda: make_pipeline(StandardScaler(), Lasso(max_iter=20000, **params)),
        "tree": lambda: DecisionTreeRegressor(min_samples_leaf=30, random_state=42, **params),
        "forest": lambda: RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=1, **params),
        "gbdt": lambda: HistGradientBoostingRegressor(learning_rate=0.05, min_samples_leaf=40, l2_regularization=1.0,
                                                      early_stopping=False, random_state=42, **params),
    }
    return makers[kind]().fit(x, target).predict(x_new) + level


def grid(**kw):
    return [dict(zip(kw, v)) for v in product(*kw.values())]


def build_models():
    wd_order = weekday_arima_order()
    m = {}

    def add(name, group, fn, configs=({},)):
        m[name] = {"group": group, "fn": fn, "grid": list(configs)}

    add("평균", "기준", mean_model)
    add("Naive", "기준", naive)
    add("Naive + 추세", "기준", drift)
    add("Seasonal Naive", "기준", seasonal_naive)
    for name, trend in (("선형 추세 + 요일", "linear"), ("이차 추세 + 요일", "quadratic"), ("지수 추세 + 요일", "exponential")):
        add(name, "추세 회귀", trend_regression, [{"trend": trend}])
    add("SES", "지수평활", exp_smoothing)
    add("Holt", "지수평활", exp_smoothing, [{"trend": "add"}])
    add("감쇠 Holt", "지수평활", exp_smoothing, [{"trend": "add", "damped": True}])
    add("Holt-Winters 가법", "지수평활", exp_smoothing, [{"trend": "add", "seasonal": "add"}])
    add("Holt-Winters 승법", "지수평활", exp_smoothing, [{"trend": "add", "seasonal": "mul"}])
    add("감쇠 Holt-Winters", "지수평활", exp_smoothing, [{"trend": "add", "damped": True, "seasonal": s} for s in ("add", "mul")])
    add("ETS", "지수평활", ets_model, [{"error": e, "trend": t, "damped": dm, "seasonal": s}
                                    for e in ("add", "mul") for t, dm in ((None, False), ("add", True)) for s in ("add", "mul")])
    add("AR", "ARIMA", arima, [{"order": [p, 0, 0]} for p in (1, 7, 14)])
    add("MA", "ARIMA", arima, [{"order": [0, 0, q]} for q in (1, 2, 7)])
    add("ARIMA", "ARIMA", arima, [{"order": o} for o in ([0, 1, 1], [1, 1, 1], [2, 1, 1], [1, 1, 2])])
    for o, s in (([1, 0, 0], [0, 1, 1]), ([0, 0, 1], [0, 1, 1]), ([1, 0, 1], [0, 1, 1]), ([1, 0, 0], [1, 1, 1])):
        label = f"SARIMA({','.join(map(str, o))})({','.join(map(str, s))})7"
        add(label, "ARIMA", arima, [{"order": o, "seasonal": s}])
    add("요일 + ARIMA", "ARIMA", arima, [{"order": wd_order, "weekday": True}])
    add("SARIMA(1,0,0)(0,1,1)7 + 공휴일", "ARIMA", arima, [{"order": [1, 0, 0], "seasonal": [0, 1, 1], "holiday": True}])
    add("요일 + ARIMA + 공휴일", "ARIMA", arima, [{"order": wd_order, "weekday": True, "holiday": True}])
    add("VAR", "심화 통계", var_model, grid(p=[1, 2, 7]))
    add("NNAR", "심화 통계", nnar, grid(p=[1, 7], P=[1, 2]))
    add("배깅 지수평활", "심화 통계", bagged_ets, [{"trend": None, "damped": False}, {"trend": "add", "damped": True}])
    add("선형 회귀", "머신러닝", ml_model, [{"kind": "ols"}])
    add("Ridge", "머신러닝", ml_model, grid(kind=["ridge"], alpha=[1, 10, 100, 1000]))
    add("Lasso", "머신러닝", ml_model, grid(kind=["lasso"], alpha=[0.5, 2, 5, 10, 20]))
    add("의사결정나무", "머신러닝", ml_model, grid(kind=["tree"], max_depth=[2, 3, 4, 5]))
    add("랜덤 포레스트", "머신러닝", ml_model, grid(kind=["forest"], min_samples_leaf=[10, 30], max_features=[0.3, 0.6]))
    add("GBDT", "머신러닝", ml_model, grid(kind=["gbdt"], max_leaf_nodes=[4, 8], max_iter=[100, 300]))
    return m


if __name__ == "__main__":
    stage = stage_from_args()
    if stage == "test":  # 차수를 다시 고르지 않고, 저장한 설정으로 예측한다
        order = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))["configs"]["요일 + ARIMA"]["order"]
        weekday_arima_order = lambda: order  # noqa: E731
    run_models("statistical_ml", build_models(), stage)

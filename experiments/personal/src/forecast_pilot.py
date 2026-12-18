"""간단한 예측 실험(07번 노트북)에 쓰는 코드.

매일 0시에 그날 24시간을 예측하며 2026년 5월(검증)만 평가한다. 6월(테스트) 자료는 읽은 뒤 바로 잘라 내고 쓰지 않는다.
모델 설정은 결과를 보기 전에 정했고 조정하지 않았다.

project 폴더에서 차례로 실행한다 (Prophet만 timeseries 환경 사용).
    python src/forecast_pilot.py sample    # 예측할 동 뽑기, Prophet 입력 파일 만들기
    python src/forecast_pilot.py stat      # Seasonal Naive, ETS, ARIMA, SARIMA
    <timeseries 환경의 python> src/forecast_pilot_prophet.py
    python src/forecast_pilot.py ml        # Lasso, HGB
    python src/forecast_pilot.py lstm      # LSTM
"""
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if len(sys.argv) > 1 and sys.argv[1] == "stat":  # 동마다 나눠 실행하므로 프로세스 하나가 스레드 하나만 쓰게 한다
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ddareungi as d

OUT = d.PROCESSED / "forecast_pilot"
SEED = 42
VALID_START, VALID_END = pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-31")
DAYS = pd.date_range(VALID_START, VALID_END)
STAT_DAYS = 56  # 통계 모델과 Prophet은 최근 8주를 사용한다
CLUSTERS = ["아침 집중형", "저녁 집중형", "주말·야간형"]
N_RANDOM = 10  # 무작위 그룹을 만드는 횟수
LSTM_SEEDS = [0, 1, 2]


# ---------------------------------------------------------------- 자료
def load_panel() -> pd.DataFrame:
    """동별 시간당 대여 건수. 6월(테스트)은 잘라 낸다."""
    y = pd.read_parquet(d.PROCESSED / "dong_hourly.parquet").loc[: VALID_END + pd.Timedelta(hours=23)]
    assert y.index.max() == VALID_END + pd.Timedelta(hours=23)
    return y


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """미리 알 수 있는 달력 정보. off는 주말이나 공휴일이면 1이다."""
    hol = pd.DatetimeIndex(pd.read_csv(d.PROCESSED / "holidays_kr.csv", parse_dates=["date"])["date"])
    holiday = index.normalize().isin(hol)
    return pd.DataFrame({"hour": index.hour, "dow": index.dayofweek, "holiday": holiday.astype(int),
                         "off": (holiday | (index.dayofweek >= 5)).astype(int)}, index=index)


def mase_scale(y: pd.DataFrame) -> pd.Series:
    """전체 학습 기간에서 1주 전 값으로 예측했을 때의 평균 절대 오차 (두 값이 모두 있을 때만)."""
    train = y.loc[: d.TRAIN_END + pd.Timedelta(hours=23)]
    return (train - train.shift(168)).abs().mean()


def draw(t: pd.DataFrame, counts: tuple, rng) -> pd.DataFrame:
    """이용량 순서로 셋으로 나눈 뒤(적음·중간·많음) 정한 수만큼 무작위로 뽑는다."""
    t = t.sort_values(["daily_mean", "dong_cd"]).reset_index(drop=True)
    t["volume"] = pd.cut(np.arange(len(t)), 3, labels=["적음", "중간", "많음"]).astype(str)
    return pd.concat([t[t["volume"] == v].sample(n, random_state=int(rng.integers(1 << 31)))
                      for v, n in zip(["적음", "중간", "많음"], counts)])


def make_samples() -> pd.DataFrame:
    """군집마다 10개(3·4·3), 군집과 관계없이 전체에서 30개(9·12·9)를 따로 뽑는다."""
    t = pd.read_csv(d.PROCESSED / "dong_clusters.csv", dtype={"dong_cd": str})
    rng = np.random.default_rng(SEED)
    parts = [draw(t[t["cluster"] == c], (3, 4, 3), rng).assign(sample="군집별") for c in CLUSTERS]
    parts.append(draw(t, (9, 12, 9), rng).assign(sample="전체"))
    out = pd.concat(parts)[["sample", "dong_cd", "gu", "dong", "cluster", "volume", "daily_mean", "n_stations"]]
    assert not out.duplicated(["sample", "dong_cd"]).any()
    return out.reset_index(drop=True)


def load_samples() -> pd.DataFrame:
    return pd.read_csv(OUT / "samples.csv", dtype={"dong_cd": str})


def to_long(pred: np.ndarray, dong: str, **cols) -> pd.DataFrame:
    """(날짜, 24시간) 예측값을 긴 표로 바꾼다."""
    index = pd.date_range(VALID_START, periods=pred.size, freq="h")
    return pd.DataFrame({"time": index, "dong_cd": dong, "pred": pred.ravel(), **cols})


# ---------------------------------------------------------------- 동마다 학습하는 통계 모델
def sarima_exog(cal: pd.DataFrame) -> np.ndarray:
    """쉬는 날에는 시간대별 패턴이 달라지므로 off와 off×시각(푸리에 3쌍)을 넣는다."""
    w = 2 * np.pi * cal["hour"].to_numpy() / 24
    off = cal["off"].to_numpy(float)
    return np.column_stack([off] + [off * f(k * w) for k in (1, 2, 3) for f in (np.sin, np.cos)])


def fit_ets(z: np.ndarray, n_train: int) -> np.ndarray:
    """ETS(A,N,A), 168시간 주기. 평활 계수는 학습 기간에서만 정하고, 그 뒤에는 새 관측값으로 수준과 계절성만 갱신한다."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    m = 168
    res = ETSModel(pd.Series(z[:n_train]), error="add", seasonal="add", seasonal_periods=m,
                   initialization_method="heuristic").fit(disp=False)
    alpha, gamma = res.smoothing_level, res.smoothing_seasonal
    level = float(res.initial_level)
    season = list(np.asarray(res.initial_seasonal))  # 오래된 값부터 (s[-m], ..., s[-1])
    fitted, out = [], []
    for t, value in enumerate(z):
        if t >= n_train and (t - n_train) % 24 == 0:
            out.append([level + season[t + h - m] for h in range(24)])
        error = value - level - season[t]
        fitted.append(value - error)
        level += alpha * error
        season.append(season[t] + gamma * error)
    assert np.allclose(fitted[:n_train], res.fittedvalues, atol=1e-6), "ETS 갱신식이 statsmodels와 다릅니다."
    return np.array(out)


def fit_sarimax(z, n_train, order, seasonal=(0, 0, 0, 0), exog=None, trend=None):
    """계수는 학습 기간에서만 정하고, 새로 관측된 값은 다음 날 예측에만 반영한다. (예측값, 수렴 여부)를 돌려준다."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    ex = lambda a, b: None if exog is None else exog[a:b]
    res = SARIMAX(z[:n_train], exog=ex(0, n_train), order=order, seasonal_order=seasonal, trend=trend,
                  concentrate_scale=True).fit(disp=False, maxiter=100)
    converged = bool(res.mle_retvals["converged"])
    out = []
    for t in range(n_train, len(z), 24):
        out.append(res.forecast(24, exog=ex(t, t + 24)))
        res = res.append(z[t: t + 24], exog=ex(t, t + 24), refit=False)
    return np.array(out), converged


def stat_job(args):
    """동 하나를 학습하고 예측한다. y는 최근 8주와 예측할 기간의 대여 건수다."""
    dong, y, exog, n_train = args
    warnings.filterwarnings("ignore")
    z = np.log1p(y)
    jobs = {"ETS": lambda: (fit_ets(z, n_train), True),
            "ARIMA": lambda: fit_sarimax(z, n_train, (2, 0, 2), trend="c"),
            "SARIMA": lambda: fit_sarimax(z, n_train, (1, 0, 1), (0, 1, 1, 24), exog)}
    preds = {"Seasonal Naive": np.array([y[t - 168: t - 144] for t in range(n_train, len(y), 24)])}
    info = []
    for name, job in jobs.items():
        start = time.time()
        p, converged = job()
        assert np.isfinite(p).all(), (dong, name)
        preds[name] = np.clip(np.expm1(p), 0, None)
        info.append({"dong_cd": dong, "model": name, "seconds": time.time() - start, "converged": converged})
    return dong, preds, info


def stat_args(y: pd.DataFrame, dongs, start: pd.Timestamp, n_days: int) -> list:
    window = y.loc[start - pd.Timedelta(days=STAT_DAYS): start + pd.Timedelta(days=n_days) - pd.Timedelta(hours=1)]
    exog = sarima_exog(calendar(window.index))
    assert len(window) == (STAT_DAYS + n_days) * 24 and not window[list(dongs)].isna().any().any()
    return [(c, window[c].to_numpy(float), exog, STAT_DAYS * 24) for c in dongs]


def run_stat(workers: int = 6):
    y, dongs = load_panel(), sorted(load_samples()["dong_cd"].unique())
    preds, info = [], []
    with ProcessPoolExecutor(workers) as ex:
        for i, (dong, p, rows) in enumerate(ex.map(stat_job, stat_args(y, dongs, VALID_START, len(DAYS))), 1):
            preds += [to_long(v, dong, model=name) for name, v in p.items()]
            info += rows
            print(f"{i}/{len(dongs)}", flush=True)
    pd.concat(preds).to_parquet(OUT / "pred_stat.parquet", index=False)
    pd.DataFrame(info).to_csv(OUT / "info_stat.csv", index=False)


# ---------------------------------------------------------------- 여러 동을 함께 학습하는 모델
def scaled(y: pd.DataFrame):
    """log1p 값을 동마다 학습 기간의 평균과 표준편차로 맞춘다."""
    z = np.log1p(y)
    train = z.loc[: d.TRAIN_END + pd.Timedelta(hours=23)]
    mean, std = train.mean(), train.std()
    return (z - mean) / std, mean, std


def ml_table(z: pd.DataFrame, dongs) -> pd.DataFrame:
    """24·48·168·336시간 전 값, 그날 0시 전 7일 평균, 달력 정보. 모두 예측하는 날의 0시 전에 알 수 있다."""
    cal = calendar(z.index)
    parts = []
    for c in dongs:
        s = z[c]
        t = pd.DataFrame({f"lag{k}": s.shift(k) for k in (24, 48, 168, 336)})
        week = s.rolling(168, min_periods=168).mean().shift(1)  # 바로 앞 시각까지의 7일 평균
        t["mean7d"] = week.where(week.index.hour == 0).groupby(week.index.normalize()).transform("first")
        parts.append(t.assign(y=s, dong_cd=c).join(cal))
    return pd.concat(parts).dropna().rename_axis("time").reset_index()


NUM = ["lag24", "lag48", "lag168", "lag336", "mean7d"]


def fit_predict_ml(model: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    if model == "HGB":
        from sklearn.ensemble import HistGradientBoostingRegressor
        cols = NUM + ["hour", "dow", "holiday", "off"]
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, early_stopping=False,
                                          categorical_features=["hour", "dow"], random_state=SEED)
        return m.fit(train[cols], train["y"]).predict(test[cols])
    from sklearn.linear_model import Lasso

    def design(t):
        slot = (t["off"] * 24 + t["hour"]).to_numpy()  # 쉬는 날 여부×시각
        return np.column_stack([t[NUM + ["holiday"]].to_numpy(float), np.eye(48)[slot], np.eye(7)[t["dow"].to_numpy()]])

    return Lasso(alpha=0.001, max_iter=5000).fit(design(train), train["y"]).predict(design(test))


def groupings(samples: pd.DataFrame):
    """(학습 방식, 반복 번호, 함께 학습할 동 묶음들)을 차례로 만든다."""
    own = samples[samples["sample"] == "군집별"]
    yield "군집별", 0, [own.loc[own["cluster"] == c, "dong_cd"].tolist() for c in CLUSTERS]
    yield "통합", 0, [own["dong_cd"].tolist()]
    yield "전체 표본", 0, [samples.loc[samples["sample"] == "전체", "dong_cd"].tolist()]
    rng = np.random.default_rng(SEED)
    for r in range(N_RANDOM):
        yield "무작위", r, [list(g) for g in np.array_split(rng.permutation(own["dong_cd"].to_numpy()), 3)]


def run_ml():
    y, samples = load_panel(), load_samples()
    z, mean, std = scaled(y)
    table = ml_table(z, sorted(samples["dong_cd"].unique()))
    is_train = table["time"] < VALID_START
    train, test = table[is_train], table[~is_train]
    preds, info = [], []
    for scheme, rep, groups in groupings(samples):
        for model in ("Lasso", "HGB"):
            start = time.time()
            for g in groups:
                te = test[test["dong_cd"].isin(g)]
                assert len(te) == len(g) * len(DAYS) * 24
                p = fit_predict_ml(model, train[train["dong_cd"].isin(g)], te)
                p = np.clip(np.expm1(p * te["dong_cd"].map(std) + te["dong_cd"].map(mean)), 0, None)
                preds.append(te[["time", "dong_cd"]].assign(pred=p.to_numpy(), model=model, scheme=scheme, rep=rep))
            info.append({"model": model, "scheme": scheme, "rep": rep, "seconds": time.time() - start})
            print(info[-1], flush=True)
    pd.concat(preds).to_parquet(OUT / "pred_ml.parquet", index=False)
    pd.DataFrame(info).to_csv(OUT / "info_ml.csv", index=False)


def lstm_data(z: pd.DataFrame, dongs, days: pd.DatetimeIndex):
    """날짜마다 최근 168시간, 예측할 24시간의 달력 정보, 정답을 만든다. 결측이 있으면 뺀다."""
    cal = calendar(z.index)
    w = 2 * np.pi * cal["hour"].to_numpy() / 24
    c = np.column_stack([np.sin(w), np.cos(w), cal["off"], cal["holiday"], np.eye(7)[cal["dow"]]]).astype("float32")
    pos = z.index.get_indexer(days)
    past, future, target, key = [], [], [], []
    for dong in dongs:
        v = z[dong].to_numpy("float32")
        for day, p in zip(days, pos):
            if p >= 168 and np.isfinite(v[p - 168: p + 24]).all():
                past.append(v[p - 168: p, None]); future.append(c[p: p + 24].ravel()); target.append(v[p: p + 24])
                key.append((dong, day))
    return np.array(past), np.array(future), np.array(target), key


def fit_predict_lstm(train, test, seed: int, epochs: int = 20) -> np.ndarray:
    import torch
    from torch import nn
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self, n_future):
            super().__init__()
            self.lstm = nn.LSTM(1, 64, batch_first=True)
            self.head = nn.Sequential(nn.Linear(64 + n_future, 128), nn.ReLU(), nn.Linear(128, 24))

        def forward(self, past, future):
            return self.head(torch.cat([self.lstm(past)[1][0][-1], future], dim=1))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    past, future, target = (torch.tensor(a, device=device) for a in train[:3])
    net = Net(future.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(past), generator=gen).split(128):
            idx = idx.to(device)
            opt.zero_grad()
            nn.functional.mse_loss(net(past[idx], future[idx]), target[idx]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(*(torch.tensor(a, device=device) for a in test[:2])).cpu().numpy()


def run_lstm():
    y, samples = load_panel(), load_samples()
    z, mean, std = scaled(y)
    train_days = pd.date_range(d.START, d.TRAIN_END)
    preds, info = [], []
    for scheme, _, groups in groupings(samples):
        if scheme == "무작위":  # 오래 걸려서 무작위 그룹은 Lasso와 HGB만 비교한다
            continue
        for seed in LSTM_SEEDS:
            start = time.time()
            for g in groups:
                train, test = lstm_data(z, g, train_days), lstm_data(z, g, DAYS)
                assert len(test[3]) == len(g) * len(DAYS)
                p = fit_predict_lstm(train, test, seed)
                for dong in g:
                    rows = [i for i, (c, _) in enumerate(test[3]) if c == dong]
                    v = np.clip(np.expm1(p[rows] * std[dong] + mean[dong]), 0, None)
                    preds.append(to_long(v, dong, model="LSTM", scheme=scheme, rep=seed))
            info.append({"model": "LSTM", "scheme": scheme, "rep": seed, "seconds": time.time() - start})
            print(info[-1], flush=True)
    pd.concat(preds).to_parquet(OUT / "pred_lstm.parquet", index=False)
    pd.DataFrame(info).to_csv(OUT / "info_lstm.csv", index=False)


def run_sample():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = make_samples()
    samples.to_csv(OUT / "samples.csv", index=False, encoding="utf-8-sig")
    dongs = sorted(samples["dong_cd"].unique())
    window = load_panel().loc[VALID_START - pd.Timedelta(days=STAT_DAYS):, dongs]
    window.join(calendar(window.index)[["off"]]).to_csv(OUT / "prophet_input.csv")
    print(samples.groupby(["sample", "cluster", "volume"]).size().unstack(), f"\n예측할 동: {len(dongs)}개")


if __name__ == "__main__":
    {"sample": run_sample, "stat": run_stat, "ml": run_ml, "lstm": run_lstm}[sys.argv[1]]()

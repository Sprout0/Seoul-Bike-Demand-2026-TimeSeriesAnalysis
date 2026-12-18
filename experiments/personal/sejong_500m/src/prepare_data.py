"""예측에 쓸 일별 자료를 만든다. 기본 환경(base)에서 실행한다.

python src/prepare_data.py select  -> 2026-05-31까지
python src/prepare_data.py test    -> 2026-06-28까지 (selection.json을 저장한 뒤에만 실행 가능)
"""
import sys

import numpy as np
import pandas as pd

from common import BASE, DATA, END, START, stage_from_args

sys.path.insert(0, str(BASE.parent / "src"))
import ddareungi as d  # noqa: E402

stage = stage_from_args()
end = END[stage]
ids = set(pd.read_csv(DATA / "stations.csv")["station"])
assert len(ids) == 11
hourly = d.load_station_hourly()
hourly = hourly[hourly["date"].between(START, end)]
dates = pd.date_range(START, end, freq="D")
near = hourly[hourly["station"].isin(ids)].groupby("date")["rentals"].sum().reindex(dates)
city = hourly.groupby("date")["rentals"].sum().reindex(dates)
assert near.notna().all() and city.notna().all() and (near > 0).all()

# 01번 노트북에서 만든 4월까지의 자료와 같은지 확인한다
old = pd.read_csv(DATA / "daily_rentals.csv", parse_dates=["date"]).set_index("date")["rentals"]
assert np.allclose(near.loc[old.index], old)

holidays = pd.DatetimeIndex(pd.read_csv(d.PROCESSED / "holidays_kr.csv", parse_dates=["date"])["date"])
out = pd.DataFrame({"y": near, "city_rest": city - near,
                    "holiday": (dates.isin(holidays) & (dates.dayofweek < 5)).astype(int)}, index=dates)
out.rename_axis("date").to_csv(DATA / f"model_daily_to_{end:%Y%m%d}.csv", encoding="utf-8-sig")
print(stage, f"{dates[0]:%Y-%m-%d}~{dates[-1]:%Y-%m-%d}", len(out), "일, 평일 공휴일", int(out["holiday"].sum()), "일")

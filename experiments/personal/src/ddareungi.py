"""따릉이 개인 실험에서 함께 쓰는 함수 (전처리, 행정동 연결, 군집화 입력값)."""
from __future__ import annotations

import re
import struct
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw"
PROCESSED = PROJECT / "data" / "processed"
FIGURES = PROJECT / "outputs" / "figures"

# 분석 기간 (설계안 3.2~3.3)
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2026-06-30")
TRAIN_END = pd.Timestamp("2026-04-30")
CLUSTER_START, CLUSTER_END = pd.Timestamp("2025-05-01"), pd.Timestamp("2026-04-30")
GAP_START, GAP_END = pd.Timestamp("2025-02-17"), pd.Timestamp("2025-02-28")  # 시간대별 자료가 빠진 기간


# ---------------------------------------------------------------- 1. 집계
def _aggregate_month(path: str) -> dict:
    """월별 CSV 하나를 대여소·시간별 이용건수로 집계해 parquet으로 저장한다."""
    path = Path(path)
    month = path.stem.split("_")[-1]
    out_dir = PROCESSED / "station_hourly"
    cols = ["대여일자", "대여시간", "대여소번호", "대여소명", "이용건수"]
    parts, names, rows = [], [], 0
    reader = pd.read_csv(
        path, encoding="cp949", encoding_errors="replace", usecols=cols,
        dtype={"대여일자": "category", "대여시간": "int8", "대여소번호": "int32",
               "대여소명": "category", "이용건수": "int32"},
        chunksize=1_000_000,
    )
    for chunk in reader:
        rows += len(chunk)
        parts.append(chunk.groupby(["대여일자", "대여시간", "대여소번호"], observed=True)["이용건수"].sum())
        names.append(chunk[["대여소번호", "대여소명"]].drop_duplicates().astype({"대여소명": str}))
    # 범주형 날짜를 그대로 묶으면 기록이 없는 조합까지 0건으로 생기므로 날짜형으로 바꾼 뒤 묶는다.
    hourly = pd.concat([p.reset_index() for p in parts], ignore_index=True)
    hourly.columns = ["date", "hour", "station", "rentals"]
    hourly["date"] = pd.to_datetime(hourly["date"].astype(str))
    hourly = hourly.groupby(["date", "hour", "station"], as_index=False)["rentals"].sum()
    assert len(hourly) <= rows and (hourly["rentals"] > 0).all(), f"{month}: 기록이 없는 조합이 생겼습니다."
    hourly.to_parquet(out_dir / f"{month}.parquet", index=False)
    nm = pd.concat(names).drop_duplicates()
    nm.columns = ["station", "name"]
    nm.insert(0, "month", month)
    nm.to_parquet(out_dir / f"names_{month}.parquet", index=False)
    return {"month": month, "raw_rows": rows, "station_hours": len(hourly), "rentals": int(hourly["rentals"].sum())}


def aggregate_all(workers: int = 4) -> pd.DataFrame:
    """아직 집계하지 않은 달만 처리한다. 결과 요약은 CSV로 남긴다."""
    out_dir = PROCESSED / "station_hourly"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = PROCESSED / "aggregate_log.csv"
    done = pd.read_csv(log, dtype={"month": str}) if log.exists() else pd.DataFrame()
    finished = set(done["month"]) if len(done) else set()
    todo = [str(p) for p in sorted((RAW / "hourly_usage").glob("hourly_usage_*.csv"))
            if p.stem.split("_")[-1] not in finished]
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            done = pd.concat([done, pd.DataFrame(list(ex.map(_aggregate_month, todo)))], ignore_index=True)
        done = done.sort_values("month").reset_index(drop=True)
        done.to_csv(log, index=False)
    return done


def load_station_hourly() -> pd.DataFrame:
    files = sorted((PROCESSED / "station_hourly").glob("20*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_names() -> pd.DataFrame:
    files = sorted((PROCESSED / "station_hourly").glob("names_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_official_daily() -> pd.Series:
    """서울시 일별 대여 건수 (검증용)."""
    parts = []
    for p in sorted((RAW / "daily_rentals").glob("*.csv")):
        d = pd.read_csv(p, encoding="cp949", dtype=str).iloc[:, :2]
        d.columns = ["date", "rentals"]
        parts.append(d)
    d = pd.concat(parts)
    d["date"] = pd.to_datetime(d["date"])
    d["rentals"] = d["rentals"].str.replace(",", "").astype(int)
    return d.set_index("date")["rentals"].sort_index()


# ---------------------------------------------------------------- 2. 대여소와 행정동
# 이름은 다르지만 역명·기관명 변경이나 오타 수정이어서 같은 장소로 판단한 대여소 (직접 검토, 2026-11-29)
SAME_PLACE = {
    502: "뚝섬유원지역 → 자양(뚝섬한강공원)역", 770: "목동역 5번출구 (설명만 삭제)",
    843: "이태원관광특구 용산구청 방향 (표현 변경)", 850: "KCC용산웰츠타워 (오타 수정)",
    1183: "KC대학교 → 강서대학교", 1828: "한양수자인아파트 (동 이름 추가)", 1986: "태평양물산빌딩 → 태평양물산",
    2255: "양재시민의숲역 (부역명 삭제)", 2549: "403동 앞 (아파트 이름 변경)", 3109: "북한산더샾 106동 (글자 수정)",
    3559: "성동구민종합체육센터 (문자 표기 차이)", 3642: "LH강남힐스테이트 → 강남자곡힐스테이트",
    3703: "삼양입구 사거리/삼거리 (표기 차이)", 4014: "당고개역 → 불암산역 3번출구", 4600: "영등포우체국 (기관명 변경)",
    5315: "당고개역 → 불암산역", 5330: "구립수락노인종합복지관 (기관명 표기 차이)",
}


def name_key(name: str, station: int) -> str:
    """맨 앞의 대여소 번호와 공백·기호를 빼고 이름만 남긴다 (4.19민주묘지역의 '4.'은 지우지 않는다)."""
    m = re.match(r"^\s*0*(\d+)\s*\.\s*", str(name))
    if m and int(m.group(1)) == int(station):
        name = str(name)[m.end():]
    return re.sub(r"[^0-9A-Za-z가-힣]", "", str(name))


def check_names(info: pd.DataFrame) -> pd.DataFrame:
    """이용정보의 처음·마지막 이름과 대여소 정보의 이름을 비교한다."""
    n = load_names()
    n["key"] = [name_key(a, b) for a, b in zip(n["name"], n["station"])]
    n = n.sort_values("month")
    g = n.groupby("station")["key"]
    out = pd.DataFrame({"first_name": g.first(), "last_name": g.last(), "n_names": g.nunique()})
    out = out.join(info.set_index("station")["name"].rename("info_name"), how="inner")
    out["info_name"] = [name_key(a, s) for a, s in zip(out["info_name"], out.index)]
    out["name_same"] = (out["n_names"] == 1) & (out["last_name"] == out["info_name"])
    out["same_place"] = out["name_same"] | out.index.isin(list(SAME_PLACE))
    return out


def load_station_info(snapshot: str = "2606") -> pd.DataFrame:
    s = pd.read_excel(RAW / "station_info" / f"station_info_{snapshot}.xlsx", header=None, skiprows=5).iloc[:, :7]
    s.columns = ["station", "name", "gu", "address", "lat", "lon", "installed"]
    s = s.dropna(subset=["station"]).copy()
    s["station"] = s["station"].astype(int)
    s["installed"] = pd.to_datetime(s["installed"], errors="coerce")
    return s.reset_index(drop=True)


def to_epsg5179(lat, lon):
    """위도·경도(GRS80)를 Korea 2000 통합좌표계(EPSG:5179, m)로 바꾼다.

    횡메르카토르 투영식(Snyder 1987). WGS84와 Korea 2000의 차이는 1m 안팎이라 무시한다.
    """
    a, f = 6378137.0, 1 / 298.257222101
    k0, lat0, lon0, fe, fn = 0.9996, np.radians(38.0), np.radians(127.5), 1_000_000.0, 2_000_000.0
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))

    def meridian(p):
        return a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * p
                    - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * p)
                    + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * p)
                    - (35 * e2**3 / 3072) * np.sin(6 * p))

    n = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    t, c = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
    A = (lam - lon0) * np.cos(phi)
    x = fe + k0 * n * (A + (1 - t + c) * A**3 / 6 + (5 - 18 * t + t**2 + 72 * c - 58 * ep2) * A**5 / 120)
    y = fn + k0 * (meridian(phi) - meridian(lat0) + n * np.tan(phi) * (
        A**2 / 2 + (5 - t + 9 * c + 4 * c**2) * A**4 / 24
        + (61 - 58 * t + t**2 + 600 * c - 330 * ep2) * A**6 / 720))
    return x, y


def _read_dbf(buf: bytes) -> pd.DataFrame:
    n, header_len, rec_len = struct.unpack("<IHH", buf[4:12])
    fields, p = [], 32
    while buf[p] != 0x0D:
        fields.append((buf[p:p + 11].split(b"\0")[0].decode("latin1"), buf[p + 16]))
        p += 32
    rows = []
    for i in range(n):
        rec, o, row = buf[header_len + i * rec_len: header_len + (i + 1) * rec_len], 1, {}
        for name, length in fields:
            row[name] = rec[o:o + length].decode("utf-8", "replace").strip()
            o += length
        rows.append(row)
    return pd.DataFrame(rows)


def _read_polygons(buf: bytes, keep: set[int]) -> dict[int, list[np.ndarray]]:
    """SHP에서 필요한 레코드의 폴리곤 고리만 읽는다 (고리 하나 = (n, 2) 배열)."""
    out, pos, i = {}, 100, 0
    while pos < len(buf):
        content = struct.unpack(">i", buf[pos + 4:pos + 8])[0] * 2
        if i in keep:
            rec = buf[pos + 8: pos + 8 + content]
            kind = struct.unpack("<i", rec[:4])[0]
            assert kind in (5, 15, 25), f"폴리곤이 아닌 레코드: {kind}"
            n_parts, n_points = struct.unpack("<ii", rec[36:44])
            starts = list(struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts])) + [n_points]
            pts = np.frombuffer(rec, "<f8", count=2 * n_points, offset=44 + 4 * n_parts).reshape(-1, 2)
            out[i] = [pts[s:e] for s, e in zip(starts[:-1], starts[1:])]
        pos += 8 + content
        i += 1
    return out


def load_seoul_boundary(level: str = "dong") -> tuple[pd.DataFrame, list[list[np.ndarray]]]:
    """SGIS ZIP에서 서울의 행정동(dong) 또는 자치구(sigungu) 속성과 경계를 읽는다. 압축은 풀지 않는다."""
    zip_path = next((RAW / "admin_dong_boundary").glob("*.zip"))
    with zipfile.ZipFile(zip_path) as z:
        def read(ext):
            name = next(i.filename for i in z.infolist() if i.filename.endswith(f"bnd_{level}_00_2025_2Q.{ext}"))
            return z.read(name)
        attr = _read_dbf(read("dbf"))
        code = next(c for c in attr.columns if c.endswith("_CD"))
        seoul = attr.index[attr[code].str.startswith("11")]
        polys = _read_polygons(read("shp"), set(seoul))
    return attr.loc[seoul].reset_index(drop=True), [polys[i] for i in seoul]


def assign_polygon(x, y, polygons: list[list[np.ndarray]]) -> np.ndarray:
    """점마다 포함하는 폴리곤의 번호를 돌려준다. 없으면 -1. 구멍은 짝홀 규칙으로 처리한다."""
    pts = np.column_stack([x, y])
    result = np.full(len(pts), -1)
    for k, rings in enumerate(polygons):
        allp = np.vstack(rings)
        lo, hi = allp.min(0), allp.max(0)
        cand = np.where(((pts >= lo) & (pts <= hi)).all(1) & (result == -1))[0]
        if len(cand) == 0:
            continue
        inside = np.zeros(len(cand), bool)
        for ring in rings:
            inside ^= MplPath(ring).contains_points(pts[cand])
        result[cand[inside]] = k
    return result


def build_station_table(hourly: pd.DataFrame, max_zero_run: int = 14, min_daily: float = 1.0,
                        min_stations: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """대여소별 행정동과 사용 여부를 정한다. (대여소 표, 단계별로 남은 대여소 수)를 돌려준다.

    여러 시점의 대여소 정보를 비교해도 좌표가 거의 갱신되지 않아 이동 여부를 좌표로 확인할 수 없다.
    그래서 이용정보와 대여소 정보의 이름을 비교해 같은 장소인지 확인한다.
    """
    attr, polys = load_seoul_boundary("dong")
    gu_attr, _ = load_seoul_boundary("sigungu")
    gu_name = dict(zip(gu_attr["SIGUNGU_CD"], gu_attr["SIGUNGU_NM"]))
    info = load_station_info()
    info["x"], info["y"] = to_epsg5179(info["lat"], info["lon"])
    k = assign_polygon(info["x"], info["y"], polys)
    info["dong_cd"] = [attr["ADM_CD"][i] if i >= 0 else None for i in k]
    info["dong"] = [attr["ADM_NM"][i] if i >= 0 else None for i in k]
    names = check_names(info)[["first_name", "last_name", "info_name", "name_same", "same_place"]]
    info = info.set_index("station")

    # 운영 기간: 이용이 있었던 달의 수와, 이용이 없던 가장 긴 연속 일수 (빠진 12일은 세지 않음)
    daily = hourly.groupby(["station", "date"])["rentals"].sum()
    frame = daily.reset_index()
    months = frame["date"].dt.to_period("M").groupby(frame["station"]).nunique()
    days = pd.date_range(START, END)
    days = days[(days < GAP_START) | (days > GAP_END)]
    active = daily.unstack("date").reindex(columns=days).notna()

    def longest_zero_run(row):
        best = run = 0
        for v in row:
            run = 0 if v else run + 1
            best = max(best, run)
        return best

    zero_run = pd.Series([longest_zero_run(r) for r in active.to_numpy()], index=active.index)
    n_train = (days <= TRAIN_END).sum()
    train_mean = frame[frame["date"] <= TRAIN_END].groupby("station")["rentals"].sum() / n_train

    t = pd.DataFrame({"months": months, "max_zero_run": zero_run, "train_daily": train_mean})
    t = t.join(info[["name", "gu", "lat", "lon", "x", "y", "dong_cd", "dong"]]).join(names)
    t["gu_geo"] = t["dong_cd"].str[:5].map(gu_name)
    t["train_daily"] = t["train_daily"].fillna(0)

    total = t["train_daily"].sum()
    steps, keep = [], pd.Series(True, index=t.index)

    def step(label, cond):
        nonlocal keep
        keep = keep & cond
        steps.append({"단계": label, "대여소": int(keep.sum()), "행정동": int(t.loc[keep, "dong_cd"].nunique()),
                      "학습 기간 대여 건수 비율": t.loc[keep, "train_daily"].sum() / total})

    step("이용 기록이 있는 전체 대여소", keep)
    step("2026년 6월 정보가 있고 서울 행정동 안에 있음", t["dong_cd"].notna())
    step("30개월 모두 이용 기록이 있음", t["months"] == 30)
    step(f"이용이 없는 날이 {max_zero_run}일 넘게 이어지지 않음", t["max_zero_run"] <= max_zero_run)
    step("이름으로 같은 장소임을 확인함", t["same_place"].eq(True))
    step(f"학습 기간 하루 평균 {min_daily:g}건 이상", t["train_daily"] >= min_daily)
    n_in_dong = t[keep].groupby("dong_cd").size()
    step(f"대여소가 {min_stations}곳 이상인 행정동", t["dong_cd"].map(n_in_dong).fillna(0) >= min_stations)
    t["use"] = keep
    return t.reset_index(), pd.DataFrame(steps)


def build_unit_hourly(hourly: pd.DataFrame, unit: pd.Series) -> pd.DataFrame:
    """대여소를 단위(행정동 등)로 묶어 시간별 이용량 표(행=시각, 열=단위)를 만든다.

    서울 전체 기록이 있는 시간에 기록이 없으면 0, 자료가 빠진 2025.02.17~28은 결측으로 둔다.
    """
    h = hourly[hourly["station"].isin(unit.index)]
    key = h["station"].map(unit)
    ts = h["date"] + pd.to_timedelta(h["hour"], unit="h")
    wide = h["rentals"].groupby([ts.rename("time"), key.rename("unit")]).sum().unstack("unit")
    full = pd.date_range(START, END + pd.Timedelta(hours=23), freq="h", name="time")
    wide = wide.reindex(full).fillna(0)
    day = full.normalize()
    wide.loc[(day >= GAP_START) & (day <= GAP_END)] = np.nan
    return wide


# ---------------------------------------------------------------- 3. 시간대별 비율
def profile_features(hourly: pd.DataFrame, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    """시간별 이용량(행=시각, 열=지역)으로 49개 입력값을 만든다.

    평일 24개 비율 + 주말 24개 비율 + 주말/평일 하루 평균 이용량 비.
    평일과 겹친 공휴일은 어느 쪽에도 넣지 않는다. 이용량을 먼저 합한 뒤 비율을 계산한다.
    """
    idx = hourly.index
    day = idx.normalize()
    weekend = idx.dayofweek >= 5
    weekday = ~weekend & ~day.isin(holidays)
    blocks = {}
    for label, mask in (("wd", weekday), ("we", weekend)):
        total = hourly[mask].groupby(idx[mask].hour).sum()
        ratio = (total / total.sum()).T
        ratio.columns = [f"{label}_{h:02d}" for h in ratio.columns]
        blocks[label] = ratio
    per_day = {k: hourly[m].sum() / day[m].nunique() for k, m in (("wd", weekday), ("we", weekend))}
    out = pd.concat([blocks["wd"], blocks["we"]], axis=1)
    out["we_wd_ratio"] = per_day["we"] / per_day["wd"]
    return out


def block_scale(features: pd.DataFrame) -> np.ndarray:
    """평일 비율, 주말 비율, 주말/평일 비의 묶음별 전체 분산이 1이 되게 맞춘다."""
    cols = features.columns
    groups = [[c for c in cols if c.startswith("wd_")], [c for c in cols if c.startswith("we_") and c != "we_wd_ratio"],
              ["we_wd_ratio"]]
    parts = []
    for g in groups:
        v = features[g].to_numpy(float)
        v = v - v.mean(0)
        parts.append(v / np.sqrt(v.var(0).sum()))
    return np.hstack(parts)


# ---------------------------------------------------------------- 4. 시계열 분해
# 빠진 구간을 사이에 둔 두 연속 구간. 검증(2026.05)·테스트(2026.06) 기간은 쓰지 않는다.
SEGMENTS = {
    "main": (GAP_END + pd.Timedelta(days=1), TRAIN_END),   # 2025.03.01~2026.04.30
    "before_gap": (START, GAP_START - pd.Timedelta(days=1)),  # 2024.01.01~2025.02.16
}


# 주기를 추정할 때 쓰는 기간: (하루 주기에 쓰는 일수, 일주일 주기에 쓰는 주 수)
# MSTL 기본값(11일, 15주)에서는 며칠간의 비나 연휴가 주기에 섞여 더 긴 기간을 기본으로 쓴다.
WINDOWS = {"long": (91, 53), "default": (11, 15)}


def cut(data, segment: str):
    """연속 구간 하나를 잘라낸다."""
    s, e = SEGMENTS[segment]
    out = data.loc[s: e + pd.Timedelta(hours=23)]
    assert not out.isna().to_numpy().any(), "구간 안에 결측이 있습니다."
    return out


def mstl_parts(y: pd.Series, window: str = "long") -> pd.DataFrame:
    """하루(24시간)와 일주일(168시간) 주기로 MSTL 가법 분해를 한다."""
    from statsmodels.tsa.seasonal import MSTL

    r = MSTL(y, periods=(24, 168), windows=WINDOWS[window]).fit()
    return pd.DataFrame({"observed": y, "trend": r.trend, "daily": r.seasonal["seasonal_24"],
                         "weekly": r.seasonal["seasonal_168"], "resid": r.resid})


def strengths(p: pd.DataFrame) -> dict:
    """성분의 강도(0~1): 1 - Var(잔차) / Var(성분 + 잔차). 1에 가까울수록 그 성분이 뚜렷하다."""
    rv = p["resid"].var()
    out = {k: max(0.0, 1 - rv / (p[k] + p["resid"]).var()) for k in ("trend", "daily", "weekly")}
    out["resid_share"] = rv / p["observed"].var()
    return out


def _strength_job(args) -> dict:
    unit, segment, transform, window, values, index = args
    y = pd.Series(values, index=pd.DatetimeIndex(index, freq="h"))
    if transform == "log1p":
        y = np.log1p(y)
    return {"dong_cd": unit, "segment": segment, "transform": transform, "window": window,
            **strengths(mstl_parts(y, window))}


def dong_strengths(wide: pd.DataFrame, transforms=("raw", "log1p"), windows=("long", "default"),
                   workers: int = 6) -> pd.DataFrame:
    """모든 행정동을 따로 분해해 성분의 강도를 구한다."""
    jobs = []
    for segment in SEGMENTS:
        part = cut(wide, segment)
        for unit in part.columns:
            jobs += [(unit, segment, tr, w, part[unit].to_numpy(float), part.index)
                     for tr in transforms for w in windows]
    with ProcessPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(_strength_job, jobs, chunksize=8)))

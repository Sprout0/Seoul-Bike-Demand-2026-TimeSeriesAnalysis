# 서울시 따릉이 대여소별 시간당 대여 수요 예측

2026학년도 2학기 시계열분석 기말 팀 프로젝트 (4인). 대여소를 이용 시간대 패턴으로 나누고, 고전 시계열 모델(Naive~SARIMA)로 다음 날 24시간의 대여건수를 예측해 비교했다.

[최종 발표자료 (PDF)](presentation/3조_시계열분석_프로젝트.pdf)

## 핵심 결과

테스트 기간 2025.07–2026.06, 표본 대여소 120곳, 매일 0시에 다음 24시간 예측. 상대 MAE는 Seasonal Naive 168(지난주 같은 시각)을 1로 둔 값이며 낮을수록 정확하다.

| 모델 | MAE | RMSE | 상대 MAE |
| --- | ---: | ---: | ---: |
| SARIMA(1,0,0)(1,1,1)₂₄ | 1.318 | 1.898 | **0.906** |
| Holt-Winters (m=24) | 1.366 | 1.968 | 0.909 |
| Seasonal Naive 168 (기준) | 1.460 | 2.302 | 1.000 |
| Seasonal Naive 24 | 1.500 | 2.365 | 1.026 |
| Naive | 1.776 | 2.710 | 1.153 |
| ARIMA(2,0,3) | 1.855 | 2.364 | 1.218 |

![모델별 상대 MAE](results/figures/deck_result_models_observed.png)

- SARIMA와 Holt-Winters는 기준보다 약 9% 낮았고, 둘 사이의 전체 차이는 뚜렷하지 않았다.
- 검증에서는 두 군집 모두 전체 공통 설정과 같은 설정이 선택되어, **군집별 설정으로 얻은 개선은 없었다.**
- 두 모델은 24시간 주기만 반영해 주말에는 기준보다 낫지 않았고, SARIMA는 겨울에 과대 예측했다.
- 군집(아침 집중형 1,143곳, 저녁 집중형 795곳)은 분리도가 낮아(실루엣 0.218) 탐색적 구분으로만 사용했다.

## 역할

| 담당 | 내용 |
| --- | --- |
| 본인 | 발표의 본 예측 실험(대여소 단위 모델 비교와 평가, 발표 그림)과 [개인 실험](experiments/personal/README.md) |
| 팀원 | 데이터 수집·전처리, 탐색적 분석과 군집화, 발표 후반의 보조 실험 1~3 |

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [docs/forecasting.md](docs/forecasting.md) | 본 예측 실험의 설계, 결과, 재현 방법 |
| `scripts/`, `tests/` | 전처리·군집화·예측 코드와 테스트 |
| `results/` | 그림과 지표 |
| `data/` | 월별 시간 집계(서울 열린데이터광장 공공데이터 가공)와 [데이터 설명](data/metadata/README.md) |
| [docs/team_notes.md](docs/team_notes.md) | 프로젝트 진행 중의 팀 README (데이터, 군집화, 인수인계) |
| [experiments/personal/](experiments/personal/README.md) | 개인 실험: 행정동 단위 군집화, [세종대 주변 일별 예측](experiments/personal/sejong_500m/README.md). 팀 결과와 데이터·기준이 다르며 원자료는 포함하지 않음 |
| `presentation/` | 최종 발표자료 |

## 실행

Python 3.11 또는 3.12.

```sh
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   /  macOS·Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

예측 실험의 재현 명령은 [docs/forecasting.md](docs/forecasting.md)에 있다.

팀 원본 저장소: [Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis](https://github.com/Jun9u/Seoul-Bike-Demand-2026-TimeSeriesAnalysis)

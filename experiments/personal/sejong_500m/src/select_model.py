"""3~4월에 고른 설정과 5월 점수로 모델을 정하고 results/selection.json에 저장한다. 기본 환경(base)에서 실행한다.

한 번 저장한 선택은 덮어쓰지 않는다. 6월 예측은 이 파일이 있어야 실행된다.
"""
import hashlib
import json
from datetime import datetime

import pandas as pd

from common import BASE, H, ORIGINS, RESULTS, SELECTION, load, score

PARTS = ["statistical_ml", "prophet", "deep"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if SELECTION.exists():
    raise SystemExit("이미 저장한 선택이 있어 덮어쓰지 않습니다.")

t = load("select")
tuning = pd.concat([pd.read_csv(RESULTS / f"tuning_{p}.csv") for p in PARTS], ignore_index=True)
pred = pd.concat([pd.read_csv(RESULTS / f"pred_select_{p}.csv", parse_dates=["origin", "date"]) for p in PARTS], ignore_index=True)
chosen = tuning[tuning["chosen"]].set_index("model")
assert chosen.index.is_unique and chosen.index.nunique() == tuning["model"].nunique() == 45

valid = pred[pred["stage"] == "valid"]
may = score(valid, t, "model")
need = len(ORIGINS["valid"]) * H
complete = may["n"] == need
table = chosen[["group", "config", "MASE"]].rename(columns={"MASE": "tune_MASE"}).join(may.add_prefix("may_"))
table["complete"] = complete.reindex(table.index, fill_value=False)
ranked = table[table["complete"]].sort_values("may_MASE")
final = ranked.index[0]

diag = pd.read_csv(RESULTS / "sarima_diagnostics.csv").set_index("모델")
passed = diag.index[diag["진단 통과"]]
pool = ranked.index.intersection(passed) if len(passed) else ranked.index.intersection(diag.index)
representative = ranked.loc[pool, "may_MASE"].idxmin()

files = [BASE / "PROTOCOL.md", *sorted((BASE / "src").glob("*.py")), BASE / "data" / "model_daily_to_20260531.csv",
         *sorted(RESULTS.glob("tuning_*.csv")), *sorted(RESULTS.glob("pred_select_*.csv")), RESULTS / "sarima_diagnostics.csv"]
selection = {
    "saved_at": datetime.now().isoformat(timespec="seconds"),
    "final_model": final,
    "representative_sarima": representative,
    "diagnostics_passed": list(passed),
    "excluded_incomplete": list(table.index[~table["complete"]]),
    "configs": {m: json.loads(c) for m, c in chosen["config"].items()},
    "sha256": {str(p.relative_to(BASE)).replace("\\", "/"): sha(p) for p in files},
}
ranked.to_csv(RESULTS / "may_scores.csv", encoding="utf-8-sig")
SELECTION.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
print("저장:", selection["saved_at"], "| 최종 모델:", final, "| 대표 SARIMA:", representative, "| 제외:", selection["excluded_incomplete"])
print(ranked[["group", "tune_MASE", "may_MASE", "may_MAE", "may_RMSE"]].round(3).to_string())

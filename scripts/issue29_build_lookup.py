"""누수 없는 OOF residual 계층 lookup 표를 생성한다."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_SRC = Path.home() / "Downloads" / "LG_Aimers" / "work" / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))

from common_fe import add_fe  # noqa: E402


OUTPUT = PROJECT_ROOT / "outputs" / "issue29_lookup.json"
KEYS = [
    ["pitcher_id", "batter_hand", "game_type"],
    ["pitcher_id", "base_state", "game_type"],
    ["pitcher_team_id", "batter_hand", "game_type"],
    ["pitcher_hand", "batter_hand", "balls_before", "strikes_before", "game_type"],
    ["game_type", "balls_before", "strikes_before", "batter_hand"],
]


def key_of(row, columns):
    return "|".join("NA" if pd.isna(row[c]) else str(int(row[c])) for c in columns)


def main():
    frame = add_fe(pd.read_csv(PROJECT_ROOT / "data" / "train.csv", encoding="utf-8-sig"))
    oof = pd.read_csv(
        PROJECT_ROOT / "outputs" / "issue21_v11_baseline_oof.csv",
        usecols=["row_id", "baseline_probability"],
    )
    frame = frame.merge(oof, on="row_id", validate="one_to_one")
    frame["residual"] = frame["control_success"] - frame["baseline_probability"]
    global_mean = float(frame["residual"].mean())
    tables = []
    for columns in KEYS:
        grouped = frame.groupby(columns, dropna=False)["residual"].agg(["sum", "count"])
        values = {}
        for index, row in grouped.iterrows():
            if not isinstance(index, tuple):
                index = (index,)
            key = "|".join("NA" if pd.isna(value) else str(int(value)) for value in index)
            values[key] = [float(row["sum"]), int(row["count"])]
        tables.append({"columns": columns, "values": values})
    payload = {
        "global_mean": global_mean,
        "prior_strength": 100.0,
        "min_count": 100,
        "tables": tables,
        "training": "2023_and_2024_time_oof_only",
        "row_independent": True,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"saved {OUTPUT} bytes={OUTPUT.stat().st_size}")


if __name__ == "__main__":
    main()

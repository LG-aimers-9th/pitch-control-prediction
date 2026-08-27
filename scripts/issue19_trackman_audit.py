"""메인 투수 ID와 Trackman 투수 ID의 일정 지문 매칭 가능성 감사 스크립트."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


# 프로젝트 공통 모듈 검색 경로 등록
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import find_data_dir  # noqa: E402


# 2019~2024 시즌×월 투구 수 지문 설정
SEASONS = tuple(range(2019, 2025))
MONTHS = tuple(range(3, 12))
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "issue19_trackman_audit.json"
MAPPING_PATH = PROJECT_ROOT / "outputs" / "issue19_trackman_mapping_candidates.csv"


# 선수별 시즌×월 투구 수 지문과 주 손잡이 생성
def make_schedule_profile(frame, id_column, hand_column):
    """선수별 54차원 일정 지문과 최빈 손잡이를 반환한다."""
    counts = (
        frame.groupby([id_column, "season", "game_month"])
        .size()
        .rename("n")
        .reset_index()
    )
    profile = counts.pivot_table(
        index=id_column,
        columns=["season", "game_month"],
        values="n",
        fill_value=0,
    )
    full_columns = pd.MultiIndex.from_product([SEASONS, MONTHS])
    profile = profile.reindex(columns=full_columns, fill_value=0)
    hand = frame.groupby(id_column)[hand_column].agg(
        lambda values: values.dropna().mode().iloc[0]
        if not values.dropna().empty
        else "UNKNOWN"
    )
    return profile, hand


# 일정 지문의 코사인 유사도 행렬 생성
def make_similarity_matrix(main_profile, trackman_profile, main_hand, trackman_hand):
    """동일 손잡이 후보 사이의 일정 지문 코사인 유사도를 계산한다."""
    main_values = main_profile.to_numpy(dtype=float)
    trackman_values = trackman_profile.to_numpy(dtype=float)
    main_normalized = main_values / np.maximum(
        np.linalg.norm(main_values, axis=1, keepdims=True), 1e-12
    )
    trackman_normalized = trackman_values / np.maximum(
        np.linalg.norm(trackman_values, axis=1, keepdims=True), 1e-12
    )
    similarity = main_normalized @ trackman_normalized.T
    same_hand = (
        main_hand.reindex(main_profile.index).to_numpy()[:, None]
        == trackman_hand.reindex(trackman_profile.index).to_numpy()[None, :]
    )
    return np.where(same_hand, similarity, -1.0)


# 매칭과 독립 구종 배합 검증 실행
def main():
    """일정 지문 매칭 후 사용하지 않은 구종 배합의 일치도로 신뢰성을 판정한다."""
    data_dir = find_data_dir(PROJECT_ROOT)
    train = pd.read_csv(
        data_dir / "train.csv",
        encoding="utf-8-sig",
        usecols=[
            "season",
            "game_month",
            "pitcher_id",
            "pitcher_hand",
            "asof_pitcher_n",
            "asof_pitcher_fastball_rate",
            "asof_pitcher_breaking_rate",
        ],
    )
    trackman = pd.read_csv(
        data_dir / "trackman_history.csv",
        encoding="utf-8-sig",
        usecols=[
            "season",
            "game_month",
            "pitcher_trackman_id",
            "pitcher_hand",
            "pitch_type_group",
        ],
    )
    # 메인 코드 빈도와 Trackman 표기를 이용한 2=우투·1=좌투 대응
    train["hand"] = train["pitcher_hand"].map({2: "R", 1: "L"})
    trackman["hand"] = trackman["pitcher_hand"].map(
        {"Right": "R", "Left": "L", "R": "R", "L": "L"}
    )
    main_profile, main_hand = make_schedule_profile(train, "pitcher_id", "hand")
    trackman_profile, trackman_hand = make_schedule_profile(
        trackman, "pitcher_trackman_id", "hand"
    )
    similarity = make_similarity_matrix(
        main_profile, trackman_profile, main_hand, trackman_hand
    )

    # 최근접·상호 최근접과 1등·2등 격차 계산
    best_position = similarity.argmax(axis=1)
    best_similarity = similarity.max(axis=1)
    sorted_similarity = np.sort(similarity, axis=1)
    margin = best_similarity - sorted_similarity[:, -2]
    reverse_best = similarity.argmax(axis=0)
    mutual = np.array(
        [reverse_best[best_position[position]] == position for position in range(len(main_profile))]
    )

    # 동일 투수를 중복 배정하지 않는 헝가리안 전역 매칭
    main_positions, trackman_positions = linear_sum_assignment(-similarity)
    assigned_similarity = similarity[main_positions, trackman_positions]
    mapping = pd.DataFrame(
        {
            "pitcher_id": main_profile.index.to_numpy()[main_positions],
            "pitcher_trackman_id": trackman_profile.index.to_numpy()[trackman_positions],
            "schedule_similarity": assigned_similarity,
        }
    )
    position_by_main_id = {
        player_id: position for position, player_id in enumerate(main_profile.index)
    }
    mapping["nearest_margin"] = mapping["pitcher_id"].map(
        lambda player_id: margin[position_by_main_id[player_id]]
    )
    mapping["mutual_nearest"] = mapping["pitcher_id"].map(
        lambda player_id: bool(mutual[position_by_main_id[player_id]])
    )

    # 매칭에 사용하지 않은 구종 배합으로 독립 일치도 검증
    latest_index = train.groupby("pitcher_id")["asof_pitcher_n"].idxmax()
    main_mix = train.loc[latest_index].set_index("pitcher_id")[
        ["asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate"]
    ]
    trackman_mix = (
        trackman.groupby(["pitcher_trackman_id", "pitch_type_group"])
        .size()
        .unstack(fill_value=0)
    )
    trackman_mix = trackman_mix.div(trackman_mix.sum(axis=1), axis=0)
    for column in ("fastball", "breaking"):
        if column not in trackman_mix:
            trackman_mix[column] = 0.0
    mapping = mapping.join(main_mix, on="pitcher_id").join(
        trackman_mix[["fastball", "breaking"]], on="pitcher_trackman_id"
    )
    comparable = mapping.dropna(
        subset=[
            "asof_pitcher_fastball_rate",
            "asof_pitcher_breaking_rate",
            "fastball",
            "breaking",
        ]
    )
    high_confidence = comparable[
        (comparable["schedule_similarity"] >= 0.95)
        & (comparable["nearest_margin"] >= 0.05)
        & comparable["mutual_nearest"]
    ]

    # 독립 상관이 높고 고신뢰 매칭 수가 충분할 때만 다음 피처 단계 허용
    fastball_correlation = float(
        comparable["asof_pitcher_fastball_rate"].corr(comparable["fastball"])
    )
    breaking_correlation = float(
        comparable["asof_pitcher_breaking_rate"].corr(comparable["breaking"])
    )
    high_fastball_correlation = float(
        high_confidence["asof_pitcher_fastball_rate"].corr(high_confidence["fastball"])
    )
    verdict = (
        "ADOPT_HIGH_CONFIDENCE_ONLY"
        if len(high_confidence) >= 100 and high_fastball_correlation >= 0.85
        else "REJECT_UNRELIABLE_MAPPING"
    )
    result = {
        "main_pitchers": int(len(main_profile)),
        "trackman_pitchers": int(len(trackman_profile)),
        "median_best_similarity": float(np.median(best_similarity)),
        "similarity_over_0_95_rate": float(np.mean(best_similarity >= 0.95)),
        "median_nearest_margin": float(np.median(margin)),
        "margin_over_0_05_rate": float(np.mean(margin >= 0.05)),
        "mutual_nearest_rate": float(mutual.mean()),
        "assigned_similarity_median": float(np.median(assigned_similarity)),
        "comparable_pairs": int(len(comparable)),
        "high_confidence_pairs": int(len(high_confidence)),
        "fastball_correlation": fastball_correlation,
        "breaking_correlation": breaking_correlation,
        "high_confidence_fastball_correlation": high_fastball_correlation,
        "verdict": verdict,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    mapping.sort_values("schedule_similarity", ascending=False).to_csv(
        MAPPING_PATH, index=False, encoding="utf-8-sig"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

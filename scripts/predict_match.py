"""データを読み込み・モデルを学習し、1 試合の全予測を出力する CLI。

使い方:
    python scripts/predict_match.py --data "data/raw/*.csv" --home "Arsenal" --away "Chelsea"
    python scripts/predict_match.py --data "data/raw/*.csv" --list-teams
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_matches, list_seasons, teams  # noqa: E402
from src.model import PoissonRatingModel  # noqa: E402
from src import predictors  # noqa: E402


def build_models(df, xi: float):
    """得点・コーナー・カードの 3 モデルを学習して返す。"""
    goals = PoissonRatingModel("FTHG", "FTAG", dixon_coles=True, xi=xi).fit(df)
    corners = None
    cards = None
    if {"HC", "AC"}.issubset(df.columns) and df[["HC", "AC"]].notna().any().all():
        corners = PoissonRatingModel("HC", "AC", dixon_coles=False, xi=xi).fit(df)
    if {"HY", "AY"}.issubset(df.columns) and df[["HY", "AY"]].notna().any().all():
        # イエロー+レッドの合計をカード数として扱う簡易版。
        df = df.copy()
        df["HCARD"] = df["HY"].fillna(0) + df.get("HR", 0).fillna(0)
        df["ACARD"] = df["AY"].fillna(0) + df.get("AR", 0).fillna(0)
        cards = PoissonRatingModel("HCARD", "ACARD", dixon_coles=False, xi=xi).fit(df)
    return goals, corners, cards


def pct(d):
    """確率 dict を % 表記に整形。"""
    return {k: (pct(v) if isinstance(v, dict) else round(v * 100, 1)) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/*.csv", help="CSV glob パターン")
    ap.add_argument("--home")
    ap.add_argument("--away")
    ap.add_argument("--xi", type=float, default=0.0018, help="時間減衰率(1/日)")
    ap.add_argument("--list-teams", action="store_true")
    args = ap.parse_args()

    df = load_matches(args.data)
    print("== 読み込み ==", file=sys.stderr)
    print(list_seasons(df).to_string(), file=sys.stderr)
    print(f"総試合数: {len(df)}\n", file=sys.stderr)

    if args.list_teams:
        for t in teams(df):
            print(t)
        return

    if not args.home or not args.away:
        ap.error("--home と --away を指定してください（または --list-teams）")

    goals, corners, cards = build_models(df, args.xi)
    result = predictors.predict_all(
        args.home, args.away,
        goals_model=goals, corners_model=corners, cards_model=cards,
    )

    # 確率系を % に変換して表示。
    pretty = {
        "fixture": result["fixture"],
        "expected_goals": {k: round(v, 2) for k, v in result["expected_goals"].items()},
        "match_outcome (%)": pct(result["match_outcome"]),
        "btts (%)": pct(result["btts"]),
        "first_goal (%)": pct(result["first_goal"]),
        "total_goals_over_under (%)": pct(result["total_goals_over_under"]),
        "goal_distribution (%)": pct(result["goal_distribution"]),
        "correct_score_top5": [
            {"score": f"{x}-{y}", "prob_%": round(p * 100, 1)}
            for (x, y), p in result["correct_score_top5"]
        ],
    }
    if "corners" in result:
        pretty["corners"] = {
            "exp_total": round(result["corners"]["exp_total"], 1),
            "over_under (%)": pct(result["corners"]["over_under"]),
        }
    if "cards" in result:
        pretty["cards"] = {
            "exp_total": round(result["cards"]["exp_total"], 1),
            "over_under (%)": pct(result["cards"]["over_under"]),
        }

    print(json.dumps(pretty, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

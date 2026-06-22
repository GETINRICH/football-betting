"""ネットワーク不要のスモークテスト。合成データでパイプライン全体を検証する。

実行: python -m pytest tests/ -q   または   python tests/test_smoke.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.model import PoissonRatingModel
from src import predictors


def make_synthetic(n_teams=8, rounds=6, seed=0):
    """既知の攻撃/守備強度から合成リーグを生成する。"""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    true_att = {t: rng.normal(0, 0.4) for t in teams}
    true_def = {t: rng.normal(0, 0.4) for t in teams}
    home_adv, base = 0.25, np.log(1.3)
    rows = []
    date = pd.Timestamp("2024-08-01")
    for _ in range(rounds):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lh = np.exp(base + home_adv + true_att[h] + true_def[a])
                la = np.exp(base + true_att[a] + true_def[h])
                rows.append({
                    "Date": date, "HomeTeam": h, "AwayTeam": a,
                    "FTHG": rng.poisson(lh), "FTAG": rng.poisson(la),
                    "HC": rng.poisson(5 + lh), "AC": rng.poisson(4 + la),
                })
                date += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def test_pipeline():
    df = make_synthetic()
    goals = PoissonRatingModel("FTHG", "FTAG", dixon_coles=True, xi=0.001).fit(df)
    corners = PoissonRatingModel("HC", "AC").fit(df)

    res = predictors.predict_all("T0", "T1", goals_model=goals, corners_model=corners)

    # 1X2 は確率分布として正規化されている。
    mo = res["match_outcome"]
    assert abs(sum(mo.values()) - 1.0) < 1e-6
    assert all(0 <= v <= 1 for v in mo.values())

    # BTTS / 先制ゴールも正規化されている。
    assert abs(sum(res["btts"].values()) - 1.0) < 1e-6
    assert abs(sum(res["first_goal"].values()) - 1.0) < 1e-6

    # O/U は各ラインで over+under=1。
    for line, ou in res["total_goals_over_under"].items():
        assert abs(ou["over"] + ou["under"] - 1.0) < 1e-6

    # 各チーム得点分布の合計は 1。
    for dist in res["goal_distribution"].values():
        assert abs(sum(dist.values()) - 1.0) < 1e-6

    # コーナー予測が存在し期待値が正。
    assert res["corners"]["exp_total"] > 0
    print("OK: 全項目が正しく正規化されています。")


if __name__ == "__main__":
    test_pipeline()

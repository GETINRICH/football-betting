"""学習済みモデルから 7 つの予測確率を算出する関数群。

すべて「期待値 λ → 確率分布」への変換ロジックで、入力は λ（または学習済みモデル）。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson


# ----------------------------------------------------------------------
# 基本: スコア（2 チームのカウント）の同時確率行列
# ----------------------------------------------------------------------
def score_matrix(lh: float, la: float, max_goals: int = 12, rho: float = 0.0) -> np.ndarray:
    """行=ホーム値, 列=アウェイ値 の同時確率行列 P[x, y] を返す。

    rho!=0 のとき Dixon-Coles の低スコア補正を反映する（得点用）。
    """
    h = poisson.pmf(np.arange(max_goals + 1), lh)
    a = poisson.pmf(np.arange(max_goals + 1), la)
    m = np.outer(h, a)
    if rho != 0.0:
        m[0, 0] *= 1.0 - lh * la * rho
        m[0, 1] *= 1.0 + lh * rho
        m[1, 0] *= 1.0 + la * rho
        m[1, 1] *= 1.0 - rho
    return m / m.sum()


# ----------------------------------------------------------------------
# 1. 勝敗確率 (1X2)
# ----------------------------------------------------------------------
def match_outcome(lh: float, la: float, rho: float = 0.0, max_goals: int = 12) -> dict:
    """ホーム勝ち / 引き分け / アウェイ勝ち の確率。"""
    m = score_matrix(lh, la, max_goals, rho)
    home = np.tril(m, -1).sum()   # x > y
    draw = np.trace(m)            # x == y
    away = np.triu(m, 1).sum()    # x < y
    return {"home": float(home), "draw": float(draw), "away": float(away)}


def correct_score(lh: float, la: float, rho: float = 0.0, top: int = 5, max_goals: int = 12):
    """確率の高いスコアを上位 top 件返す [((x, y), prob), ...]。"""
    m = score_matrix(lh, la, max_goals, rho)
    flat = [((x, y), float(m[x, y])) for x in range(m.shape[0]) for y in range(m.shape[1])]
    flat.sort(key=lambda kv: kv[1], reverse=True)
    return flat[:top]


# ----------------------------------------------------------------------
# 5. BTTS（両チーム得点）
# ----------------------------------------------------------------------
def btts(lh: float, la: float, rho: float = 0.0, max_goals: int = 12) -> dict:
    m = score_matrix(lh, la, max_goals, rho)
    yes = m[1:, 1:].sum()          # x>=1 かつ y>=1
    return {"yes": float(yes), "no": float(1.0 - yes)}


# ----------------------------------------------------------------------
# 6. 各チームの得点分布（0 / 1 / 2+ など）
# ----------------------------------------------------------------------
def team_goal_distribution(lam: float, max_goals: int = 8, buckets=(0, 1, 2)) -> dict:
    """1 チームの得点分布。buckets の最大値は「以上」のまとめになる。

    例 buckets=(0,1,2) -> {"0":.., "1":.., "2+":..}
    """
    pmf = poisson.pmf(np.arange(max_goals + 1), lam)
    out = {}
    top = max(buckets)
    lower_sum = 0.0
    for b in buckets:
        if b == top:
            # 末尾は打ち切らず「残り全部」を入れ、分布の合計を厳密に 1 にする。
            out[f"{b}+"] = float(1.0 - lower_sum)
        else:
            p = float(pmf[b])
            out[str(b)] = p
            lower_sum += p
    return out


# ----------------------------------------------------------------------
# 7. 合計得点 オーバー/アンダー
# ----------------------------------------------------------------------
def total_over_under(lh: float, la: float, lines=(0.5, 1.5, 2.5, 3.5),
                     rho: float = 0.0, max_goals: int = 12) -> dict:
    """各ラインについて Over / Under の確率を返す。

    合計値 = x + y。ラインは半整数前提（push なし）。
    """
    m = score_matrix(lh, la, max_goals, rho)
    n = m.shape[0]
    totals = np.zeros(2 * n - 1)
    for x in range(n):
        for y in range(n):
            totals[x + y] += m[x, y]
    out = {}
    for line in lines:
        over = totals[int(np.ceil(line)):].sum()
        out[line] = {"over": float(over), "under": float(1.0 - over)}
    return out


# ----------------------------------------------------------------------
# 2 & 3. コーナー / カードの本数分布（合計と各サイド）
# ----------------------------------------------------------------------
def count_market(lh: float, la: float, lines=(8.5, 9.5, 10.5),
                 max_count: int = 30) -> dict:
    """汎用カウント市場（コーナー・カード等）の予測。

    合計 = ホーム + アウェイ。独立ポアソンを仮定するので合計は Poisson(lh+la)。
    返り値: 期待値、合計分布、O/U。
    """
    total_lambda = lh + la
    k = np.arange(max_count + 1)
    total_pmf = poisson.pmf(k, total_lambda)
    ou = {}
    for line in lines:
        over = total_pmf[int(np.ceil(line)):].sum()
        ou[line] = {"over": float(over), "under": float(1.0 - over)}
    return {
        "exp_home": float(lh),
        "exp_away": float(la),
        "exp_total": float(total_lambda),
        "over_under": ou,
    }


# ----------------------------------------------------------------------
# 4. 先制ゴール（どちらが先に得点するか）
# ----------------------------------------------------------------------
def first_goal(lh: float, la: float) -> dict:
    """競合ポアソン過程として先制確率を近似。

    得点が独立ポアソン過程なら、最初の得点がホームである確率は λH/(λH+λA)。
    無得点の確率は exp(-(λH+λA))。
    """
    tot = lh + la
    p_no_goal = float(np.exp(-tot))
    p_any = 1.0 - p_no_goal
    if tot == 0:
        return {"home": 0.0, "away": 0.0, "no_goal": 1.0}
    return {
        "home": float(p_any * lh / tot),
        "away": float(p_any * la / tot),
        "no_goal": p_no_goal,
    }


# ----------------------------------------------------------------------
# まとめ: 全モデルから 1 試合の全予測を生成
# ----------------------------------------------------------------------
def predict_all(home_team: str, away_team: str, *,
                goals_model, corners_model=None, cards_model=None) -> dict:
    """得点・コーナー・カードの各モデルから 1 試合の全項目を予測する。

    corners_model / cards_model は省略可（None ならその項目はスキップ）。
    """
    lh, la = goals_model.expected(home_team, away_team)
    rho = goals_model.rho_

    result = {
        "fixture": f"{home_team} vs {away_team}",
        "expected_goals": {"home": lh, "away": la},
        "match_outcome": match_outcome(lh, la, rho),
        "btts": btts(lh, la, rho),
        "first_goal": first_goal(lh, la),
        "total_goals_over_under": total_over_under(lh, la, rho=rho),
        "goal_distribution": {
            home_team: team_goal_distribution(lh),
            away_team: team_goal_distribution(la),
        },
        "correct_score_top5": correct_score(lh, la, rho),
    }

    if corners_model is not None:
        ch, ca = corners_model.expected(home_team, away_team)
        result["corners"] = count_market(ch, ca, lines=(8.5, 9.5, 10.5, 11.5))

    if cards_model is not None:
        kh, ka = cards_model.expected(home_team, away_team)
        # カードは 1 枚=10pt 等の booking points もあるが、ここでは枚数で表現。
        result["cards"] = count_market(kh, ka, lines=(2.5, 3.5, 4.5))

    return result

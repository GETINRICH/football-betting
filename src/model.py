"""チームの攻撃力・守備力を推定する汎用ポアソン格付けモデル。

得点・コーナー・カードなど「ホーム/アウェイで数えられる量」であれば、
同じ枠組みで攻撃力(attack)・守備力(defence)・ホームアドバンテージを
最尤推定できる。得点モデルのみ Dixon-Coles の低スコア補正を有効にする。

モデル式（home_col の期待値 λ_home, away_col の期待値 λ_away）:
    log λ_home = intercept + home_adv + attack[home] + defence[away]
    log λ_away = intercept            + attack[away] + defence[home]

attack が大きいほど多く生み出し、defence が大きいほど相手に多く許す（守備が弱い）。
識別性のため attack・defence は各評価で平均 0 に中心化する。

時間減衰 (Dixon & Coles 1997):
    重み w = exp(-xi * Δdays)
xi=0 で全試合を等重み、xi>0 で直近の試合を重視する。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln


def _dc_log_tau(x, y, lh, la, rho):
    """Dixon-Coles の低スコア相関補正 τ の対数（配列対応）。"""
    tau = np.ones_like(lh, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    tau[m00] = 1.0 - lh[m00] * la[m00] * rho
    tau[m01] = 1.0 + lh[m01] * rho
    tau[m10] = 1.0 + la[m10] * rho
    tau[m11] = 1.0 - rho
    # τ は理論上正。数値的に下限でクリップして log を安定化。
    return np.log(np.clip(tau, 1e-9, None))


@dataclass
class PoissonRatingModel:
    """ホーム/アウェイのカウント列に対する攻撃・守備格付けモデル。

    Parameters
    ----------
    home_col, away_col : str
        ホーム側・アウェイ側のカウント列名（得点なら "FTHG"/"FTAG"）。
    dixon_coles : bool
        低スコア相関補正を使うか（得点モデルで推奨、カウント系は False）。
    xi : float
        時間減衰率（1/日）。0 で減衰なし。0.001〜0.005 程度が目安。
    """

    home_col: str = "FTHG"
    away_col: str = "FTAG"
    dixon_coles: bool = False
    xi: float = 0.0

    # --- fit 後に埋まる属性 ---
    teams_: list[str] = field(default_factory=list, init=False)
    attack_: dict[str, float] = field(default_factory=dict, init=False)
    defence_: dict[str, float] = field(default_factory=dict, init=False)
    home_adv_: float = field(default=0.0, init=False)
    intercept_: float = field(default=0.0, init=False)
    rho_: float = field(default=0.0, init=False)
    fitted_: bool = field(default=False, init=False)

    # ------------------------------------------------------------------
    def _unpack(self, params, n):
        att = params[:n]
        deff = params[n:2 * n]
        home = params[2 * n]
        intercept = params[2 * n + 1]
        rho = params[2 * n + 2] if self.dixon_coles else 0.0
        # 中心化して識別性を確保。
        att = att - att.mean()
        deff = deff - deff.mean()
        return att, deff, home, intercept, rho

    def _neg_log_likelihood(self, params, hi, ai, x, y, w, n):
        att, deff, home, intercept, rho = self._unpack(params, n)
        log_lh = intercept + home + att[hi] + deff[ai]
        log_la = intercept + att[ai] + deff[hi]
        lh = np.exp(log_lh)
        la = np.exp(log_la)
        # ポアソン対数尤度（gammaln は params に依らないが完全性のため含める）。
        ll = (x * log_lh - lh - gammaln(x + 1.0)
              + y * log_la - la - gammaln(y + 1.0))
        if self.dixon_coles and rho != 0.0:
            ll = ll + _dc_log_tau(x, y, lh, la, rho)
        return -np.sum(w * ll)

    def fit(self, df: pd.DataFrame, ref_date=None) -> "PoissonRatingModel":
        """DataFrame からパラメータを最尤推定する。

        ref_date : 時間減衰の基準日（既定はデータ最新日）。これより過去ほど軽くなる。
        """
        need = {"HomeTeam", "AwayTeam", self.home_col, self.away_col}
        if not need.issubset(df.columns):
            raise ValueError(f"列が不足: {need - set(df.columns)}")
        data = df.dropna(subset=[self.home_col, self.away_col, "HomeTeam", "AwayTeam"]).copy()
        if data.empty:
            raise ValueError("学習可能な行がありません。")

        self.teams_ = sorted(set(data["HomeTeam"]) | set(data["AwayTeam"]))
        idx = {t: i for i, t in enumerate(self.teams_)}
        n = len(self.teams_)

        hi = data["HomeTeam"].map(idx).to_numpy()
        ai = data["AwayTeam"].map(idx).to_numpy()
        x = data[self.home_col].to_numpy(dtype=float)
        y = data[self.away_col].to_numpy(dtype=float)

        # 時間減衰の重み。
        if self.xi > 0 and "Date" in data.columns:
            ref = pd.to_datetime(ref_date) if ref_date is not None else data["Date"].max()
            age_days = (ref - data["Date"]).dt.days.to_numpy(dtype=float)
            age_days = np.clip(age_days, 0, None)
            w = np.exp(-self.xi * age_days)
        else:
            w = np.ones(len(data))

        # 初期値: 全体平均で intercept を当て、att/def は 0。
        mean_rate = max((x.mean() + y.mean()) / 2.0, 1e-3)
        p0 = np.zeros(2 * n + (3 if self.dixon_coles else 2))
        p0[2 * n + 1] = np.log(mean_rate)  # intercept
        p0[2 * n] = 0.1                    # home_adv

        bounds = [(-3, 3)] * (2 * n) + [(-2, 2), (-3, 3)]
        if self.dixon_coles:
            bounds += [(-0.2, 0.2)]  # rho

        res = minimize(
            self._neg_log_likelihood, p0,
            args=(hi, ai, x, y, w, n),
            method="L-BFGS-B", bounds=bounds,
            options={"maxiter": 1000},
        )

        att, deff, home, intercept, rho = self._unpack(res.x, n)
        self.attack_ = dict(zip(self.teams_, att))
        self.defence_ = dict(zip(self.teams_, deff))
        self.home_adv_ = float(home)
        self.intercept_ = float(intercept)
        self.rho_ = float(rho)
        self.fitted_ = True
        self.opt_result_ = res
        return self

    # ------------------------------------------------------------------
    def expected(self, home_team: str, away_team: str) -> tuple[float, float]:
        """対戦の期待値 (λ_home, λ_away) を返す。"""
        if not self.fitted_:
            raise RuntimeError("先に fit() を呼んでください。")
        for t in (home_team, away_team):
            if t not in self.attack_:
                raise KeyError(f"未知のチーム: {t}（学習データに存在しません）")
        lh = np.exp(self.intercept_ + self.home_adv_
                    + self.attack_[home_team] + self.defence_[away_team])
        la = np.exp(self.intercept_
                    + self.attack_[away_team] + self.defence_[home_team])
        return float(lh), float(la)

    def ratings(self) -> pd.DataFrame:
        """全チームの攻撃力・守備力を一覧で返す（強さの確認用）。"""
        rows = [
            {"team": t, "attack": self.attack_[t], "defence": self.defence_[t]}
            for t in self.teams_
        ]
        return (pd.DataFrame(rows)
                .sort_values("attack", ascending=False)
                .reset_index(drop=True))

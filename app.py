"""Streamlit ウェブアプリ: サッカー予測ツール

ブラウザ上でリーグCSVを読み込み、ホーム/アウェイを選んで「予測実行」すると
勝敗・BTTS・先制・O/U・得点分布・コーナー・カードを表示する。

起動:
    streamlit run app.py
"""
from __future__ import annotations

import glob
import os

import pandas as pd
import streamlit as st

from src.data_loader import load_matches, teams as list_teams
from src.model import PoissonRatingModel
from src import predictors

DATA_GLOB = os.path.join(os.path.dirname(__file__), "data", "raw", "*.csv")

st.set_page_config(page_title="サッカー予測ツール", page_icon="⚽", layout="wide")


# ----------------------------------------------------------------------
# データ読み込み・モデル学習（キャッシュ）
# ----------------------------------------------------------------------
@st.cache_data(show_spinner="CSVを読み込み中…")
def _load_from_paths(paths: tuple[str, ...]) -> pd.DataFrame:
    return load_matches(list(paths))


@st.cache_data(show_spinner="アップロードCSVを読み込み中…")
def _load_from_uploads(file_bytes: tuple[bytes, ...], names: tuple[str, ...]) -> pd.DataFrame:
    import tempfile
    tmp_paths = []
    tmpdir = tempfile.mkdtemp()
    for data, name in zip(file_bytes, names):
        p = os.path.join(tmpdir, name)
        with open(p, "wb") as f:
            f.write(data)
        tmp_paths.append(p)
    return load_matches(tmp_paths)


@st.cache_resource(show_spinner="モデルを学習中…")
def build_models(df: pd.DataFrame, xi: float):
    """得点・コーナー・カードの3モデルを学習。df のハッシュとxiでキャッシュ。"""
    goals = PoissonRatingModel("FTHG", "FTAG", dixon_coles=True, xi=xi).fit(df)

    corners = None
    if {"HC", "AC"}.issubset(df.columns) and df[["HC", "AC"]].notna().any().all():
        corners = PoissonRatingModel("HC", "AC", xi=xi).fit(df)

    cards = None
    if {"HY", "AY"}.issubset(df.columns) and df[["HY", "AY"]].notna().any().all():
        d = df.copy()
        d["HCARD"] = d["HY"].fillna(0) + d.get("HR", pd.Series(0, index=d.index)).fillna(0)
        d["ACARD"] = d["AY"].fillna(0) + d.get("AR", pd.Series(0, index=d.index)).fillna(0)
        cards = PoissonRatingModel("HCARD", "ACARD", xi=xi).fit(d)

    return goals, corners, cards


# ----------------------------------------------------------------------
# サイドバー: データソースと設定
# ----------------------------------------------------------------------
st.sidebar.header("⚙️ 設定")

source = st.sidebar.radio(
    "データソース",
    ["data/raw のCSV", "CSVをアップロード"],
    help="football-data.co.uk 形式のCSV",
)

df = None
if source == "data/raw のCSV":
    files = sorted(glob.glob(DATA_GLOB))
    if not files:
        st.sidebar.warning(
            "data/raw にCSVがありません。\n"
            "`python scripts/download_data.py --div E0 --seasons 2324` で取得するか、"
            "アップロードを選んでください。"
        )
    else:
        chosen = st.sidebar.multiselect(
            "使用するファイル", files,
            default=files, format_func=os.path.basename,
        )
        if chosen:
            df = _load_from_paths(tuple(chosen))
else:
    uploads = st.sidebar.file_uploader(
        "CSVをアップロード（複数可）", type="csv", accept_multiple_files=True
    )
    if uploads:
        df = _load_from_uploads(
            tuple(u.getvalue() for u in uploads),
            tuple(u.name for u in uploads),
        )

xi = st.sidebar.slider(
    "時間減衰率 ξ (1/日)", 0.0, 0.005, 0.0018, 0.0002,
    help="大きいほど直近の試合を重視。0で全試合等重み。",
)

# ----------------------------------------------------------------------
# メイン
# ----------------------------------------------------------------------
st.title("⚽ サッカー予測ツール")
st.caption("football-data.co.uk のデータから攻撃力・守備力を推定し、各種確率を算出します。")

if df is None or df.empty:
    st.info("← まず左のサイドバーでデータを選択／アップロードしてください。")
    st.stop()

st.success(f"データ読み込み完了: {len(df)} 試合 / {len(list_teams(df))} チーム")

goals, corners, cards = build_models(df, xi)
all_teams = goals.teams_

col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    home = st.selectbox("🏠 ホームチーム", all_teams, index=0)
with col2:
    default_away = 1 if len(all_teams) > 1 else 0
    away = st.selectbox("✈️ アウェイチーム", all_teams, index=default_away)
with col3:
    st.write("")
    st.write("")
    run = st.button("🔮 予測実行", type="primary", width="stretch")


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


if run:
    if home == away:
        st.error("ホームとアウェイに別のチームを選んでください。")
        st.stop()

    res = predictors.predict_all(
        home, away, goals_model=goals, corners_model=corners, cards_model=cards
    )
    lh = res["expected_goals"]["home"]
    la = res["expected_goals"]["away"]

    st.header(f"{home} vs {away}")
    e1, e2 = st.columns(2)
    e1.metric(f"{home} 期待得点", f"{lh:.2f}")
    e2.metric(f"{away} 期待得点", f"{la:.2f}")

    # --- 1. 勝敗 1X2 ---
    st.subheader("1. 勝敗確率 (1X2)")
    mo = res["match_outcome"]
    o1, o2, o3 = st.columns(3)
    o1.metric(f"🏠 {home} 勝ち", pct(mo["home"]))
    o2.metric("🤝 引き分け", pct(mo["draw"]))
    o3.metric(f"✈️ {away} 勝ち", pct(mo["away"]))
    st.bar_chart(pd.Series(
        {f"{home}勝ち": mo["home"], "引分": mo["draw"], f"{away}勝ち": mo["away"]},
        name="確率",
    ))

    # --- 4 & 5: 先制 / BTTS ---
    c4, c5 = st.columns(2)
    with c4:
        st.subheader("4. 先制ゴール")
        fg = res["first_goal"]
        st.write(pd.DataFrame({
            "結果": [f"{home}が先制", f"{away}が先制", "無得点"],
            "確率": [pct(fg["home"]), pct(fg["away"]), pct(fg["no_goal"])],
        }).set_index("結果"))
    with c5:
        st.subheader("5. BTTS（両チーム得点）")
        bt = res["btts"]
        b1, b2 = st.columns(2)
        b1.metric("Yes", pct(bt["yes"]))
        b2.metric("No", pct(bt["no"]))

    # --- 7. 合計得点 O/U ---
    st.subheader("7. 合計得点 オーバー/アンダー")
    ou = res["total_goals_over_under"]
    ou_df = pd.DataFrame([
        {"ライン": f"{line}", "Over": pct(v["over"]), "Under": pct(v["under"])}
        for line, v in ou.items()
    ]).set_index("ライン")
    st.table(ou_df)

    # --- 6. 各チーム得点分布 ---
    st.subheader("6. 各チームの得点分布")
    gd = res["goal_distribution"]
    dist_df = pd.DataFrame(gd).fillna(0.0)
    st.bar_chart(dist_df)
    st.dataframe(dist_df.map(pct))

    # --- 2 & 3: コーナー / カード ---
    c2_, c3_ = st.columns(2)
    with c2_:
        st.subheader("2. コーナー数")
        if "corners" in res:
            cn = res["corners"]
            st.metric("期待合計", f"{cn['exp_total']:.1f} 本")
            st.table(pd.DataFrame([
                {"ライン": f"{line}", "Over": pct(v["over"]), "Under": pct(v["under"])}
                for line, v in cn["over_under"].items()
            ]).set_index("ライン"))
        else:
            st.caption("コーナー列(HC/AC)がデータにありません。")
    with c3_:
        st.subheader("3. カード数")
        if "cards" in res:
            cd = res["cards"]
            st.metric("期待合計", f"{cd['exp_total']:.1f} 枚")
            st.table(pd.DataFrame([
                {"ライン": f"{line}", "Over": pct(v["over"]), "Under": pct(v["under"])}
                for line, v in cd["over_under"].items()
            ]).set_index("ライン"))
        else:
            st.caption("カード列(HY/AY)がデータにありません。")

    # --- おまけ: 正確なスコア上位 ---
    st.subheader("📊 確率の高いスコア Top5")
    st.table(pd.DataFrame([
        {"スコア": f"{x}-{y}", "確率": pct(p)}
        for (x, y), p in res["correct_score_top5"]
    ]).set_index("スコア"))

    with st.expander("ℹ️ 攻撃力・守備力ランキングを見る"):
        st.dataframe(goals.ratings().round(3), width="stretch")

st.divider()
st.caption(
    "※ 算出確率は統計モデルの推定値です。実際の賭けはオッズとの期待値比較と"
    "資金管理を併用し、損失許容範囲内で判断してください。"
)

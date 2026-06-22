# football-betting — サッカー予測モデル

football-data.co.uk の CSV データから、チームの**攻撃力・守備力**を最尤推定し、
ベッティングで使う各種確率を算出するツール。

## モデルの考え方

中核は **ポアソン格付けモデル（Dixon-Coles 拡張）**。各チーム `i` に
攻撃力 `attack[i]`・守備力 `defence[i]` を割り当て、対戦の期待発生数 λ を作る:

```
log λ_home = intercept + home_adv + attack[home] + defence[away]
log λ_away = intercept            + attack[away] + defence[home]
```

- `attack` が大きい = よく生み出す（得点・コーナー）。
- `defence` が大きい = 相手に多く許す（守備が弱い）。
- `home_adv` = ホームアドバンテージ。
- 得点モデルのみ **Dixon-Coles の低スコア補正(ρ)** と **時間減衰(ξ)** を有効化。

この λ を **ポアソン分布**に通すことで、すべての予測項目を確率として導出する。
同じ枠組みを「得点 / コーナー / カード」それぞれに別モデルとして適用する。

## 算出できる項目

| # | 項目 | 関数 (`src/predictors.py`) |
|---|------|------|
| 1 | 勝敗確率 (ホーム/引分/アウェイ) | `match_outcome` |
| 2 | コーナー数 O/U | `count_market` (HC/AC モデル) |
| 3 | カード数 O/U | `count_market` (HY+HR / AY+AR モデル) |
| 4 | 先制ゴール確率 | `first_goal` |
| 5 | BTTS（両チーム得点） | `btts` |
| 6 | 各チームの得点分布 (0/1/2+) | `team_goal_distribution` |
| 7 | 合計得点 O/U | `total_over_under` |
| + | 正確なスコア上位 | `correct_score` |

## ファイル構成

```
football-betting/
├── src/
│   ├── data_loader.py   # CSV 読み込み・整形（文字コード/日付/列ゆれ吸収）
│   ├── model.py         # PoissonRatingModel（攻撃力・守備力の最尤推定）
│   └── predictors.py    # λ → 7 項目の確率
├── scripts/
│   ├── download_data.py # football-data.co.uk から CSV 取得
│   └── predict_match.py # 学習 → 1 試合予測の CLI
├── tests/test_smoke.py  # 合成データでの検証（ネット不要）
└── requirements.txt
```

## 使い方

```bash
pip install -r requirements.txt

# 1) データ取得（例: プレミア 3 シーズン）
python scripts/download_data.py --div E0 --seasons 2223 2324 2425

# 2) 1 試合を予測
python scripts/predict_match.py --data "data/raw/*.csv" --home "Arsenal" --away "Chelsea"

# チーム名一覧
python scripts/predict_match.py --data "data/raw/*.csv" --list-teams
```

主なリーグコード: `E0`プレミア / `SP1`ラ・リーガ / `I1`セリエA /
`D1`ブンデス / `F1`リーグアン / `N1`エールディビジ。

## ウェブアプリ（Streamlit）

ブラウザ上でチームを選び「予測実行」で全項目を表示する GUI を同梱。

```bash
pip install -r requirements.txt
streamlit run app.py
# → http://localhost:8501 が開く
```

- 左サイドバーで `data/raw` のCSV選択 or CSVアップロード、時間減衰 ξ を調整。
- ホーム/アウェイを選び「🔮 予測実行」で 1X2・BTTS・先制・O/U・得点分布・
  コーナー・カード・正確なスコアを表示。

### Streamlit Cloud で無料公開する手順

1. このフォルダを GitHub リポジトリにプッシュ（`app.py` と `requirements.txt` は必須、
   `data/raw/E0_2324.csv` はデモ用に同梱される）。
2. <https://share.streamlit.io> にGitHubでログイン →「New app」。
3. リポジトリ・ブランチ・メインファイル `app.py` を指定。
4. **Advanced settings → Python version を 3.12 または 3.13 に設定**
   （Streamlit Cloud は 3.14 未対応のため。ローカルは 3.14 でも動作する）。
5. Deploy。`https://<アプリ名>.streamlit.app` で公開される。

> データを差し替える場合は `data/raw` に CSV を追加してコミットするか、
> 公開アプリのアップロード機能を使う。

## ライブラリとしての利用

```python
from src.data_loader import load_matches
from src.model import PoissonRatingModel
from src import predictors

df = load_matches("data/raw/*.csv")
goals = PoissonRatingModel("FTHG", "FTAG", dixon_coles=True, xi=0.0018).fit(df)

lh, la = goals.expected("Arsenal", "Chelsea")
print(predictors.match_outcome(lh, la, goals.rho_))
print(goals.ratings().head())   # 攻撃力・守備力ランキング
```

## モデルの前提と注意

- 得点は独立ポアソンを仮定（低スコア相関は DC 補正で部分的に調整）。
- 時間減衰率 `xi` は調整パラメータ（0.0015〜0.003/日 が目安、0 で全試合等重み）。
- コーナー/カードはホーム・アウェイ独立ポアソンの合計として扱う。
- 算出確率はあくまで統計モデルの推定値。実際の賭けはオッズとの**期待値(EV)**比較や
  バンクロール管理（ケリー基準など）と組み合わせて判断すること。

## 今後の拡張余地

- Dixon-Coles のシュート・xG ベース化、ベイズ推定（階層モデル）
- オッズ取り込みによる EV/バリュー検出、ケリー基準のステーク計算
- バックテスト（過去シーズンでの的中率・ROI 検証）
- 昇格チームの事前分布、対戦相手の強さ補正（強度別の home_adv）
```

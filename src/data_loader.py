"""football-data.co.uk の CSV を読み込み・整形するモジュール。

football-data.co.uk の主要列（参考）:
  Date, HomeTeam, AwayTeam
  FTHG / FTAG : フルタイムのホーム/アウェイ得点
  FTR         : フルタイム結果 (H/D/A)
  HTHG / HTAG : ハーフタイム得点
  HS  / AS    : シュート数
  HST / AST   : 枠内シュート
  HC  / AC    : コーナー数
  HF  / AF    : ファウル数
  HY  / AY    : イエローカード数
  HR  / AR    : レッドカード数
"""
from __future__ import annotations

import glob
import os
from typing import Iterable

import pandas as pd

# 解析に使う中核となる列。存在すれば数値化する。
COUNT_COLUMNS = [
    "FTHG", "FTAG", "HTHG", "HTAG",
    "HS", "AS", "HST", "AST",
    "HC", "AC", "HF", "AF",
    "HY", "AY", "HR", "AR",
]

REQUIRED = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]


def _read_one(path: str) -> pd.DataFrame:
    """1 ファイルを読み込む。文字コード・列ゆれに耐性を持たせる。"""
    # football-data の CSV は古いものに latin-1 混入や末尾の空列があるため寛容に読む。
    df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    # 末尾の "Unnamed: NN" 空列を捨てる。
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["__source__"] = os.path.basename(path)
    return df


def load_matches(paths: str | Iterable[str], dropna_score: bool = True) -> pd.DataFrame:
    """1 つ以上の CSV（glob 可）を読み込み、整形済み DataFrame を返す。

    Parameters
    ----------
    paths : str | Iterable[str]
        CSV へのパス、glob パターン（例 "data/raw/*.csv"）、またはその列挙。
    dropna_score : bool
        得点が欠損した（未消化・中止）試合を除外するか。
    """
    if isinstance(paths, str):
        files = sorted(glob.glob(paths))
    else:
        files = []
        for p in paths:
            files.extend(sorted(glob.glob(p)))
    if not files:
        raise FileNotFoundError(f"CSV が見つかりません: {paths!r}")

    frames = [_read_one(f) for f in files]
    df = pd.concat(frames, ignore_index=True)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"必須列が不足しています: {missing}")

    # 日付パース。football-data は dd/mm/yy と dd/mm/yyyy が混在する。
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    # カウント列を数値化。
    for col in COUNT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # チーム名の前後空白を除去。
    df["HomeTeam"] = df["HomeTeam"].astype("string").str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype("string").str.strip()

    if dropna_score:
        df = df.dropna(subset=["FTHG", "FTAG", "HomeTeam", "AwayTeam", "Date"])

    df = df.sort_values("Date").reset_index(drop=True)
    return df


def list_seasons(df: pd.DataFrame) -> pd.Series:
    """ソース別の試合数を返す（読み込み結果の確認用）。"""
    return df.groupby("__source__").size().rename("matches")


def teams(df: pd.DataFrame) -> list[str]:
    """データに登場する全チーム名（ソート済み）。"""
    return sorted(set(df["HomeTeam"]) | set(df["AwayTeam"]))

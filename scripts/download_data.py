"""football-data.co.uk から指定リーグ・シーズンの CSV をダウンロードする。

URL 形式:
    https://www.football-data.co.uk/mmz4281/{SEASON}/{DIV}.csv
  SEASON 例: "2324" -> 2023/24 シーズン
  DIV    例: "E0"(プレミア) "E1"(チャンピオンシップ) "D1"(ブンデス)
            "SP1"(ラ・リーガ) "I1"(セリエA) "F1"(リーグアン) "N1"(エールディビジ)

使い方:
    python scripts/download_data.py --div E0 --seasons 2223 2324 2425
"""
from __future__ import annotations

import argparse
import os
import urllib.request

BASE = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def download(div: str, seasons: list[str], out_dir: str = OUT_DIR) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for season in seasons:
        url = BASE.format(season=season, div=div)
        dest = os.path.join(out_dir, f"{div}_{season}.csv")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            with open(dest, "wb") as f:
                f.write(data)
            print(f"OK  {url} -> {dest} ({len(data)} bytes)")
            saved.append(dest)
        except Exception as e:  # noqa: BLE001
            print(f"NG  {url} : {e}")
    return saved


def main():
    ap = argparse.ArgumentParser(description="football-data.co.uk CSV downloader")
    ap.add_argument("--div", default="E0", help="リーグコード (例 E0, SP1, I1, D1)")
    ap.add_argument("--seasons", nargs="+", default=["2223", "2324", "2425"],
                    help="シーズンコード列 (例 2223 2324 2425)")
    ap.add_argument("--out", default=OUT_DIR, help="保存先ディレクトリ")
    args = ap.parse_args()
    download(args.div, args.seasons, args.out)


if __name__ == "__main__":
    main()

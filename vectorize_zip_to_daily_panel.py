# -*- coding: utf-8 -*-
"""
vectorize_zip_to_daily_panel.py

Zip 안의 티커별 CSV들을 날짜 기준으로 정렬/정렬하여
각 날짜마다 (모든 티커의 가격으로 이루어진) 벡터를 만든다.
결측 값은 ffill 후 bfill로 보정한다.

출력:
- panel: pd.DataFrame (index=Date, columns=tickers), float64
- tickers: List[str] (panel.columns 순서)
- vectors: List[Tuple[pd.Timestamp, np.ndarray]]  # 날짜 라벨의 벡터 집합
"""

from __future__ import annotations
import os, glob, re, zipfile
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
import datetime

# -----------------------------
# 기본 경로
# -----------------------------
DATA_DIR = "./"
ZIP_PATH = os.environ.get("ZIP_PATH", os.path.join(DATA_DIR, "prepared_data.zip"))
EXTRACT_DIR = os.environ.get("EXTRACT_DIR", os.path.join(DATA_DIR, "prepared_data"))

# -----------------------------
# 컬럼 탐지 유틸
# -----------------------------
_DATE_CANDS = ["Date","date","DATE","Datetime","datetime","Time","time","Timestamp","timestamp"]
_PRICE_CANDS = ["Adj Close","Adj_Close","adj_close","AdjClose","Close","close","CLOSE","Last","Price","price"]

def _detect_date_col(cols: List[str]) -> str:
    for c in _DATE_CANDS:
        if c in cols:
            return c
    return cols[0]

def _detect_price_col(cols: List[str]) -> str:
    for c in _PRICE_CANDS:
        if c in cols:
            return c
    for c in cols:
        if re.search(r"close|adj", c, re.IGNORECASE):
            return c
    return cols[-1]

def _ticker_from_path(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    if base.lower().endswith("_data"):
        base = base[:-5]
    return base.upper()

# -----------------------------
# Zip 처리
# -----------------------------
def unzip_if_needed(zip_path: str, extract_dir: str) -> None:
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"ZIP 파일이 없습니다: {zip_path}")
    need = (not os.path.isdir(extract_dir)) or not glob.glob(os.path.join(extract_dir, "**", "*.csv"), recursive=True)
    if need:
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

def list_csvs(extract_dir: str) -> List[str]:
    csvs = sorted(glob.glob(os.path.join(extract_dir, "**", "*.csv"), recursive=True))
    if not csvs:
        raise FileNotFoundError(f"추출 폴더에서 CSV를 찾지 못했습니다: {extract_dir}")
    return csvs

# -----------------------------
# 패널 생성 (날짜 x 티커)
# -----------------------------
def build_price_panel_from_zip(
    zip_path: str = ZIP_PATH,
    extract_dir: str = EXTRACT_DIR,
    date_min: Optional[str] = None,
    date_max: Optional[str] = None,
    do_ffill: bool = True,
    do_bfill: bool = True,
    save_parquet_path: Optional[str] = None
) -> Tuple[pd.DataFrame, List[str], List[Tuple[pd.Timestamp, np.ndarray]]]:
    """
    zip을 풀고, 모든 티커의 (날짜, 가격) 시리즈를 결합해
    날짜 x 티커 패널을 만든다. 결측은 ffill→bfill로 메운다.

    반환:
      panel: DataFrame(index=Date, columns=tickers), float64
      tickers: panel.columns 순서의 티커 목록
      vectors: [(date, vector_np)]  # 날짜 라벨의 벡터 집합
    """
    unzip_if_needed(zip_path, extract_dir)
    csvs = list_csvs(extract_dir)

    series_list = []
    tickers = []
    for p in csvs:
        try:
            df = pd.read_csv(p)
            dcol = _detect_date_col(list(df.columns)); pcol = _detect_price_col(list(df.columns))
            df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
            df = df[[dcol, pcol]].dropna().sort_values(dcol)
            tkr = _ticker_from_path(p)
            s = df.set_index(dcol)[pcol].astype("float64")
            if date_min:
                s = s[s.index >= pd.to_datetime(date_min)]
            if date_max:
                s = s[s.index <= pd.to_datetime(date_max)]
            s.name = tkr
            series_list.append(s)
            tickers.append(tkr)
        except Exception:
            # 개별 파일 에러는 스킵
            continue

    if not series_list:
        raise RuntimeError("가격 시리즈를 하나도 만들지 못했습니다.")

    panel = pd.concat(series_list, axis=1, join="outer").sort_index()  # 모든 날짜의 합집합
    panel = panel.loc[~panel.index.duplicated(keep="last")]            # 중복 날짜 정리

    # 결측 보정: ffill -> bfill
    if do_ffill:
        panel = panel.ffill()
    if do_bfill:
        panel = panel.bfill()

    # 벡터 집합 생성 (각 날짜마다 동일한 columns 순서로 벡터)
    tickers = list(panel.columns)
    vectors = [(ts, panel.loc[ts, :].to_numpy(dtype=np.float64)) for ts in panel.index]

    if save_parquet_path:
        panel.to_parquet(save_parquet_path)

    return panel, tickers, vectors

# -----------------------------
# __main__ 예시
# -----------------------------
if __name__ == "__main__":
    panel, tickers, vectors = build_price_panel_from_zip(
        zip_path="per_ticker_raw1.zip",
        extract_dir=EXTRACT_DIR,
        date_min="2000-01-01", date_max="2016-12-31",
        do_ffill=True, do_bfill=True,
        save_parquet_path="daily_price_panel.parquet"
    )
    print(f"[PANEL] dates={panel.shape[0]} tickers={panel.shape[1]}")
    print("샘플 날짜 3개와 벡터 길이:", [(vectors[i][0], len(vectors[i][1])) for i in range(min(3, len(vectors)))])

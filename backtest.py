# -*- coding: utf-8 -*-
"""
벡터화 기반 S-score 백테스트 오케스트레이션 (이벤트/스냅샷/가상데이터 없음)

필수 외부 의존성(네가 만든 두 파일만):
- vectorize_zip_to_daily_panel.py  (build_price_panel_from_zip)
- sscore_pipeline_from_vectors.py  (pipeline_from_panel)

사용 예:
result = run_backtest(config_file=None, fast_mode=False, verbose=True, save_snapshots=False)
"""

from __future__ import annotations
import os
import json
import math
import time
import warnings
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x: x  # fallback

# === 네가 만든 두 모듈만 임포트 ===
from vectorize_zip_to_daily_panel import build_price_panel_from_zip
from sscore_pipeline_from_vectors import pipeline_from_panel


# =========================
# 최소 설정/유틸 (내장)
# =========================

@dataclass
class DefaultCfg:
    data_zip_path: str = "./prepared_data.zip"
    data_extract_dir: str = "./prepared_data"
    out_dir: str = "./bt_out"

    # 윈도우
    lookback_fit: int = 120
    lookback_ou: int = 60

    # PCA/잔차/OU
    n_components: Optional[int] = 8
    var_target: Optional[float] = None
    residual_method: str = "regression"  # or "projection"
    ridge_alpha: float = 1e-3
    center_m: bool = True
    kappa_min_days: Optional[int] = 30
    winsor_eps: Optional[float] = 4.0
    zeta_var_floor: float = 1e-8
    sigma_eq_floor_quantile: Optional[float] = 0.05
    whiten_factors: bool = False

    # 시그널/포지션
    entry_z: float = 1.25          # |s| >= entry_z 진입
    exit_z: float = 0.5           # |s| <= exit_z 청산
    max_hold_days: int = 10
    top_k: Optional[int] = None   # 진입 시 상위 |s| k개만 (없으면 제한 없음)
    long_short: bool = True       # True면 양방향, False면 절대값 큰 쪽만(예: 롱온리)

    # 리스크/비용
    gross_leverage: float = 1.0   # 총 노출(롱|숏 합)
    max_names: Optional[int] = None  # 동시 보유 종목 수 제한 (None=무제한)
    trading_cost_bps: float = 1.0 # 왕복 비용(bps) * 일일 회전율 적용
    initial_capital: float = 1_000_000.0

def load_config(config_file: Optional[str]) -> Dict[str, Any]:
    """JSON만 지원. 없으면 디폴트."""
    base = DefaultCfg()
    cfg = {
        "data": {"zip_path": base.data_zip_path, "extract_dir": base.data_extract_dir},
        "output": {"dir": base.out_dir},
        "windows": {"lookback_fit": base.lookback_fit, "lookback_ou": base.lookback_ou},
        "pca": {"n_components": base.n_components, "var_target": base.var_target},
        "residuals": {"method": base.residual_method, "ridge_alpha": base.ridge_alpha},
        "ou": {
            "center_m": base.center_m,
            "kappa_min_days": base.kappa_min_days,
            "winsor_eps": base.winsor_eps,
            "zeta_var_floor": base.zeta_var_floor,
            "sigma_eq_floor_quantile": base.sigma_eq_floor_quantile,
            "whiten_factors": base.whiten_factors,
        },
        "signal": {
            "entry_z": base.entry_z,
            "exit_z": base.exit_z,
            "max_hold_days": base.max_hold_days,
            "top_k": base.top_k,
            "long_short": base.long_short,
        },
        "risk": {
            "gross_leverage": base.gross_leverage,
            "max_names": base.max_names,
            "trading_cost_bps": base.trading_cost_bps,
            "initial_capital": base.initial_capital,
        },
    }
    if config_file and os.path.isfile(config_file):
        with open(config_file, "r", encoding="utf-8") as f:
            user = json.load(f)
        # 얕은 merge (필요한 키만 덮어씀)
        for k in cfg:
            if k in user and isinstance(user[k], dict):
                cfg[k].update(user[k])
            elif k in user:
                cfg[k] = user[k]
    return cfg

def setup_output_dirs(cfg: Dict[str, Any]) -> None:
    out_dir = cfg["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)

def build_trading_calendar_from_panel(panel: pd.DataFrame, fast_mode: bool = False) -> List[pd.Timestamp]:
    """패널 날짜에서 첫 날은 수익률 계산상 제외(pct_change로 빠짐)."""
    dates = list(panel.index)
    if len(dates) <= 1:
        return []
    trading_days = dates[252:]  # 첫 날은 수익률 NaN
    if fast_mode and len(trading_days) > 120:
        # 샘플링 (균등 120일)
        idx = np.linspace(0, len(trading_days) - 1, 120).round().astype(int)
        trading_days = [trading_days[i] for i in idx]
    return trading_days

def annualize_sharpe(daily_returns: pd.Series, trading_days_per_year: int = 252) -> float:
    if len(daily_returns) < 2:
        return 0.0
    mu = daily_returns.mean()
    sd = daily_returns.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return 0.0
    return (mu / sd) * math.sqrt(trading_days_per_year)

def compute_max_drawdown(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return 0.0
    cummax = equity_curve.cummax()
    dd = (equity_curve / cummax) - 1.0
    return float(dd.min())

def calc_turnover(prev_w: pd.Series, new_w: pd.Series) -> Tuple[float, int]:
    """일일 회전율(1/2 * sum|Δw|), 트레이드 횟수(진입/청산/반전 수)."""
    all_idx = prev_w.index.union(new_w.index)
    prev = prev_w.reindex(all_idx).fillna(0.0)
    new = new_w.reindex(all_idx).fillna(0.0)
    delta = (new - prev).abs()
    turnover = 0.5 * float(delta.sum())
    # 진입/청산/반전 카운트
    trades = int((((prev == 0) & (new != 0)) | ((prev != 0) & (new == 0)) | (np.sign(prev) != np.sign(new))).sum())
    return turnover, trades

def position_sizing_from_signals(
    raw_sig: pd.Series,
    gross_leverage: float = 1.0,
    max_names: Optional[int] = None
) -> pd.Series:
    """raw_sig ∈ {-1, 0, +1}. 동가중. gross 노출 맞춤."""
    sig = raw_sig.copy()
    if max_names is not None and (sig != 0).sum() > max_names:
        # |signal| 큰 순으로 max_names만 채택
        pick = sig.abs().sort_values(ascending=False).index[:max_names]
        sig = sig.where(sig.index.isin(pick), 0.0)
    nz = (sig != 0)
    k = int(nz.sum())
    if k == 0:
        return sig * 0.0
    w_each = gross_leverage / k
    weights = sig.where(~nz, np.sign(sig) * w_each)
    # 총 롱/숏 노출 비슷하게 자동 균형. 필요시 추가 로직 가능
    return weights

def generate_positions(
    s_scores: pd.Series,
    prev_positions: pd.Series,
    prev_holds: pd.Series,
    *,
    entry_z: float,
    exit_z: float,
    max_hold_days: int,
    top_k: Optional[int],
    long_short: bool,
    gross_leverage: float,
    max_names: Optional[int]
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    룰:
    - 보유 중이면: |s| <= exit_z 이면 청산, 아니면 유지 (hold+1, max_hold 만료 시 청산)
    - 미보유면: |s| >= entry_z 진입. (s>0이면 숏, s<0이면 롱; mean-reversion)
    - 진입 후보가 많으면 top_k로 제한
    - 동가중, 총 노출 gross_leverage로 맞춤
    """
    names = s_scores.index
    prev_positions = prev_positions.reindex(names).fillna(0.0)
    prev_holds = prev_holds.reindex(names).fillna(0)

    # 1) 유지/청산
    keep = (prev_positions != 0.0)
    exit_mask = keep & ((s_scores.abs() <= exit_z) | (prev_holds >= max_hold_days))
    stay_mask = keep & (~exit_mask)

    # 2) 신규 진입 후보
    enter_mask = (prev_positions == 0.0) & (s_scores.abs() >= entry_z)
    if not long_short:
        # 롱온리 예시: s<0 (과매도)만 진입
        enter_mask = enter_mask & (s_scores < 0)

    # top_k 제한 (|s| 큰 순)
    if top_k is not None and enter_mask.sum() > top_k:
        enter_idx = s_scores[enter_mask].abs().sort_values(ascending=False).index[:top_k]
        enter_mask = s_scores.index.isin(enter_idx)

    # 3) raw signal: 유지 종목은 기존 sign 유지, 신규는 mean-reversion 방향으로 설정
    raw = pd.Series(0.0, index=names, dtype=float)
    raw[stay_mask] = np.sign(prev_positions[stay_mask])  # 유지
    # 신규: s>0 (고평가) -> 숏(-1), s<0 -> 롱(+1)
    raw[enter_mask] = -np.sign(s_scores[enter_mask])

    # 4) 동가중 weight로 변환
    new_weights = position_sizing_from_signals(raw, gross_leverage=gross_leverage, max_names=max_names)

    # 5) holds 업데이트
    new_holds = pd.Series(0, index=names, dtype=int)
    # 유지되는 종목은 +1
    new_holds[stay_mask] = prev_holds[stay_mask] + 1
    # 신규 진입은 1일차
    new_holds[enter_mask] = 1
    # 나머지는 0 (청산/미보유)

    return new_weights, new_holds, raw  # raw는 기록용(신호 부호)


def run_backtest(config_file: Optional[str] = None, fast_mode: bool = False,
                 verbose: bool = True, save_snapshots: bool = False) -> Dict[str, Any]:
    """
    벡터화+S-score 기반 백테스트 (뉴스/이벤트/스냅샷 없음)
    """
    t0 = time.time()
    warnings.filterwarnings('ignore')

    # 1) 설정/출력 디렉토리
    cfg = load_config(config_file)
    setup_output_dirs(cfg)
    out_dir = cfg["output"]["dir"]
    init_capital = float(cfg["risk"]["initial_capital"])

    # 2) 패널(날짜×티커) 생성 (ffill→bfill)
    if verbose:
        print("가격 패널 생성 중...")
    panel, tickers, vectors = build_price_panel_from_zip(
        zip_path=cfg["data"]["zip_path"],
        extract_dir=cfg["data"]["extract_dir"],
        date_min=None,
        date_max=None,
        do_ffill=True,
        do_bfill=True,
        save_parquet_path=None
    )

    # 3) 캘린더 = 패널의 날짜(첫날 제외)
    trading_days = build_trading_calendar_from_panel(panel, fast_mode=fast_mode)
    if not trading_days:
        return {"error": "거래 가능한 날짜가 없습니다."}
    if verbose:
        print(f"총 {len(trading_days)}일 기간: {trading_days[0].date()} ~ {trading_days[-1].date()}")

    # 4) 일일 수익률 행렬(티커별)
    ret_all = panel.pct_change().astype(float)

    # 5) 매트릭스/상태 초기화
    signals_mat = pd.DataFrame(index=trading_days, columns=tickers, dtype=float)   # 부호(raw)
    positions_mat = pd.DataFrame(index=trading_days, columns=tickers, dtype=float) # weight
    holds_mat = pd.DataFrame(index=trading_days, columns=tickers, dtype=float)     # 보유일수
    daily_returns_mat = pd.DataFrame(index=trading_days, columns=tickers, dtype=float)

    prev_positions = pd.Series(0.0, index=tickers, dtype=float)
    prev_holds = pd.Series(0, index=tickers, dtype=int)

    # 6) 루프
    it = tqdm(trading_days) if verbose else trading_days
    daily_pnl_rows: List[Dict[str, Any]] = []
    equity = init_capital

    for di, day in enumerate(it):
        day_str = pd.Timestamp(day).strftime("%Y-%m-%d")

        # 6.1 S-score 스냅샷(해당 일자까지의 데이터로 적합)
        snap = pipeline_from_panel(
            panel=panel,
            end_date=day,  # pd.Timestamp 허용
            lookback_fit=cfg["windows"]["lookback_fit"],
            lookback_ou=cfg["windows"]["lookback_ou"],
            var_target=cfg["pca"]["var_target"],
            n_components=cfg["pca"]["n_components"],
            residual_method=cfg["residuals"]["method"],
            ridge_alpha=cfg["residuals"]["ridge_alpha"],
            center_m=cfg["ou"]["center_m"],
            kappa_min_days=cfg["ou"]["kappa_min_days"],
            winsor_eps=cfg["ou"]["winsor_eps"],
            zeta_var_floor=cfg["ou"]["zeta_var_floor"],
            sigma_eq_floor_quantile=cfg["ou"]["sigma_eq_floor_quantile"],
            whiten_factors=cfg["ou"]["whiten_factors"],
        )
        s = snap["S"].astype(float)

        # 6.2 시그널→포지션
        new_positions, new_holds, raw_signals = generate_positions(
            s_scores=s,
            prev_positions=prev_positions,
            prev_holds=prev_holds,
            entry_z=cfg["signal"]["entry_z"],
            exit_z=cfg["signal"]["exit_z"],
            max_hold_days=cfg["signal"]["max_hold_days"],
            top_k=cfg["signal"]["top_k"],
            long_short=cfg["signal"]["long_short"],
            gross_leverage=cfg["risk"]["gross_leverage"],
            max_names=cfg["risk"]["max_names"]
        )

        # 6.3 다음 날 수익률로 PnL (룩어헤드 방지)
        # ret_all의 인덱스가 패널 날짜. 다음날이 없으면 0 처리.
        next_day_idx = ret_all.index.get_indexer([day])
        if next_day_idx.size == 1 and next_day_idx[0] >= 0 and next_day_idx[0] + 1 < len(ret_all.index):
            r_next = ret_all.iloc[next_day_idx[0] + 1].reindex(tickers).fillna(0.0)
        else:
            r_next = pd.Series(0.0, index=tickers)
        daily_returns_mat.loc[day, :] = r_next

        # w(t)로 r(t+1)을 먹임
        strat_ret = float((prev_positions * r_next).sum())
        # 비용: bps * turnover
        turnover, n_trades = calc_turnover(prev_positions, new_positions)
        cost = (cfg["risk"]["trading_cost_bps"] / 1e4) * turnover
        strat_ret_net = strat_ret - cost

        equity *= (1.0 + strat_ret_net)

        # 기록
        signals_mat.loc[day, :] = raw_signals.reindex(tickers).fillna(0.0)
        positions_mat.loc[day, :] = new_positions.reindex(tickers).fillna(0.0)
        holds_mat.loc[day, :] = new_holds.reindex(tickers).fillna(0).astype(float)

        daily_pnl_rows.append({
            "date": day_str,
            "strategy_return": strat_ret,
            "turnover": turnover,
            "trades": n_trades,
            "cost": cost,
            "strategy_return_net": strat_ret_net,
            "equity": equity,
            "avg_hold_days": float(new_holds[new_holds > 0].mean()) if (new_holds > 0).any() else 0.0
        })

        # 상태 업데이트
        prev_positions = new_positions
        prev_holds = new_holds

    # 7) 결과 집계
    if verbose:
        print(f"백테스트 완료 ({time.time() - t0:.2f}초)")

    daily_pnl_df = pd.DataFrame(daily_pnl_rows).set_index("date")

    # 개별 종목 일간 수익률/누적 수익률 (백테스트 캘린더 기준)
    ticker_returns = daily_returns_mat.reindex(index=daily_pnl_df.index.map(pd.Timestamp)).fillna(0.0)
    ticker_returns.index = daily_pnl_df.index
    ticker_cum_returns = (1.0 + ticker_returns).cumprod()

    # 성과지표
    strat_daily = daily_pnl_df["strategy_return_net"].astype(float)
    equity_curve = daily_pnl_df["equity"].astype(float)
    perf_metrics = {
        "days": int(len(strat_daily)),
        "total_return": float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1.0) if len(equity_curve) > 1 else 0.0,
        "sharpe_annual": annualize_sharpe(strat_daily),
        "max_drawdown": compute_max_drawdown(equity_curve),
        "avg_daily_turnover": float(daily_pnl_df["turnover"].mean()),
    }

    # 8) 저장
    daily_pnl_df.to_csv(os.path.join(out_dir, "daily_pnl.csv"))
    signals_mat.fillna(0).to_csv(os.path.join(out_dir, "signals.csv"))
    positions_mat.fillna(0).to_csv(os.path.join(out_dir, "positions.csv"))
    holds_mat.fillna(0).to_csv(os.path.join(out_dir, "holds.csv"))
    ticker_returns.to_csv(os.path.join(out_dir, "ticker_returns.csv"))
    ticker_cum_returns.to_csv(os.path.join(out_dir, "ticker_cumulative_returns.csv"))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(perf_metrics, f, ensure_ascii=False, indent=2)

    # 9) 결과 반환
    result = {
        "metrics": perf_metrics,
        "daily_pnl": daily_pnl_df,
        "signals": signals_mat,
        "positions": positions_mat,
        "holds": holds_mat,
        "ticker_returns": ticker_returns,
        "ticker_cum_returns": ticker_cum_returns
    }
    return result

if __name__ == "__main__":
    # simple launcher — run_backtest 함수가 같은 파일(또는 이미 임포트된 상태)에 있어야 함
    # 옵션 필요하면 직접 run_backtest(...) 인자 바꿔서 사용
    import time
    t0 = time.time()
    print("백테스트 시작...")
    result = run_backtest(config_file=None, fast_mode=False, verbose=True, save_snapshots=False)
    elapsed = time.time() - t0
    print(f"백테스트 완료 (소요: {elapsed:.2f}s)")

    # 요약 출력
    if isinstance(result, dict) and "metrics" in result:
        print("=== Performance Metrics ===")
        for k, v in result["metrics"].items():
            print(f"{k}: {v}")
    else:
        print("결과:", result)


# -*- coding: utf-8 -*-
"""
sscore_pipeline_from_vectors.py

입력:
- (vectors, tickers)  또는  panel(DataFrame)
- end_date (타겟 날짜, inclusive)
- lookback_fit, lookback_ou

동작:
- 패널 -> 일일 수익률 R_all = pct_change()
- end_date까지의 마지막 (lookback_fit + lookback_ou) 구간을 윈도우로 선택
- 기존 파이프라인(PCA/잔차/OU/S-score) 수행
"""

from __future__ import annotations
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
import datetime
from vectorize_zip_to_daily_panel import build_price_panel_from_zip
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import torch.nn as nn
import torch.nn.functional as F

from google.colab import files
uploaded = files.upload()  # E_ou.parquet 업로드

import pandas as pd
from sscore_pipeline_from_vectors import (
    sscore_attention_from_residuals_cpu,
    rolling_sscore_attention_from_residuals_cpu,
)

# 1) 잔차 파르켓 로드 (동일 루트)
E_ou = pd.read_parquet("E_ou.parquet")  # Date x Tickers

# 2) 비학습(고정형) 어텐션 기반 s-score (최신 일자 단면)
attn_last = sscore_attention_from_residuals_cpu(
    E_ou,
    signal_lookback=30,   # 최근 30거래일 잔차-레벨 사용
    center_m=True,
    winsor_eps=4.0,
)
s_last = attn_last["s"]              # pd.Series(index=tickers)
params_last = attn_last["params"]    # 진단용 placeholder

# 3) 롤링 s-score (전 기간 일별 시그널 매트릭스)
roll = rolling_sscore_attention_from_residuals_cpu(
    E_ou,
    signal_lookback=30,
    center_m=True,
    winsor_eps=4.0
)
S_ts = roll["S_ts"]  # Date x Tickers

# 4) 저장 (파르켓/CSV 모두)
s_last.to_frame("s").to_parquet("S_last.parquet", engine="pyarrow", index=True)
S_ts.to_parquet("S_ts.parquet", engine="pyarrow", index=True)
s_last.to_frame("s").to_csv("S_last.csv", encoding="utf-8")
S_ts.to_csv("S_ts.csv", encoding="utf-8")

print("[OK] saved: S_last.parquet, S_ts.parquet, S_last.csv, S_ts.csv")
print("s_last head:\n", s_last.head())
print("S_ts tail:\n", S_ts.tail())


# -----------------------------
# Training placeholder (to be completed in next step)
# -----------------------------
# [31~78] Sharpe 최대화 + 거래비용 페널티 학습 루프 (CNN+MHA)
def train_learned_attention_on_fit(
    E_fit: pd.DataFrame,
    R_fit: pd.DataFrame,
    signal_lookback: int = 30,
    hparams: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Sharpe 최대화 + 비용 페널티(회전율/공매도)로 CNN+MHA 모델 학습.
    E_fit: 잔차(피팅 구간), R_fit: 수익률(피팅 구간)
    """
    hp = dict(d_model=32, nhead=4, num_layers=2, conv_kernel=3, dropout=0.1,
              use_allocation_ffn=False, epochs=5, lr=1e-3,
              lam_turn=1e-3, lam_short=1e-3, weight_decay=1e-5, annualize=252)
    if hparams: hp.update(hparams)

    model = SignalAllocationModel(
        d_model=hp["d_model"],
        nhead=hp["nhead"],
        num_layers=hp["num_layers"],
        conv_kernel=hp["conv_kernel"],
        dropout=hp["dropout"],
        use_allocation_ffn=hp["use_allocation_ffn"]
    )
    model.to(DEVICE)


    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

    # 누적잔차 X, 수익 R
    X = np.cumsum(E_fit.to_numpy(dtype=np.float64, copy=False), axis=0)  # (T,N)
    R = R_fit.to_numpy(dtype=np.float64, copy=False)                     # (T,N)
    T, N = X.shape
    L = int(max(3, min(signal_lookback, T)))
    days = list(range(L-1, T-1))  # r_{t+1} 필요하므로 마지막 인덱스 제외

    for epoch in range(hp["epochs"]):
        model.train()
        w_prev = None
        r_list, turn_list, short_list = [], [], []
        for t in days:
            # 윈도 표준화(틱커별) → 모델 → s → L1-정규화 w
            X_tail = X[t-L+1:t+1, :]
            mu = np.nanmean(X_tail, axis=0); sd = np.nanstd(X_tail, axis=0) + 1e-12
            Z = (X_tail - mu[None, :]) / sd[None, :]
            s = model(Z.T)  # (N, L) numpy를 그대로 전달
            
            abs_s = torch.abs(s) + 1e-12
            w = s / abs_s.sum()

            # 다음날 수익 r_{t+1}
            r_next = torch.from_numpy(R[t+1, :].astype(np.float32)).to(DEVICE)

            r_t = torch.sum(w * r_next)
            r_list.append(r_t)

            # 회전율 페널티 (0.5 * L1 변화)
            turn = torch.tensor(0.0) if w_prev is None else 0.5*torch.sum(torch.abs(w - w_prev))
            turn_list.append(turn)

            # 공매도 비중 페널티
            denom = torch.sum(torch.abs(w)) + 1e-12
            short_share = torch.sum(torch.clamp(w, max=0.0).abs()) / denom
            short_list.append(short_share)

            w_prev = w.detach()

        r_tensor = torch.stack(r_list)
        r_mean = torch.mean(r_tensor)
        r_std  = torch.sqrt(torch.var(r_tensor, unbiased=False) + 1e-12)
        sharpe = r_mean / (r_std + 1e-12)  # 일 Sharpe

        loss = -(sharpe * np.sqrt(hp["annualize"])) \
               + hp["lam_turn"]  * torch.mean(torch.stack(turn_list)) \
               + hp["lam_short"] * torch.mean(torch.stack(short_list))

        opt.zero_grad(); loss.backward(); opt.step()

    return {"model": model}


# =============================
# 벡터 집합 ↔ 패널 변환
# =============================
def panel_from_vectors(vectors: List[Tuple[pd.Timestamp, np.ndarray]], tickers: List[str]) -> pd.DataFrame:
    idx = [ts for ts, _ in vectors]
    X = np.vstack([vec for _, vec in vectors]).astype("float64")
    panel = pd.DataFrame(X, index=pd.to_datetime(idx), columns=list(tickers)).sort_index()
    panel = panel.loc[~panel.index.duplicated(keep="last")]
    return panel

# =============================
# PCA & 잔차 & OU & S-score (기존 로직)
# =============================
def _choose_m_from_var_ratio(evr_like, var_target: float, max_m: int) -> int:
    vt = float(var_target)
    if not np.isfinite(vt): return min(max_m, 15)
    vt = max(1e-12, min(vt, 0.999999))
    evr_like = np.asarray(evr_like, dtype=float)
    cum = np.cumsum(evr_like)
    if cum.size == 0: return 1
    total = cum[-1] if cum[-1] != 0 else 1.0
    cum = cum / total
    m = int(np.searchsorted(cum, vt) + 1)
    return max(1, min(m, max_m))

def pca_on_fit_cpu(R_fit: pd.DataFrame, var_target: float | None, n_components: int | None):
    mu_fit = R_fit.mean(0)
    sd_fit = R_fit.std(0, ddof=1)
    keep = sd_fit.replace(0, np.nan).notna()
    R_fit = R_fit.loc[:, keep]
    mu_fit, sd_fit = mu_fit[keep], sd_fit[keep]
    Y_fit = (R_fit - mu_fit) / sd_fit
    Y_np = Y_fit.to_numpy(dtype=np.float64)
    M, N = Y_np.shape
    rho = (Y_np.T @ Y_np) / (M - 1)
    w, V = np.linalg.eigh(rho)
    idx = np.argsort(w)[::-1]; w, V = w[idx], V[:, idx]
    total = w.sum()
    if var_target is not None:
        m = _choose_m_from_var_ratio(w[:min(N, len(w))]/(total+1e-18), var_target, max_m=min(N, len(w)))
    else:
        m = n_components or min(N, 15)
    V_m = V[:, :m]
    return dict(mu=mu_fit, sd=sd_fit, eigvals=w[:m], eigvecs=V_m, expl_ratio=w[:m]/(total+1e-18))

def transform_to_factors_cpu(R_any: pd.DataFrame, mu_fit: pd.Series, sd_fit: pd.Series,
                             eigvecs: np.ndarray, eigvals: np.ndarray | None = None,
                             whiten: bool = False):
    cols = list(mu_fit.index)
    R_any = R_any[cols]
    Y = (R_any - mu_fit) / sd_fit
    F = Y.to_numpy(dtype=np.float64) @ np.asarray(eigvecs, dtype=np.float64)
    if whiten and (eigvals is not None):
        lam = np.asarray(eigvals, dtype=np.float64)
        lam = np.maximum(lam, 1e-12)
        F = F / np.sqrt(lam[None, :])
    F_df = pd.DataFrame(F, index=R_any.index, columns=[f"PC{j+1}" for j in range(eigvecs.shape[1])])
    return F_df

def residuals_regression_from_fit_cpu(R_fit: pd.DataFrame, F_fit: pd.DataFrame,
                                      ridge_alpha: float = 0.0, add_intercept: bool = True):
    R_fit = R_fit.loc[:, sorted(R_fit.columns)]
    X = F_fit.loc[:, sorted(F_fit.columns)].to_numpy(dtype=np.float64, copy=False)
    if add_intercept:
        ones = np.ones((len(F_fit), 1), dtype=np.float64)
        X = np.concatenate([X, ones], axis=1)
        xcols = list(sorted(F_fit.columns)) + ["Intercept"]
    else:
        xcols = list(sorted(F_fit.columns))
    Y = R_fit.to_numpy(dtype=np.float64, copy=False)
    XtX = X.T @ X
    XtY = X.T @ Y
    if ridge_alpha > 0.0:
        reg = np.eye(XtX.shape[0], dtype=np.float64)
        if add_intercept: reg[-1, -1] = 0.0
        XtX = XtX + ridge_alpha * reg
    B = np.linalg.solve(XtX, XtY)
    R_hat = X @ B
    E_fit = Y - R_hat
    B_df = pd.DataFrame(B, index=xcols, columns=R_fit.columns)
    E_fit_df = pd.DataFrame(E_fit, index=R_fit.index, columns=R_fit.columns)
    return B_df, E_fit_df

def residuals_apply_betas_cpu(R_any: pd.DataFrame, F_any: pd.DataFrame, B_df: pd.DataFrame, add_intercept: bool = True):
    R_any = R_any.loc[:, B_df.columns]
    X = F_any.loc[:, [c for c in B_df.index if c != "Intercept"]].to_numpy(dtype=np.float64, copy=False)
    if add_intercept:
        ones = np.ones((len(F_any), 1), dtype=np.float64)
        X = np.concatenate([X, ones], axis=1)
        beta_order = list([c for c in B_df.index])  # includes "Intercept"
    else:
        beta_order = list([c for c in B_df.index if c != "Intercept"])
    B = B_df.loc[beta_order, :].to_numpy(dtype=np.float64, copy=False)
    R_hat = X @ B
    E = R_any.to_numpy(dtype=np.float64) - R_hat
    E_df = pd.DataFrame(E, index=R_any.index, columns=R_any.columns)
    return E_df

def residuals_projection_from_fit_cpu(R_any: pd.DataFrame, eigvecs: np.ndarray,
                                      mu_fit: pd.Series, sd_fit: pd.Series) -> pd.DataFrame:
    cols = list(mu_fit.index)
    R_any = R_any[cols]
    Rc = (R_any - mu_fit)
    Y = Rc / sd_fit
    U = np.asarray(eigvecs, dtype=np.float64)
    YU = Y.to_numpy(dtype=np.float64) @ U
    Y_res = Y.to_numpy(dtype=np.float64) - (YU @ U.T)
    E = Y_res * sd_fit.to_numpy()[None, :]
    return pd.DataFrame(E, index=R_any.index, columns=cols)

def _ou_params_from_X_cpu(X: np.ndarray, annualize: int = 252,
                          zeta_var_floor: float = 1e-8) -> dict:
    # X를 시계열 평균으로 디민 후, 절편 없는 AR(1) 적합
    X0, X1 = X[:-1, :], X[1:, :]
    mu = np.nanmean(X, axis=0)
    x0, x1 = X0 - mu, X1 - mu

    denom = (x0 * x0).sum(0)
    b = np.full(x0.shape[1], np.nan)
    ok = np.isfinite(denom) & (denom > 1e-12)
    b[ok] = (x0[:, ok] * x1[:, ok]).sum(0) / denom[ok]

    resid = x1 - b[None, :] * x0
    zeta_var = np.var(resid, axis=0, ddof=1)

    b = np.where(~np.isfinite(b), 0.99, b)
    b = np.clip(b, 1e-6, 1 - 1e-6)
    zeta_var = np.where(~np.isfinite(zeta_var) | (zeta_var < zeta_var_floor), zeta_var_floor, zeta_var)

    kappa = -np.log(b) * float(annualize)
    denom_eq = np.maximum(1.0 - b**2, 1e-4)
    sigma_eq = np.sqrt(zeta_var / denom_eq)
    return dict(b=b, kappa=kappa, m=mu, sigma_eq=sigma_eq, zeta_var=zeta_var, X_last=X[-1, :])

def sscore_from_residuals_cpu(
    E_ou: pd.DataFrame,
    annualize: int = 252,
    center_m: bool = True,
    kappa_min_days: int | None = 30,
    winsor_eps: float | None = 4.0,
    zeta_var_floor: float = 1e-8,
    sigma_eq_floor_quantile: float | None = 0.05,
    zeta_floor_frac: float = 0.25
) -> dict:
    if len(E_ou) < 5:
        raise ValueError("OU 추정에 최소 5일 이상 필요합니다.")
    E = E_ou.to_numpy(dtype=np.float64, copy=True)

    # 선택적 윈저화(견고화)
    if winsor_eps is not None:
        med = np.nanmedian(E, axis=0)
        mad = np.nanmedian(np.abs(E - med[None, :]), axis=0)
        mad = np.where(mad < 1e-12, 1e-12, mad)
        lo = med - float(winsor_eps) * 1.4826 * mad
        hi = med + float(winsor_eps) * 1.4826 * mad
        np.clip(E, lo[None, :], hi[None, :], out=E)

    # 누적 합 수준에서 OU 적합
    X = np.cumsum(E, axis=0)
    pars = _ou_params_from_X_cpu(X, annualize=annualize, zeta_var_floor=zeta_var_floor)

    m = pars["m"].copy()
    if center_m:
        m = m - np.nanmean(m)

    # 스케일 인지형 floor
    var_E = np.nanvar(E, axis=0, ddof=1)
    z_floor = np.maximum(zeta_var_floor, zeta_floor_frac * var_E)
    zeta_var = np.where(~np.isfinite(pars["zeta_var"]), z_floor, np.maximum(pars["zeta_var"], z_floor))

    denom = np.maximum(1.0 - pars["b"]**2, 1e-4)
    sigma_eq = np.sqrt(zeta_var / denom)

    flags = np.array([""] * E.shape[1], dtype=object)
    if sigma_eq_floor_quantile is not None and 0.0 < sigma_eq_floor_quantile < 0.5:
        q = np.nanquantile(sigma_eq, sigma_eq_floor_quantile)
        s_floor = max(q, 1e-6)
        used = sigma_eq < s_floor
        sigma_eq = np.where(used, s_floor, sigma_eq)
        flags[used] = "sigma_floored"

    s = (pars["X_last"] - m) / sigma_eq

    reasons = np.array([""] * E.shape[1], dtype=object)
    if kappa_min_days is not None and kappa_min_days > 0:
        kappa_min = 252.0 / float(kappa_min_days)
        low_k = pars["kappa"] < kappa_min
        s = np.where(low_k, np.nan, s)
        reasons[low_k] = "filtered:kappa_low"

    bad_sigma = ~np.isfinite(sigma_eq) | (sigma_eq <= 0)
    s = np.where(bad_sigma, np.nan, s)
    reasons[bad_sigma & (reasons=="")] = "nan:sigma_eq_bad"

    bad_num = ~np.isfinite(pars["X_last"]) | ~np.isfinite(m)
    s = np.where(bad_num, np.nan, s)
    reasons[bad_num & (reasons=="")] = "nan:X_or_m_bad"

    half_life_days = 252.0 * np.log(2.0) / np.maximum(pars["kappa"], 1e-12)

    s_ser = pd.Series(s, index=E_ou.columns, name="s")
    params = pd.DataFrame({
        "b": pars["b"], "kappa": pars["kappa"], "half_life_days": half_life_days,
        "m": pars["m"], "sigma_eq": sigma_eq, "zeta_var": zeta_var,
        "X_last": pars["X_last"], "floor_flags": flags, "reason": reasons
    }, index=E_ou.columns)
    return {"s": s_ser, "params": params}

def sscore_attention_from_residuals_cpu(
    E_ou: pd.DataFrame,
    signal_lookback: int = 30,
    center_m: bool = True,
    winsor_eps: Optional[float] = 4.0,
) -> dict:
    """
    잔차 → 누적(잔차-레벨) → 포지셔널 인코딩 → Scaled Dot-Product Self-Attention → 스칼라 s-score.
    - 학습 파라미터 없이(고정형) 동작: q,k는 [표준화된 레벨 + 사인/코사인 PE], v는 표준화된 레벨(z).
    - 출력: {"s": pd.Series(length=N), "params": DataFrame(OU 호환 컬럼 NaN/빈값)}
    """
    if E_ou is None or len(E_ou) < 3:
        raise ValueError("attention s-score 계산에 최소 3일 이상 필요합니다.")

    # 1) 잔차 → 누적(잔차-레벨)
    X = np.cumsum(E_ou.to_numpy(dtype=np.float64, copy=False), axis=0)  # (T,N)
    T, N = X.shape
    L = int(max(3, min(signal_lookback, T)))
    X_tail = X[-L:, :]  # (L,N)

    # 2) 표준화된 레벨(z)
    mu = np.nanmean(X_tail, axis=0)
    sd = np.nanstd(X_tail, axis=0) + 1e-12
    Z = (X_tail - mu[None, :]) / sd[None, :]  # (L,N)

    # 3) 포지셔널 인코딩(사인/코사인), d_pe=8 → 총 16차원
    d_pe = 8
    pos = np.arange(L, dtype=np.float64).reshape(L, 1)  # (L,1)
    div_terms = np.power(10000.0, (2.0 * np.arange(d_pe, dtype=np.float64)) / (2.0 * d_pe))
    angle = pos / div_terms.reshape(1, d_pe)  # (L,d_pe)
    PE = np.concatenate([np.sin(angle), np.cos(angle)], axis=1).astype(np.float64)  # (L,2*d_pe)

    # 4) Self-Attention (단일 헤드)
    d_k = 1 + 2 * d_pe
    s_vals = np.empty(N, dtype=np.float64)
    sqrt_dk = np.sqrt(float(d_k))
    last = L - 1

    for j in range(N):
        z = Z[:, j:j+1]                      # (L,1)
        F = np.concatenate([z, PE], axis=1)  # (L, d_k)
        q = F[last, :]                       # (d_k,)
        logits = (F @ q) / sqrt_dk           # (L,)
        logits = logits - np.max(logits)
        alpha = np.exp(logits); alpha /= (np.sum(alpha) + 1e-12)
        s_raw = float(alpha @ z.reshape(L))
        s_vals[j] = s_raw

    # 5) 단면 정규화 + 옵션 중심화 + 윈저
    s_mean = np.nanmean(s_vals)
    s_std = np.nanstd(s_vals) + 1e-12
    s_vals = (s_vals - s_mean) / s_std
    if center_m:
        s_vals = s_vals - np.nanmean(s_vals)
    if winsor_eps is not None and np.isfinite(winsor_eps):
        s_vals = np.clip(s_vals, -float(winsor_eps), float(winsor_eps))

    s_ser = pd.Series(s_vals, index=E_ou.columns, name="s")

    # OU 진단 호환 스키마 유지(키 에러 방지)
    params = pd.DataFrame({
        "kappa": np.full(N, np.nan),
        "sigma_eq": np.full(N, np.nan),
        "zeta_var": np.full(N, np.nan),
        "reason": np.array([""] * N, dtype=object)
    }, index=E_ou.columns)

    return {"s": s_ser, "params": params}


    # OU 진단 호환 스키마 유지(키 에러 방지)
    params = pd.DataFrame({
        "kappa": np.full(N, np.nan),
        "sigma_eq": np.full(N, np.nan),
        "zeta_var": np.full(N, np.nan),
        "reason": np.array([""] * N, dtype=object)
    }, index=E_ou.columns)

    return {"s": s_ser, "params": params}


# =============================
# Learned Attention Model (CNN + Multihead Transformer) + Allocation FFN
# =============================
class SignalConvTrans(nn.Module):
    def __init__(self, d_model: int = 32, nhead: int = 4, num_layers: int = 2,
                 conv_kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Conv1d(1, d_model, kernel_size=conv_kernel, padding=conv_kernel//2)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True,
                                               dim_feedforward=4*d_model, dropout=dropout, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)  # last token -> scalar s

    def forward(self, x):  # x: (B, L, 1)
        # Conv over time
        x = x.transpose(1, 2)               # (B, 1, L)
        h = self.conv(x)                    # (B, d_model, L)
        h = F.gelu(h)
        h = h.transpose(1, 2)               # (B, L, d_model)
        # Positional encoding (sin/cos)
        B, L, D = h.shape
        pe = self._positional_encoding(L, D, h.device)   # (L, D)
        h = h + pe.unsqueeze(0)
        # Transformer encoder
        h = self.encoder(h)                 # (B, L, d_model)
        h_last = h[:, -1, :]                # (B, d_model)
        h_last = self.norm(h_last)
        s = self.head(h_last).squeeze(-1)   # (B,)
        return s

    @staticmethod
    def _positional_encoding(L, D, device):
        d_pe = D // 2
        pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(1)  # (L,1)
        div = torch.exp(torch.arange(0, d_pe, device=device).float() * (-np.log(10000.0)/d_pe))
        pe_sin = torch.sin(pos * div)  # (L,d_pe)
        pe_cos = torch.cos(pos * div)  # (L,d_pe)
        pe = torch.cat([pe_sin, pe_cos], dim=1)  # (L,2*d_pe) <= D (truncate/pad)
        if pe.shape[1] < D:
            pad = torch.zeros(L, D - pe.shape[1], device=device)
            pe = torch.cat([pe, pad], dim=1)
        elif pe.shape[1] > D:
            pe = pe[:, :D]
        return pe


class AllocationFFN(nn.Module):
    def __init__(self, d_in: int = 1, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, s_vec):  # s_vec: (N,) or (B,N)
        # elementwise mapping; keep shape
        out = self.net(s_vec.unsqueeze(-1)).squeeze(-1)
        return out


class SignalAllocationModel(nn.Module):
    """Wraps signal extractor per ticker per day and optional allocation mapper.
       Forward expects day-batch of sequences for one cross-section.
       Inputs:
         X_day: (N, L) standardized residual levels (per ticker)
       Returns:
         s: (N,) raw scores
    """
    def __init__(self, d_model=32, nhead=4, num_layers=2, conv_kernel=3, dropout=0.1, use_allocation_ffn=False):
        super().__init__()
        self.signal = SignalConvTrans(d_model=d_model, nhead=nhead, num_layers=num_layers,
                                      conv_kernel=conv_kernel, dropout=dropout)
        self.use_allocation_ffn = use_allocation_ffn
        if use_allocation_ffn:
            self.alloc = AllocationFFN(d_in=1, hidden=16)

    def forward(self, X_day):  # X_day: (N, L)
        dev = next(self.parameters()).device

        if isinstance(X_day, np.ndarray):
            x = torch.from_numpy(X_day.astype(np.float32))
        elif torch.is_tensor(X_day):
            x = X_day.float()
        else:
            raise TypeError("Unsupported input type")

        x = x.to(dev).unsqueeze(1)   # (N,1,L)
        s = self.signal(x.transpose(1, 2))
        if self.use_allocation_ffn:
            s = self.alloc(s)
                # 혹시 남아있는 마지막 차원 제거 (안전용)
        s = s.squeeze(-1)
        return s



def rolling_sscore_attention_from_residuals_cpu(
    E_ou: pd.DataFrame,
    signal_lookback: int = 30,
    center_m: bool = True,
    winsor_eps: Optional[float] = 4.0
) -> dict:
    """
    OU 구간 전체 기간에 대해, 각 날짜 t의 최근 L일(잔차-레벨)을 사용해 일별 s-score 벡터를 산출.
    반환:
      - "S_ts": Date x Tickers (각 날짜별 s-score)
      - "params_ts": dict placeholder (호환용)
    """
    if E_ou is None or len(E_ou) < max(3, signal_lookback):
        raise ValueError("rolling attention s-score 계산에 최소 L일 이상 필요합니다.")
    X = np.cumsum(E_ou.to_numpy(dtype=np.float64, copy=False), axis=0)  # (T,N)
    dates = list(E_ou.index)
    T, N = X.shape
    L = int(max(3, min(signal_lookback, T)))
    d_pe = 8
    sqrt_dk = np.sqrt(float(1 + 2 * d_pe))

    rows = []
    row_idx = []
    # t = L-1 ... T-1 (각 t의 윈도: X[t-L+1 : t+1])
    for t in range(L-1, T):
        X_tail = X[t-L+1:t+1, :]                         # (L,N)
        mu = np.nanmean(X_tail, axis=0)
        sd = np.nanstd(X_tail, axis=0) + 1e-12
        Z = (X_tail - mu[None, :]) / sd[None, :]         # (L,N)

        # positional encoding (L,2*d_pe) — 윈도마다 index는 0..L-1로 reset
        pos = np.arange(L, dtype=np.float64).reshape(L, 1)
        div_terms = np.power(10000.0, (2.0 * np.arange(d_pe, dtype=np.float64)) / (2.0 * d_pe))
        angle = pos / div_terms.reshape(1, d_pe)
        PE = np.concatenate([np.sin(angle), np.cos(angle)], axis=1).astype(np.float64)

        s_vals = np.empty(N, dtype=np.float64)
        last = L - 1
        for j in range(N):
            z = Z[:, j:j+1]                              # (L,1)
            F = np.concatenate([z, PE], axis=1)          # (L,d_k)
            q = F[last, :]                               # (d_k,)
            logits = (F @ q) / sqrt_dk                   # (L,)
            logits = logits - np.max(logits)
            alpha = np.exp(logits); alpha /= (np.sum(alpha) + 1e-12)
            s_raw = float(alpha @ z.reshape(L))
            s_vals[j] = s_raw

        # 단면 표준화 + 옵션 중심화 + winsor
        s_mean = np.nanmean(s_vals); s_std = np.nanstd(s_vals) + 1e-12
        s_vals = (s_vals - s_mean) / s_std
        if center_m:
            s_vals = s_vals - np.nanmean(s_vals)
        if winsor_eps is not None and np.isfinite(winsor_eps):
            s_vals = np.clip(s_vals, -float(winsor_eps), float(winsor_eps))

        rows.append(s_vals)
        row_idx.append(dates[t])

    S_ts = pd.DataFrame(rows, index=pd.Index(row_idx, name=E_ou.index.name), columns=E_ou.columns)
    params_ts = dict(info="attention_rolling", L=L, d_pe=d_pe)
    return {"S_ts": S_ts, "params_ts": params_ts}

def rolling_model_scores_from_residuals(
    E_df: pd.DataFrame,
    model: nn.Module,
    signal_lookback: int = 30
) -> pd.DataFrame:
    """학습된 모델로 OOS 전기간 일별 s-score 행렬 생성."""
    X = np.cumsum(E_df.to_numpy(dtype=np.float64, copy=False), axis=0)  # (T,N)
    dates = list(E_df.index)
    T, N = X.shape
    L = int(max(3, min(signal_lookback, T)))
    rows = []; row_idx = []
    model.eval()
    for t in range(L-1, T):
        X_tail = X[t-L+1:t+1, :]
        mu = np.nanmean(X_tail, axis=0); sd = np.nanstd(X_tail, axis=0) + 1e-12
        Z = (X_tail - mu[None, :]) / sd[None, :]
        with torch.no_grad():
            s_t = model(Z.T)  # (N, L)
            s_np = s_t.detach().cpu().numpy().astype(np.float64)  # 넘파이로 내려서 반환
        # 단면 표준화(논문 스타일) 및 중심/윈저는 필요시 추가
        m = np.nanmean(s_np); v = np.nanstd(s_np) + 1e-12
        s_np = (s_np - m) / v
        rows.append(s_np); row_idx.append(dates[t])
    S_ts = pd.DataFrame(rows, index=pd.Index(row_idx, name=E_df.index.name), columns=E_df.columns)
    return S_ts

def model_score_last_from_residuals(
    E_df: pd.DataFrame,
    model: nn.Module,
    signal_lookback: int = 30
) -> pd.Series:
    """학습된 모델로 OOS 구간 '마지막 날짜'의 s-score(Series)만 계산."""
    X = np.cumsum(E_df.to_numpy(dtype=np.float64, copy=False), axis=0)  # (T,N)
    dates = list(E_df.index)
    T, N = X.shape
    L = int(max(3, min(signal_lookback, T)))
    t = T - 1
    X_tail = X[t-L+1:t+1, :]
    mu = np.nanmean(X_tail, axis=0); sd = np.nanstd(X_tail, axis=0) + 1e-12
    Z = (X_tail - mu[None, :]) / sd[None, :]
    model.eval()
    with torch.no_grad():
        s_t = model(Z.T)  # (N, L)
        s_np = s_t.detach().cpu().numpy().astype(np.float64)
    # 단면 표준화
    m = np.nanmean(s_np); v = np.nanstd(s_np) + 1e-12
    s_np = (s_np - m) / v
    return pd.Series(s_np, index=E_df.columns, name="s")


def weights_from_scores_daily(S_ts: pd.DataFrame) -> pd.DataFrame:
    """
    일별 s-score를 L1-정규화 가중치로 변환.
      w_t = s_t / sum(|s_t|);  Σ|w_t| = 1  (롱·숏 균형 보장)
    s_t가 모두 0이거나 NaN이면 0 벡터 반환.
    """
    def to_w(s):
        s = s.astype(float).fillna(0.0)
        denom = np.abs(s).sum()
        if denom <= 1e-12:
            return pd.Series(0.0, index=s.index)
        return s / denom
    W = S_ts.apply(to_w, axis=1)
    W.index.name = S_ts.index.name
    return W
def backtest_longshort_from_scores(R_ou: pd.DataFrame, S_ts: pd.DataFrame) -> dict:
    """
    일별 s-score → 가중치 → 다음날 수익률로 PnL 산출.
    - w_t는 S_ts의 같은 날짜에 정의되며, r_{t+1}에 적용.
    반환: r (Series), W (DataFrame), turnover (Series), short_share (Series)
    """
    # 정렬·교집합
    R = R_ou.loc[S_ts.index.intersection(R_ou.index)].copy()
    S = S_ts.loc[R.index].copy()
    # w_t 계산
    W = weights_from_scores_daily(S)
    # 수익률 정렬 및 시프트 적용
    R_next = R.shift(-1)  # 다음날
    r = (W * R_next).sum(axis=1)
    r = r.dropna()

    # turnover: 0.5 * Σ|w_t - w_{t-1}|
    W_aligned = W.loc[r.index]
    dW = W_aligned.diff().abs().sum(axis=1)
    turnover = 0.5 * dW

    # short_share: Σ|w_t|_{short} / Σ|w_t|
    absW = W_aligned.abs()
    denom = absW.sum(axis=1) + 1e-12
    short_amt = W_aligned.clip(upper=0.0).abs().sum(axis=1)
    short_share = short_amt / denom

    return dict(r=r, W=W_aligned, turnover=turnover, short_share=short_share)
def basic_metrics_annualized(r: pd.Series, annualize: int = 252) -> dict:
    mu_d = float(np.nanmean(r))
    sd_d = float(np.nanstd(r, ddof=1) + 1e-12)
    mu_ann = mu_d * annualize
    sd_ann = sd_d * np.sqrt(annualize)
    sr = mu_ann / (sd_ann if sd_ann > 0 else np.nan)
    return dict(mu_ann=mu_ann, sigma_ann=sd_ann, sharpe=sr)

# =============================
# 파이프라인
# =============================
def pipeline_from_panel(
    panel: pd.DataFrame,
    end_date: Optional[str] = None,           # inclusive
    lookback_fit: int = 120,
    lookback_ou: int = 60,
    var_target: float | None = None,
    n_components: int | None = 8,
    residual_method: str = "regression",      # "projection" or "regression"
    ridge_alpha: float = 1e-3,
    center_m: bool = True,
    kappa_min_days: int | None = 30,
    winsor_eps: Optional[float] = 4.0,
    zeta_var_floor: float = 1e-8,
    sigma_eq_floor_quantile: Optional[float] = 0.05,
    whiten_factors: bool = False,
    sscore_method: str = "attention",
    signal_lookback: int = 30,
    learned_attention_train: bool = True,
    attn_hparams: Optional[Dict[str, Any]] = None,
    do_rolling: bool = False,
    ff_factors: Optional[pd.DataFrame] = None,   # FF8 요인 (선택)
    hold_max_B: int = 30,
    reversal_L: int = 20,
    reversal_q: float = 0.2,
    tc_bps: float = 0.0,                          # 거래비용 (bp)
    borrow_bps: float = 0.0                       # 공매도 비용 (bp)

) -> Dict[str, Any]:


    """
    panel: 가격 패널 (Date x tickers, 결측 이미 ffill/bfill됨)
    """
    # 수익률 계산
    R_all = panel.pct_change(fill_method=None).dropna(how="all").astype("float64")

    if end_date is not None:
        end_dt = pd.to_datetime(end_date)
        R_all = R_all.loc[R_all.index.to_series() <= end_dt]

    window_len = lookback_fit + lookback_ou
    if len(R_all) < window_len:
        raise ValueError(f"가용 일수 {len(R_all)} < 요구 창 {window_len}")

    R_win = R_all.tail(window_len)

    # 윈도우에서 결측 없는 티커만 사용
    complete_cols = R_win.columns[R_win.notna().sum() == window_len]
    R_win = R_win[complete_cols]

    R_fit = R_win.iloc[:lookback_fit, :]
    R_ou  = R_win.iloc[lookback_fit:, :]

    # PCA
    pca = pca_on_fit_cpu(R_fit, var_target=var_target, n_components=n_components)
    V = pca["eigvecs"]; mu_fit = pca["mu"]; sd_fit = pca["sd"]; eigvals = pca["eigvals"]

    # 요인
    F_fit = transform_to_factors_cpu(R_fit, mu_fit, sd_fit, V, eigvals=eigvals, whiten=whiten_factors)
    F_ou  = transform_to_factors_cpu(R_ou,  mu_fit, sd_fit, V, eigvals=eigvals, whiten=whiten_factors)

    # 잔차
    if residual_method == "projection":
        E_ou = residuals_projection_from_fit_cpu(R_ou, V, mu_fit, sd_fit)
        B_df = None
    elif residual_method == "regression":
        B_df, _E_fit = residuals_regression_from_fit_cpu(R_fit, F_fit, ridge_alpha=ridge_alpha, add_intercept=True)
        E_ou = residuals_apply_betas_cpu(R_ou, F_ou, B_df, add_intercept=True)
    else:
        raise ValueError("residual_method must be 'projection' or 'regression'")

    print(E_ou)

    # OU + S-score
    # S-score (attention or OU)
    # [555~586] 어텐션 분기 (학습 켜짐/꺼짐)
    if sscore_method == "attention":
            if learned_attention_train:
                # 1) E_fit 산출 (회귀면 _E_fit, 투영이면 fit잔차 재계산)
                if residual_method == "regression":
                    E_fit_train = _E_fit
                else:
                    E_fit_train = residuals_projection_from_fit_cpu(R_fit, V, mu_fit, sd_fit)

                # 2) 학습
                train_out = train_learned_attention_on_fit(E_fit_train, R_fit,
                                                        signal_lookback=signal_lookback,
                                                        hparams=attn_hparams)
                model = train_out["model"]

                # 3) OOS 롤링 추론 (학습 모델)
                s_last = model_score_last_from_residuals(E_ou, model, signal_lookback=signal_lookback)
                S_ts = None

                # 4) 백테스트/지표
                bt = backtest_longshort_from_scores(R_ou, S_ts)
                r_ts, W_ts = bt["r"], bt["W"]
                turnover, short_share = bt["turnover"], bt["short_share"]
                metrics = basic_metrics_annualized(r_ts)

                # 5) 단일 시점 s (마지막 날) — 기존 out 스키마 호환
                params = pd.DataFrame({
                    "kappa": np.full(S_ts.shape[1], np.nan),
                    "sigma_eq": np.full(S_ts.shape[1], np.nan),
                    "zeta_var": np.full(S_ts.shape[1], np.nan),
                    "reason": np.array([""] * S_ts.shape[1], dtype=object)
                }, index=S_ts.columns)
                S = {"s": s_last, "params": params}
            else:
                # 비학습(고정형) 어텐션
                S = sscore_attention_from_residuals_cpu(
                    E_ou, signal_lookback=signal_lookback, center_m=center_m, winsor_eps=winsor_eps
                )


    elif sscore_method == "ou":
        S = sscore_from_residuals_cpu(
            E_ou, center_m=center_m, kappa_min_days=kappa_min_days,
            winsor_eps=winsor_eps, zeta_var_floor=zeta_var_floor,
            sigma_eq_floor_quantile=sigma_eq_floor_quantile
        )
    else:
        raise ValueError("sscore_method must be 'attention' or 'ou'")

    # (옵션) 롤링 어텐션 s-score → 가중치 → PnL/지표
    S_ts = None; metrics = None; turnover = None; short_share = None; W_ts = None; r_ts = None
    if (sscore_method == "attention") and do_rolling and not learned_attention_train:
        roll = rolling_sscore_attention_from_residuals_cpu(
            E_ou,
            signal_lookback=signal_lookback,
            center_m=center_m,
            winsor_eps=winsor_eps
        )
        S_ts = roll["S_ts"]
        bt = backtest_longshort_from_scores(R_ou, S_ts)
        r_ts = bt["r"]; W_ts = bt["W"]
        turnover = bt["turnover"]; short_share = bt["short_share"]
        metrics = basic_metrics_annualized(r_ts) if len(r_ts) else None

    out = {
        "R_fit": R_fit, "R_ou": R_ou,
        "mu_fit": mu_fit, "sd_fit": sd_fit,
        "eigvals": eigvals, "eigvecs": V, "expl_ratio": pca["expl_ratio"],
        "F_fit": F_fit, "F_ou": F_ou, "E_ou": E_ou,
        "S": S["s"], "OU_params": S["params"],
        "betas": B_df,
        "S_ts": locals().get("S_ts"),
        "W_ts": locals().get("W_ts"),
        "pnl": locals().get("r_ts"),
        "metrics": locals().get("metrics"),
        "turnover": locals().get("turnover"),
        "short_share": locals().get("short_share"),
        "metrics_net": locals().get("metrics_net"),     # 비용 반영 지표
        "hold_curve": locals().get("hold_curve"),       # B=1..30 성과 곡선
        "rev_baseline": locals().get("rev"),            # 단순 리버설 결과 dict
        "weight_hist": locals().get("weight_hist"),     # 히스토그램 데이터
        "ff8": locals().get("ff8")                      # FF8 회귀 결과 dict (옵션)

    }

    return out

def pipeline_from_vectors(
    vectors: List[Tuple[pd.Timestamp, np.ndarray]],
    tickers: List[str],
    **kwargs
) -> Dict[str, Any]:
    panel = panel_from_vectors(vectors, tickers)
    return pipeline_from_panel(panel, **kwargs)

# # -----------------------------
# # __main__ 예시
# -----------------------------

# ========= GCP/Colab용: 잔차 파르켓에서 바로 s-score 산출 =========
def train_scores_from_parquet(
    parquet_path: str = "E_ou.parquet",
    out_last_path: str = "S_last.parquet",
    out_roll_path: str = "S_ts.parquet",
    signal_lookback: int = 30,
    center_m: bool = True,
    winsor_eps: float = 4.0
) -> dict:
    """
    동일 루트에 있는 E_ou.parquet(Date x Tickers)를 읽어
    - 마지막 날짜 s-score (Series)
    - 전 기간 롤링 s-score (DataFrame)
    를 산출·저장한다.
    """
    import pandas as pd
    E_ou = pd.read_parquet(parquet_path)  # Date x Tickers

    attn_last = sscore_attention_from_residuals_cpu(
        E_ou, signal_lookback=signal_lookback, center_m=center_m, winsor_eps=winsor_eps
    )
    s_last = attn_last["s"]

    roll = rolling_sscore_attention_from_residuals_cpu(
        E_ou, signal_lookback=signal_lookback, center_m=center_m, winsor_eps=winsor_eps
    )
    S_ts = roll["S_ts"]

    # 저장
    s_last.to_frame("s").to_parquet(out_last_path, engine="pyarrow", index=True)
    S_ts.to_parquet(out_roll_path, engine="pyarrow", index=True)

    return {"s_last": s_last, "S_ts": S_ts}


def main_from_parquet():
    out = train_scores_from_parquet(
        parquet_path="E_ou.parquet",
        out_last_path="S_last.parquet",
        out_roll_path="S_ts.parquet",
        signal_lookback=30,
        center_m=True,
        winsor_eps=4.0
    )
    print("[OK] saved: S_last.parquet, S_ts.parquet")
    print("s_last head:\n", out["s_last"].head())
    print("S_ts tail:\n", out["S_ts"].tail())


# --- 파르켓 전용 __main__ (불필요한 부가 코드 제거) ---
if __name__ == "__main__":
    main_from_parquet()


if __name__ == "__main__":
    import pandas as pd

    # === 0) 설정 ===
    residual_method = "regression"   # "projection" 으로 바꾸면 투영 방식 잔차
    out_parquet     = "E_ou.parquet" # 저장 경로

    # === 1) 패널 로드 ===
    panel, tickers, vectors = build_price_panel_from_zip(
        zip_path="per_ticker_raw1.zip",
        extract_dir="per_ticker_data",
        date_min="2000-01-01",
        date_max="2016-12-31",
        do_ffill=True,
        do_bfill=True,
        save_parquet_path=None
    )

    # === 2) 수익률 윈도 추출 ===
    lookback_fit = 120
    lookback_ou  = 60
    R_all = panel.pct_change(fill_method=None).dropna(how="all").astype("float64")
    R_win = R_all.tail(lookback_fit + lookback_ou)
    complete_cols = R_win.columns[R_win.notna().sum() == (lookback_fit + lookback_ou)]
    R_win = R_win[complete_cols]
    R_fit = R_win.iloc[:lookback_fit, :]
    R_ou  = R_win.iloc[lookback_fit:, :]

    # === 3) PCA → 요인 ===
    pca = pca_on_fit_cpu(R_fit, var_target=None, n_components=8)
    V, mu_fit, sd_fit, eigvals = pca["eigvecs"], pca["mu"], pca["sd"], pca["eigvals"]  # :contentReference[oaicite:1]{index=1}
    F_fit = transform_to_factors_cpu(R_fit, mu_fit, sd_fit, V, eigvals=eigvals, whiten=False)  # :contentReference[oaicite:2]{index=2}
    F_ou  = transform_to_factors_cpu(R_ou,  mu_fit, sd_fit, V, eigvals=eigvals, whiten=False)

    # === 4) 잔차 계산(분기) ===
    if residual_method == "projection":
        E_ou = residuals_projection_from_fit_cpu(R_ou, V, mu_fit, sd_fit)  # :contentReference[oaicite:3]{index=3}
    elif residual_method == "regression":
        B_df, _E_fit = residuals_regression_from_fit_cpu(
            R_fit, F_fit, ridge_alpha=1e-3, add_intercept=True
        )  # :contentReference[oaicite:4]{index=4}
        E_ou = residuals_apply_betas_cpu(R_ou, F_ou, B_df, add_intercept=True)  # :contentReference[oaicite:5]{index=5}
    else:
        raise ValueError("residual_method must be 'projection' or 'regression'")

    # === 5) 콘솔 출력 & 파르켓 저장 ===
    print(E_ou)  # 길면 .tail() 로 바꿔도 됨
    E_ou.to_parquet(out_parquet, engine="pyarrow", index=True)
    print(f"[OK] residuals saved -> {out_parquet}")

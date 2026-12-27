from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="LadderWealth AI API", version="0.2.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)

CACHE: Dict[str, tuple[float, dict]] = {}
CACHE_TTL = int(os.getenv("QUOTE_CACHE_SECONDS", "300"))
PROVIDER_NAME = "Yahoo Finance 일봉/지연 데이터 · Render API (실시간 보장 안 됨)"


def market_for(symbol: str) -> str:
    return "KR" if symbol.upper().endswith((".KS", ".KQ")) else "US"


def normalize_symbol(raw: str) -> str:
    sym = raw.strip().upper()
    if len(sym) == 6 and sym.isdigit():
        return sym + ".KS"
    return sym


def fetch_history(symbol: str) -> dict:
    now = time.time()
    cached = CACHE.get("hist:" + symbol)
    if cached and now - cached[0] < CACHE_TTL:
        return cached[1]

    params = {"range": "2y", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = None
    last_exc = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            url = f"https://{host}/v8/finance/chart/{symbol}"
            r = requests.get(url, params=params, headers=headers, timeout=10)
            resp = r
            if r.status_code != 429:
                break
        except Exception as exc:
            last_exc = exc

    if resp is None:
        raise HTTPException(502, f"시세 제공자 조회 실패: {last_exc}")
    if resp.status_code == 404:
        raise HTTPException(404, "종목 데이터를 찾지 못했습니다. 티커를 확인해 주세요. 국내 코스피는 .KS, 코스닥은 .KQ를 붙여 주세요.")
    if resp.status_code != 200:
        raise HTTPException(502, f"시세 제공자 응답 오류 ({resp.status_code})")

    data = resp.json()
    chart = data.get("chart") or {}
    error = chart.get("error")
    if error:
        raise HTTPException(404, error.get("description") or "종목 데이터를 찾지 못했습니다.")
    results = chart.get("result") or []
    if not results:
        raise HTTPException(404, "종목 데이터가 비어 있습니다. 티커를 확인해 주세요.")

    res = results[0]
    meta = res.get("meta") or {}
    timestamps = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    dates, c_vals, v_vals = [], [], []
    for i, ts in enumerate(timestamps):
        if i >= len(closes):
            continue
        c = closes[i]
        if c is None or (isinstance(c, float) and (math.isnan(c) or math.isinf(c))):
            continue
        v = volumes[i] if i < len(volumes) and volumes[i] is not None else 0.0
        dt = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        dates.append(dt)
        c_vals.append(float(c))
        v_vals.append(float(v))

    if len(c_vals) < 120:
        raise HTTPException(422, "학습 가능한 과거 데이터가 부족합니다. (최소 120거래일 필요)")

    payload = {
        "dates": dates,
        "close": c_vals,
        "volume": v_vals,
        "currency": meta.get("currency") or ("KRW" if market_for(symbol) == "KR" else "USD"),
        "short_name": meta.get("shortName") or meta.get("longName") or symbol,
    }
    CACHE["hist:" + symbol] = (now, payload)
    return payload


def _rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) < window:
        return out
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out


def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=float)
    for i in range(window - 1, len(arr)):
        seg = arr[i - window + 1 : i + 1]
        out[i] = float(np.std(seg, ddof=1)) if window > 1 else 0.0
    return out


def build_features(close_arr: np.ndarray, vol_arr: np.ndarray):
    n = len(close_arr)
    ret1 = np.full(n, np.nan)
    ret2 = np.full(n, np.nan)
    ret5 = np.full(n, np.nan)
    ret10 = np.full(n, np.nan)

    ret1[1:] = close_arr[1:] / close_arr[:-1] - 1.0
    ret2[2:] = close_arr[2:] / close_arr[:-2] - 1.0
    ret5[5:] = close_arr[5:] / close_arr[:-5] - 1.0
    ret10[10:] = close_arr[10:] / close_arr[:-10] - 1.0

    safe_ret1 = np.where(np.isnan(ret1), 0.0, ret1)
    vol5 = _rolling_std(safe_ret1, 5)
    vol5[:5] = np.nan
    vol20 = _rolling_std(safe_ret1, 20)
    vol20[:20] = np.nan

    sma5 = _rolling_mean(close_arr, 5)
    sma20 = _rolling_mean(close_arr, 20)
    sma50 = _rolling_mean(close_arr, 50)
    sma5_gap = close_arr / np.where(sma5 == 0, np.nan, sma5) - 1.0
    sma20_gap = close_arr / np.where(sma20 == 0, np.nan, sma20) - 1.0
    sma50_gap = close_arr / np.where(sma50 == 0, np.nan, sma50) - 1.0

    diff = np.diff(close_arr, prepend=close_arr[0])
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    avg_gain = _rolling_mean(gain, 14)
    avg_loss = _rolling_mean(loss, 14)
    rs = avg_gain / np.where(avg_loss == 0, np.nan, avg_loss)
    rsi14 = 100.0 - 100.0 / (1.0 + rs)
    rsi14[:14] = np.nan

    v_mean = _rolling_mean(vol_arr, 20)
    v_std = _rolling_std(vol_arr, 20)
    vol_z = np.where((v_std == 0) | np.isnan(v_std), 0.0, (vol_arr - v_mean) / v_std)
    vol_z[:20] = np.nan

    X = np.column_stack(
        [ret1, ret2, ret5, ret10, vol5, vol20, sma5_gap, sma20_gap, sma50_gap, rsi14, vol_z]
    )
    X[~np.isfinite(X)] = np.nan
    return X, safe_ret1


def _fit_ridge(X_train: np.ndarray, y_train: np.ndarray, alpha: float = 25.0):
    mu = np.mean(X_train, axis=0)
    sigma = np.std(X_train, axis=0)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    Xs = (X_train - mu) / sigma
    Xd = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    reg = np.eye(Xd.shape[1]) * alpha
    reg[0, 0] = 0.0
    w = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y_train)
    return mu, sigma, w


def _predict_ridge(X_in: np.ndarray, mu: np.ndarray, sigma: np.ndarray, w: np.ndarray) -> np.ndarray:
    Xs = (X_in - mu) / sigma
    Xd = np.hstack([np.ones((Xs.shape[0], 1)), Xs])
    return Xd @ w


def train_forecast(X: np.ndarray, close_arr: np.ndarray, ret1_arr: np.ndarray, horizon: int) -> dict:
    n = len(close_arr)
    target = np.full(n, np.nan)
    target[: n - horizon] = close_arr[horizon:] / close_arr[: n - horizon] - 1.0

    valid_mask = np.all(np.isfinite(X), axis=1) & np.isfinite(target)
    idx = np.where(valid_mask)[0]
    if len(idx) < 60:
        raise HTTPException(422, "학습 가능한 과거 데이터가 부족합니다.")

    Xv = X[idx]
    yv = target[idx]
    split = max(int(len(Xv) * 0.8), len(Xv) - 180)
    split = min(split, len(Xv) - 20)

    mu, sigma, w = _fit_ridge(Xv[:split], yv[:split], alpha=25.0)
    test_pred = _predict_ridge(Xv[split:], mu, sigma, w)
    actual = yv[split:]

    mae = float(np.mean(np.abs(actual - test_pred)))
    directional = float(np.mean(np.sign(actual) == np.sign(test_pred)))

    mu_f, sigma_f, w_f = _fit_ridge(Xv, yv, alpha=25.0)
    latest_valid = np.where(np.all(np.isfinite(X), axis=1))[0]
    latest_x = X[latest_valid[-1] : latest_valid[-1] + 1]
    raw_pred = float(_predict_ridge(latest_x, mu_f, sigma_f, w_f)[0])

    recent_vol = float(np.std(ret1_arr[-60:], ddof=1)) if len(ret1_arr) >= 20 else 0.02
    if recent_vol <= 0 or not math.isfinite(recent_vol):
        recent_vol = 0.02
    max_abs = recent_vol * math.sqrt(horizon) * 2.5
    pred_ret = max(-max_abs, min(max_abs, raw_pred))

    current = float(close_arr[-1])
    spread = max(recent_vol * math.sqrt(horizon) * 1.28, mae)
    median = current * (1.0 + pred_ret)
    low = max(0.0, current * (1.0 + pred_ret - spread))
    high = current * (1.0 + pred_ret + spread)

    residual = actual - test_pred
    res_sigma = float(np.std(residual, ddof=1)) if len(residual) > 2 else recent_vol * math.sqrt(horizon)
    z = pred_ret / max(res_sigma, 1e-6)
    up_prob = float(0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))

    return {
        "median": round(median, 2),
        "low": round(low, 2),
        "high": round(high, 2),
        "up_probability": round(min(99.0, max(1.0, up_prob * 100.0)), 1),
        "expected_return_pct": round(pred_ret * 100.0, 2),
        "validation": {
            "mae": round(mae * 100.0, 3),
            "directional_accuracy": round(directional, 4),
            "samples": int(len(actual)),
        },
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "provider": PROVIDER_NAME,
        "as_of": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/analyze/{symbol}")
def analyze(symbol: str) -> Dict[str, Any]:
    sym = normalize_symbol(symbol)
    if not sym or len(sym) > 20 or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-^=" for c in sym):
        raise HTTPException(400, "올바르지 않은 티커입니다.")

    hist = fetch_history(sym)
    dates = hist["dates"]
    close_arr = np.array(hist["close"], dtype=float)
    vol_arr = np.array(hist["volume"], dtype=float)

    if len(close_arr) < 120:
        raise HTTPException(422, "최소 120 거래일의 데이터가 필요합니다.")

    X, ret1_arr = build_features(close_arr, vol_arr)
    forecasts = {
        "1": train_forecast(X, close_arr, ret1_arr, 1),
        "7": train_forecast(X, close_arr, ret1_arr, 5),
        "30": train_forecast(X, close_arr, ret1_arr, 21),
    }

    current = float(close_arr[-1])
    prev = float(close_arr[-2])
    market = market_for(sym)
    currency = hist.get("currency") or ("KRW" if market == "KR" else "USD")
    chart = [
        {"date": dates[i], "close": round(float(close_arr[i]), 2)}
        for i in range(max(0, len(close_arr) - 60), len(close_arr))
    ]
    validation = {
        "directional_accuracy": round(
            float(np.mean([forecasts[k]["validation"]["directional_accuracy"] for k in forecasts])), 4
        ),
        "mae": round(
            float(np.mean([forecasts[k]["validation"]["mae"] for k in forecasts])), 3
        ),
        "samples": int(min(forecasts[k]["validation"]["samples"] for k in forecasts)),
    }

    return {
        "symbol": sym,
        "name": hist.get("short_name") or sym,
        "market": market,
        "currency": currency,
        "last_price": round(current, 2),
        "change_pct": round((current / prev - 1.0) * 100.0, 2),
        "as_of": f"{dates[-1]} (일봉 기준)",
        "quote_status": "지연/종가 데이터",
        "forecasts": forecasts,
        "validation": validation,
        "chart": chart,
        "model": "Ridge 회귀 · 기술지표(RSI·이평선·변동성·수익률)",
        "disclaimer": "통계적 추정이며 미래 가격을 보장하지 않습니다. 투자 판단의 단독 근거로 사용하지 마세요.",
    }

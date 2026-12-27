from __future__ import annotations
import os, math, time
from datetime import datetime, timezone
from typing import Dict, Any
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

app = FastAPI(title="LadderWealth AI API", version="0.1.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET"], allow_headers=["*"])
CACHE: Dict[str, tuple[float, dict]] = {}
CACHE_TTL = int(os.getenv("QUOTE_CACHE_SECONDS", "300"))
FEATURES = ["ret1", "ret2", "ret5", "ret10", "vol5", "vol20", "sma5_gap", "sma20_gap", "sma50_gap", "rsi14", "volume_z"]

def market_for(symbol: str) -> str:
    return "KR" if symbol.upper().endswith((".KS", ".KQ")) else "US"

def fetch_history(symbol: str) -> pd.DataFrame:
    now = time.time()
    cached = CACHE.get("hist:" + symbol)
    if cached and now - cached[0] < CACHE_TTL:
        return cached[1]["df"].copy()
    try:
        df = yf.download(symbol, period="5y", interval="1d", auto_adjust=True, progress=False, threads=False)
    except Exception as exc:
        raise HTTPException(502, f"시세 제공자 조회 실패: {exc}")
    if df is None or df.empty:
        raise HTTPException(404, "종목 데이터를 찾지 못했습니다. 티커를 확인해 주세요. 국내 코스피는 .KS, 코스닥은 .KQ를 붙여 주세요.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    required = {"Close", "High", "Low", "Volume"}
    if not required.issubset(set(df.columns)):
        raise HTTPException(502, "데이터 공급자의 응답 형식이 예상과 다릅니다.")
    df = df.dropna(subset=["Close"]).copy()
    CACHE["hist:" + symbol] = (now, {"df": df.copy()})
    return df

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"].astype(float); v = df["Volume"].astype(float)
    f = pd.DataFrame(index=df.index)
    for n in [1,2,5,10]: f[f"ret{n}"] = c.pct_change(n)
    r = c.pct_change()
    f["vol5"] = r.rolling(5).std(); f["vol20"] = r.rolling(20).std()
    for n in [5,20,50]: f[f"sma{n}_gap"] = c / c.rolling(n).mean() - 1
    delta = c.diff(); gain = delta.clip(lower=0).rolling(14).mean(); loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan); f["rsi14"] = 100 - 100/(1+rs)
    f["volume_z"] = (v-v.rolling(20).mean()) / v.rolling(20).std().replace(0,np.nan)
    return f.replace([np.inf,-np.inf],np.nan)

def train_forecast(df: pd.DataFrame, horizon: int) -> dict:
    features = make_features(df)
    target = df["Close"].shift(-horizon) / df["Close"] - 1
    data = features.join(target.rename("target")).dropna()
    if len(data) < 180:
        raise HTTPException(422, "학습 가능한 과거 데이터가 부족합니다.")
    X, y = data[FEATURES], data["target"]
    split = max(int(len(data)*0.8), len(data)-250)
    split = min(split, len(data)-30)
    model = RandomForestRegressor(n_estimators=350, max_depth=5, min_samples_leaf=5, max_features=0.8, random_state=42, n_jobs=-1)
    model.fit(X.iloc[:split], y.iloc[:split])
    test_pred = model.predict(X.iloc[split:])
    actual = y.iloc[split:].to_numpy()
    mae = float(mean_absolute_error(actual, test_pred))
    directional = float(np.mean(np.sign(actual) == np.sign(test_pred)))
    # Refit on all available labeled history, then predict from the latest complete feature row.
    final_model = RandomForestRegressor(n_estimators=350, max_depth=5, min_samples_leaf=5, max_features=0.8, random_state=42, n_jobs=-1)
    final_model.fit(X, y)
    latest_features = features.dropna().iloc[[-1]][FEATURES]
    predicted_return = float(final_model.predict(latest_features)[0])
    current = float(df["Close"].iloc[-1])
    recent_vol = float(df["Close"].pct_change().dropna().tail(60).std() or 0.02)
    spread = max(recent_vol * math.sqrt(horizon) * 1.28, mae)
    median = current * (1 + predicted_return)
    low = max(0.0, current * (1 + predicted_return - spread))
    high = current * (1 + predicted_return + spread)
    # Probability estimate from the out-of-sample prediction errors; not a calibrated guarantee.
    residual = actual - test_pred
    sigma = float(np.std(residual)) if len(residual) else recent_vol * math.sqrt(horizon)
    z = predicted_return / max(sigma, 1e-6)
    up_prob = float(0.5 * (1 + math.erf(z / math.sqrt(2))))
    return {"median": median, "low": low, "high": high, "up_probability": min(99.0,max(1.0,up_prob*100)), "expected_return_pct": predicted_return*100,
            "validation": {"mae": mae*100, "directional_accuracy": directional, "samples": int(len(actual))}}

@app.get("/api/health")
def health():
    return {"status":"ok", "provider":"Yahoo Finance via yfinance (지연·비공식 데이터; 실시간 보장 안 됨)", "as_of":datetime.now(timezone.utc).isoformat()}

@app.get("/api/analyze/{symbol}")
def analyze(symbol: str) -> Dict[str, Any]:
    symbol = symbol.strip().upper()
    if not symbol or len(symbol) > 20 or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-^=" for c in symbol):
        raise HTTPException(400, "올바르지 않은 티커입니다.")
    df = fetch_history(symbol)
    if len(df) < 220: raise HTTPException(422, "최소 220 거래일의 데이터가 필요합니다.")
    current = float(df["Close"].iloc[-1]); prev = float(df["Close"].iloc[-2])
    forecasts = {str(h): train_forecast(df, h) for h in (1,5,21)}
    currency = "KRW" if market_for(symbol)=="KR" else "USD"
    chart = [{"date":idx.strftime("%Y-%m-%d"),"close":float(row["Close"])} for idx,row in df.tail(60).iterrows()]
    # aggregate validation indicators are reported separately for each forecast horizon.
    validation = {"directional_accuracy":float(np.mean([forecasts[k]["validation"]["directional_accuracy"] for k in forecasts])),
                  "mae":float(np.mean([forecasts[k]["validation"]["mae"] for k in forecasts])),
                  "samples":min(forecasts[k]["validation"]["samples"] for k in forecasts)}
    return {"symbol":symbol,"market":market_for(symbol),"currency":currency,"last_price":current,"change_pct":(current/prev-1)*100,
            "as_of":df.index[-1].strftime("%Y-%m-%d")+" (일봉 기준)","quote_status":"지연/종가 데이터","forecasts":{"1":forecasts["1"],"7":forecasts["5"],"30":forecasts["21"]},
            "validation":validation,"chart":chart,"model":"RandomForestRegressor · 기술지표 + 수익률 피처","disclaimer":"통계적 추정이며 투자 조언이 아닙니다."}

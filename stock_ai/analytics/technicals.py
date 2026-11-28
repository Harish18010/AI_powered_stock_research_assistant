from __future__ import annotations

import numpy as np
import pandas as pd

from ..facts import FactSheet


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    up, down = delta.clip(lower=0), -delta.clip(upper=0)
    au = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    ad = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = au / ad.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(ad != 0, 100.0)


def macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = ema(s, fast) - ema(s, slow)
    sig = ema(line, signal)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(s: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid, sd = sma(s, n), s.rolling(n, min_periods=n).std()
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})


def max_drawdown(s: pd.Series) -> float:
    if s.empty:
        return float("nan")
    return float((s / s.cummax() - 1).min())


def annualised_vol(s: pd.Series, window: int = 252) -> float:
    r = np.log(s / s.shift(1)).dropna().tail(window)
    return float(r.std() * np.sqrt(252)) if len(r) > 20 else float("nan")


def add_indicator_columns(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    c = df["Close"]
    df["SMA20"], df["SMA50"], df["SMA200"] = sma(c, 20), sma(c, 50), sma(c, 200)
    df["RSI14"] = rsi(c)
    m = macd(c)
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = m["macd"], m["signal"], m["hist"]
    b = bollinger(c)
    df["BB_upper"], df["BB_lower"] = b["upper"], b["lower"]
    return df


def compute_technicals(prices: pd.DataFrame) -> dict:
    c = prices["Close"].dropna()
    t: dict = {"last": float(c.iloc[-1]), "asof": c.index[-1]}
    ind = add_indicator_columns(prices)
    last = ind.iloc[-1]
    for k in ("SMA20", "SMA50", "SMA200", "RSI14", "MACD", "MACD_signal", "MACD_hist"):
        v = last[k]
        t[k.lower()] = None if pd.isna(v) else float(v)

    def ret(days: int):
        return float(c.iloc[-1] / c.iloc[-1 - days] - 1) if len(c) > days else None

    t["ret_1m"], t["ret_3m"], t["ret_6m"], t["ret_1y"] = ret(21), ret(63), ret(126), ret(252)
    y = c.tail(252)
    t["high_52w"], t["low_52w"] = float(y.max()), float(y.min())
    t["pct_from_high"] = float(c.iloc[-1] / y.max() - 1)
    t["volatility_1y"] = annualised_vol(c)
    t["max_drawdown_1y"] = max_drawdown(y)

    signals = []
    if t["sma50"] and t["sma200"]:
        signals.append("50-day average is above the 200-day average (bullish trend structure)"
                       if t["sma50"] > t["sma200"] else
                       "50-day average is below the 200-day average (bearish trend structure)")
    if t["sma200"]:
        signals.append("price is above its 200-day average" if t["last"] > t["sma200"]
                       else "price is below its 200-day average")
    if t["rsi14"] is not None:
        zone = "overbought (above 70)" if t["rsi14"] > 70 else "oversold (below 30)" if t["rsi14"] < 30 else "neutral (30 to 70)"
        signals.append(f"RSI is in the {zone} zone")
    if t["macd"] is not None and t["macd_signal"] is not None:
        signals.append("MACD is above its signal line (positive momentum)" if t["macd"] > t["macd_signal"]
                       else "MACD is below its signal line (negative momentum)")
    t["signals"] = signals
    return t


def add_technical_facts(sheet: FactSheet, t: dict) -> None:
    pct, num = sheet.pct, sheet.num
    g = "Technicals and price trend"
    sheet.add("sma50", g, "50-day moving average", t["sma50"], num(t["sma50"], 2))
    sheet.add("sma200", g, "200-day moving average", t["sma200"], num(t["sma200"], 2))
    sheet.add("rsi14", g, "RSI (14)", t["rsi14"], num(t["rsi14"], 1))
    sheet.add("macd_hist", g, "MACD histogram", t["macd_hist"], num(t["macd_hist"], 3))
    sheet.add("ret_1m", g, "Return 1 month", t["ret_1m"], pct(t["ret_1m"], True))
    sheet.add("ret_3m", g, "Return 3 months", t["ret_3m"], pct(t["ret_3m"], True))
    sheet.add("ret_6m", g, "Return 6 months", t["ret_6m"], pct(t["ret_6m"], True))
    sheet.add("ret_1y", g, "Return 1 year", t["ret_1y"], pct(t["ret_1y"], True))
    sheet.add("high_52w", g, "52-week high", t["high_52w"], num(t["high_52w"], 2))
    sheet.add("low_52w", g, "52-week low", t["low_52w"], num(t["low_52w"], 2))
    sheet.add("pct_from_high", g, "Distance from 52-week high", t["pct_from_high"], pct(t["pct_from_high"], True))
    sheet.add("volatility_1y", g, "Annualised volatility (1y)", t["volatility_1y"], pct(t["volatility_1y"]))
    sheet.add("max_drawdown_1y", g, "Maximum drawdown (1y)", t["max_drawdown_1y"], pct(t["max_drawdown_1y"], True))
    for i, s in enumerate(t["signals"]):
        sheet.add(f"signal_{i}", g, "Technical signal", 1.0, s)

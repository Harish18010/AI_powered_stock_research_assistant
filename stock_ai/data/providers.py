from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config


class DataUnavailable(RuntimeError):
    pass


@dataclass
class CompanyData:
    ticker: str
    name: str
    currency: str
    info: dict
    prices: pd.DataFrame
    income: pd.DataFrame
    balance: pd.DataFrame
    cashflow: pd.DataFrame
    q_income: pd.DataFrame
    news: list[dict] = field(default_factory=list)
    source: str = "Yahoo Finance (via yfinance)"
    is_demo: bool = False


def row(df: pd.DataFrame, names: list[str], col: int = 0) -> float | None:
    if df is None or df.empty or col >= df.shape[1]:
        return None
    idx = {str(i).strip().lower(): i for i in df.index}
    for n in names:
        key = idx.get(n.lower())
        if key is not None:
            v = df.iloc[:, col][key]
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if not np.isnan(v):
                return v
    return None


def period_label(df: pd.DataFrame, col: int, quarterly: bool = False) -> str:
    if df is None or df.empty or col >= df.shape[1]:
        return "n/a"
    ts = pd.Timestamp(df.columns[col])
    return ts.strftime("%b %Y") if quarterly else f"FY ending {ts.strftime('%b %Y')}"


class YFinanceProvider:
    def fetch(self, ticker: str) -> CompanyData:
        import yfinance as yf

        t = yf.Ticker(ticker)
        prices = self._retry(lambda: t.history(period="2y", auto_adjust=False))
        if prices is None or prices.empty:
            raise DataUnavailable(
                f"No price data for '{ticker}'. Check the symbol (NSE: RELIANCE, TCS; BSE: add .BO) "
                "and that this machine can reach Yahoo Finance."
            )
        prices.index = pd.to_datetime(prices.index).tz_localize(None)

        def safe(fn):
            try:
                out = fn()
                return out if out is not None else pd.DataFrame()
            except Exception:
                return pd.DataFrame()

        try:
            info = t.info or {}
        except Exception:
            info = {}

        return CompanyData(
            ticker=ticker,
            name=info.get("longName") or info.get("shortName") or ticker,
            currency=info.get("financialCurrency") or info.get("currency") or "INR",
            info=info,
            prices=prices[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"]),
            income=safe(lambda: t.income_stmt),
            balance=safe(lambda: t.balance_sheet),
            cashflow=safe(lambda: t.cashflow),
            q_income=safe(lambda: t.quarterly_income_stmt),
            news=self._news(t),
        )

    @staticmethod
    def _retry(fn, tries: int = 3):
        last = None
        for i in range(tries):
            try:
                return fn()
            except Exception as e:
                last = e
                time.sleep(1.5 * (i + 1))
        raise DataUnavailable(f"Yahoo Finance request failed: {last}")

    @staticmethod
    def _news(t) -> list[dict]:
        try:
            raw = t.news or []
        except Exception:
            return []
        out = []
        for n in raw:
            c = n.get("content", n)
            title = c.get("title")
            if not title:
                continue
            url = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or ""
            pub = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
            date = c.get("pubDate") or c.get("providerPublishTime") or ""
            if isinstance(date, (int, float)):
                date = pd.Timestamp(date, unit="s").strftime("%Y-%m-%d")
            out.append({"title": title, "publisher": pub, "url": url,
                        "date": str(date)[:10], "summary": c.get("summary") or ""})
        return out


class DemoProvider:

    CR = 1e7

    def fetch(self, ticker: str) -> CompanyData:
        rng = np.random.default_rng(7)
        fy = {
            "2025-03-31": (1180, 0.33, 0.200, 6, 25),
            "2024-03-31": (1120, 0.37, 0.190, 8, 12),
            "2023-03-31": (1000, 0.38, 0.185, 7, 10),
            "2022-03-31": (900, 0.38, 0.180, 5, 9),
        }
        income = self._income(fy)

        q = {}
        base = pd.Timestamp("2025-03-31")
        for i in range(8):
            end = base - pd.DateOffset(months=3 * i)
            rev = 300 * (1 + 0.012 * (7 - i)) * (1 + rng.normal(0, .01))
            gm = 0.385 - 0.007 * (7 - i) + rng.normal(0, .002)
            q[end.strftime("%Y-%m-%d")] = (rev, gm, 0.185 + 0.002 * (7 - i), 1.5, 3 + 0.5 * (7 - i) * 0.35)
        q_income = self._income(q)

        bal = {"Total Debt": [520, 400, 330, 300], "Stockholders Equity": [1350, 1290, 1230, 1170],
               "Total Assets": [2450, 2200, 2000, 1850], "Current Assets": [900, 860, 800, 760],
               "Current Liabilities": [700, 600, 540, 500], "Cash And Cash Equivalents": [150, 210, 190, 160]}
        balance = pd.DataFrame(bal, index=pd.to_datetime(list(fy))).T * self.CR
        cf = {"Operating Cash Flow": [120, 190, 180, 165], "Capital Expenditure": [-90, -80, -70, -60]}
        cashflow = pd.DataFrame(cf, index=pd.to_datetime(list(fy))).T * self.CR
        cashflow.loc["Free Cash Flow"] = cashflow.loc["Operating Cash Flow"] + cashflow.loc["Capital Expenditure"]

        n = 504
        r = rng.normal(-0.0006, 0.017, n)
        p = np.exp(np.cumsum(r))
        p = p / p[-1] * 41.0
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
        prices = pd.DataFrame({"Close": p}, index=idx)
        prices["Open"] = prices["Close"].shift(1).fillna(prices["Close"])
        prices["High"] = prices[["Open", "Close"]].max(axis=1) * 1.008
        prices["Low"] = prices[["Open", "Close"]].min(axis=1) * 0.992
        prices["Volume"] = rng.integers(8e5, 3e6, n)

        shares = 4.0e8
        ni = row(income, ["Net Income"]) or 0
        info = {"marketCap": 41.0 * shares, "trailingEps": ni / shares, "priceToBook": 41 * shares / (1350 * self.CR),
                "dividendRate": 0.8, "sector": "Industrials (synthetic)", "industry": "Demo Manufacturing",
                "enterpriseToEbitda": 9.1, "trailingPE": 41.0 / (ni / shares)}
        today = pd.Timestamp.today().strftime("%Y-%m-%d")
        news = [
            {"title": "DEMO Industries posts 32% fall in annual profit on margin pressure",
             "publisher": "Synthetic Wire", "url": "https://example.invalid/demo-1", "date": today,
             "summary": "SYNTHETIC. Net profit fell as raw material costs rose faster than prices and "
                        "interest costs increased after borrowing for a new plant."},
            {"title": "DEMO Industries commissions new plant, guides for volume growth",
             "publisher": "Synthetic Wire", "url": "https://example.invalid/demo-2", "date": today,
             "summary": "SYNTHETIC. The new facility lifts capacity 25%; management expects margins to "
                        "stabilise only after ramp-up."},
            {"title": "Brokerage trims DEMO Industries target on weak margins",
             "publisher": "Synthetic Wire", "url": "https://example.invalid/demo-3", "date": today,
             "summary": "SYNTHETIC. Analysts cite input-cost inflation and rising leverage."},
        ]
        return CompanyData(ticker="DEMO", name="DEMO Industries Ltd (SYNTHETIC)", currency="INR", info=info,
                           prices=prices, income=income, balance=balance, cashflow=cashflow,
                           q_income=q_income, news=news, source="SYNTHETIC DEMO DATA", is_demo=True)

    def _income(self, spec: dict) -> pd.DataFrame:
        cols = {}
        for d, (rev, gm, opx, other, intr) in spec.items():
            rev_, gp = rev * self.CR, rev * gm * self.CR
            opex = rev * opx * self.CR
            oi = gp - opex
            pbt = oi + other * self.CR - intr * self.CR
            tax = 0.25 * pbt
            cols[pd.Timestamp(d)] = {
                "Total Revenue": rev_, "Cost Of Revenue": rev_ - gp, "Gross Profit": gp,
                "Operating Expense": opex, "Operating Income": oi, "Interest Expense": intr * self.CR,
                "Pretax Income": pbt, "Tax Provision": tax, "Net Income": pbt - tax,
                "EBITDA": oi + 0.04 * rev_,
            }
        return pd.DataFrame(cols)


def get_provider(ticker: str):
    if ticker == "DEMO":
        if not config.demo_mode():
            raise DataUnavailable("DEMO ticker is synthetic and only available when DEMO_MODE=1.")
        return DemoProvider()
    return YFinanceProvider()

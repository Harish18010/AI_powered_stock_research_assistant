from __future__ import annotations

from dataclasses import dataclass, field

from ..facts import FactSheet


@dataclass
class Flag:
    severity: str
    title: str
    detail: str
    fact_ids: list[str] = field(default_factory=list)


def _ids(sheet: FactSheet, *keys: str) -> list[str]:
    return [i for i in (sheet.id_of(k) for k in keys) if i]


def compute_flags(m: dict, t: dict, sheet: FactSheet, annual_bridge: dict | None) -> list[Flag]:
    pct = sheet.pct
    flags: list[Flag] = []

    ng = m.get("net_income_growth")
    if ng is not None and ng < -0.10:
        flags.append(Flag("high" if ng < -0.25 else "medium", "Falling profits",
                          f"Net income changed {pct(ng, True)} year on year.", _ids(sheet, "net_income_growth", "net_income")))

    gm, gmp = m.get("gross_margin"), m.get("gross_margin_prev")
    if gm is not None and gmp is not None and (gm - gmp) < -0.02:
        flags.append(Flag("high" if (gm - gmp) < -0.04 else "medium", "Margin compression",
                          f"Gross margin fell from {pct(gmp)} to {pct(gm)}.", _ids(sheet, "gross_margin")))

    ic = m.get("interest_coverage")
    if ic is not None and ic < 3:
        flags.append(Flag("high" if ic < 1.5 else "medium", "Thin interest cover",
                          f"Operating profit covers interest only {ic:.1f} times.", _ids(sheet, "interest_coverage")))

    de = m.get("debt_to_equity")
    if de is not None and de > 1:
        flags.append(Flag("high" if de > 2 else "medium", "High leverage",
                          f"Debt/equity is {de:.2f}x.", _ids(sheet, "debt_to_equity")))

    fcf = m.get("fcf")
    if fcf is not None and fcf < 0:
        flags.append(Flag("medium", "Negative free cash flow", "The business consumed cash after capex.", _ids(sheet, "fcf")))

    o2n = m.get("ocf_to_ni")
    if o2n is not None and o2n < 0.7 and (m.get("net_income") or 0) > 0:
        flags.append(Flag("medium", "Weak cash conversion",
                          f"Operating cash flow is only {o2n:.2f}x net income.", _ids(sheet, "ocf_to_ni")))

    cr = m.get("current_ratio")
    if cr is not None and cr < 1:
        flags.append(Flag("medium", "Tight liquidity", f"Current ratio is {cr:.2f}x.", _ids(sheet, "current_ratio")))

    pe = m.get("pe")
    if pe is not None and pe > 50:
        flags.append(Flag("medium", "Rich valuation", f"Trailing P/E is {pe:.1f}x.", _ids(sheet, "pe")))

    if t.get("sma200") and t["last"] < t["sma200"]:
        flags.append(Flag("low", "Downtrend", "Price is below its 200-day moving average.", _ids(sheet, "sma200", "price")))

    dd = t.get("max_drawdown_1y")
    if dd is not None and dd < -0.30:
        flags.append(Flag("medium", "Deep drawdown", f"Peak-to-trough fall of {pct(dd)} within the last year.",
                          _ids(sheet, "max_drawdown_1y")))

    vol = t.get("volatility_1y")
    if vol is not None and vol > 0.45:
        flags.append(Flag("medium", "High volatility", f"Annualised volatility is {pct(vol)}.", _ids(sheet, "volatility_1y")))

    rsi = t.get("rsi14")
    if rsi is not None and rsi > 70:
        flags.append(Flag("low", "Overbought momentum", f"RSI is {rsi:.1f}.", _ids(sheet, "rsi14")))

    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(flags, key=lambda f: order[f.severity])

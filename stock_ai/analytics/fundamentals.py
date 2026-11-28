from __future__ import annotations

from ..data.providers import CompanyData, period_label, row
from ..facts import FactSheet

REV = ["Total Revenue", "Operating Revenue", "Revenue"]
NI = ["Net Income", "Net Income Common Stockholders"]
OI = ["Operating Income", "EBIT"]
PBT = ["Pretax Income", "Income Before Tax"]
GP = ["Gross Profit"]
OPEX = ["Operating Expense", "Total Operating Expenses"]
INT = ["Interest Expense", "Interest Expense Non Operating"]
EBITDA = ["EBITDA", "Normalized EBITDA"]
EQ = ["Stockholders Equity", "Total Equity Gross Minority Interest", "Common Stock Equity"]
DEBT = ["Total Debt"]
TA = ["Total Assets"]
CA = ["Current Assets"]
CL = ["Current Liabilities"]
CASH = ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]
OCF = ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]
CAPEX = ["Capital Expenditure"]
FCF = ["Free Cash Flow"]


def _div(a, b):
    if a is None or b in (None, 0):
        return None
    return a / b


def _growth(new, old):
    if new is None or old in (None, 0):
        return None
    return (new - old) / abs(old)


def compute_metrics(d: CompanyData) -> dict:
    inc, bal, cf = d.income, d.balance, d.cashflow
    m: dict = {"fy_latest": period_label(inc, 0), "fy_prev": period_label(inc, 1)}

    for i, tag in ((0, ""), (1, "_prev")):
        rev, ni, oi, gp = row(inc, REV, i), row(inc, NI, i), row(inc, OI, i), row(inc, GP, i)
        opex = row(inc, OPEX, i)
        m["revenue" + tag], m["net_income" + tag], m["op_income" + tag] = rev, ni, oi
        m["gross_margin" + tag] = _div(gp, rev)
        m["op_margin" + tag] = _div(oi, rev)
        m["net_margin" + tag] = _div(ni, rev)
        m["opex_ratio" + tag] = _div(opex, rev)

    m["revenue_growth"] = _growth(m["revenue"], m["revenue_prev"])
    m["net_income_growth"] = _growth(m["net_income"], m["net_income_prev"])

    r0, r3 = row(inc, REV, 0), row(inc, REV, 3)
    m["revenue_cagr_3y"] = (r0 / r3) ** (1 / 3) - 1 if r0 and r3 and r3 > 0 and r0 > 0 else None

    equity, equity_prev = row(bal, EQ, 0), row(bal, EQ, 1)
    ta, cl, debt = row(bal, TA, 0), row(bal, CL, 0), row(bal, DEBT, 0)
    avg_eq = (equity + equity_prev) / 2 if equity and equity_prev else equity
    m["roe"] = _div(m["net_income"], avg_eq)
    m["roa"] = _div(m["net_income"], ta)
    m["roce"] = _div(m["op_income"], (ta - cl) if ta and cl else None)
    m["debt_to_equity"] = _div(debt, equity)
    m["debt"], m["equity"], m["cash"] = debt, equity, row(bal, CASH, 0)
    m["current_ratio"] = _div(row(bal, CA, 0), cl)
    interest = row(inc, INT, 0)
    m["interest_expense"] = interest
    m["interest_coverage"] = _div(m["op_income"], abs(interest) if interest else None)
    m["interest_coverage_prev"] = _div(m["op_income_prev"], abs(row(inc, INT, 1)) if row(inc, INT, 1) else None)

    ocf, capex = row(cf, OCF, 0), row(cf, CAPEX, 0)
    fcf = row(cf, FCF, 0)
    if fcf is None and ocf is not None and capex is not None:
        fcf = ocf + capex
    m["ocf"], m["fcf"] = ocf, fcf
    m["fcf_margin"] = _div(fcf, m["revenue"])
    m["ocf_to_ni"] = _div(ocf, m["net_income"])

    price = float(d.prices["Close"].iloc[-1]) if not d.prices.empty else None
    info = d.info
    eps = info.get("trailingEps")
    m["price"], m["eps"] = price, eps
    m["pe"] = info.get("trailingPE") or _div(price, eps if eps and eps > 0 else None)
    m["pb"] = info.get("priceToBook")
    m["ev_ebitda"] = info.get("enterpriseToEbitda")
    m["market_cap"] = info.get("marketCap")
    div_rate = info.get("dividendRate")
    m["dividend_yield"] = _div(div_rate, price) if div_rate else None
    return m


def profit_bridge(income, col_new: int, col_old: int, quarterly: bool = False) -> dict | None:
    if income is None or income.empty or income.shape[1] <= max(col_new, col_old):
        return None
    r1, r0 = row(income, REV, col_new), row(income, REV, col_old)
    o1, o0 = row(income, OI, col_new), row(income, OI, col_old)
    p1, p0 = row(income, PBT, col_new), row(income, PBT, col_old)
    n1, n0 = row(income, NI, col_new), row(income, NI, col_old)
    if None in (r1, r0, o1, o0, p1, p0, n1, n0) or r0 == 0 or r1 == 0:
        return None
    m0, m1 = o0 / r0, o1 / r1
    out = {
        "period_new": period_label(income, col_new, quarterly),
        "period_old": period_label(income, col_old, quarterly),
        "ni_new": n1, "ni_old": n0, "delta_ni": n1 - n0, "ni_change_pct": _growth(n1, n0),
        "revenue_effect": (r1 - r0) * m0,
        "margin_effect": (m1 - m0) * r1,
        "non_operating": (p1 - o1) - (p0 - o0),
        "tax_and_other": -((p1 - n1) - (p0 - n0)),
        "revenue_change_pct": _growth(r1, r0),
        "op_margin_change_pp": (m1 - m0) * 100,
    }
    g1, g0 = row(income, GP, col_new), row(income, GP, col_old)
    x1, x0 = row(income, OPEX, col_new), row(income, OPEX, col_old)
    out["gross_margin_change_pp"] = ((g1 / r1) - (g0 / r0)) * 100 if g1 is not None and g0 is not None else None
    out["opex_ratio_change_pp"] = ((x1 / r1) - (x0 / r0)) * 100 if x1 is not None and x0 is not None else None
    i1, i0 = row(income, INT, col_new), row(income, INT, col_old)
    out["interest_change"] = (abs(i1) - abs(i0)) if i1 is not None and i0 is not None else None
    out["total_check"] = out["revenue_effect"] + out["margin_effect"] + out["non_operating"] + out["tax_and_other"]
    return out


def quarterly_bridge(d: CompanyData) -> dict | None:
    q = d.q_income
    if q is None or q.empty:
        return None
    if q.shape[1] >= 5:
        b = profit_bridge(q, 0, 4, quarterly=True)
        if b:
            b["basis"] = "YoY"
        return b
    b = profit_bridge(q, 0, 1, quarterly=True)
    if b:
        b["basis"] = "QoQ"
    return b


def drivers_text(b: dict, sheet: FactSheet, basis: str) -> str:
    comps = [("revenue change", b["revenue_effect"]), ("operating margin change", b["margin_effect"]),
             ("non-operating items (other income less interest)", b["non_operating"]),
             ("tax and other deductions", b["tax_and_other"])]
    comps.sort(key=lambda x: abs(x[1]), reverse=True)
    return "; ".join(f"{n}: {sheet.money(v)}" for n, v in comps) + f" ({basis})"


def add_fundamental_facts(sheet: FactSheet, m: dict, d: CompanyData,
                          annual_bridge: dict | None, q_bridge: dict | None) -> None:
    money, pct, num = sheet.money, sheet.pct, sheet.num
    fy, fyp = m["fy_latest"], m["fy_prev"]

    g = "Valuation"
    sheet.add("price", g, "Last close price", m["price"], num(m["price"], 2), d.prices.index[-1].strftime("as of %d %b %Y"))
    sheet.add("market_cap", g, "Market cap", m["market_cap"], money(m["market_cap"]))
    sheet.add("pe", g, "P/E (trailing)", m["pe"], num(m["pe"], 1, "x"))
    sheet.add("pb", g, "P/B", m["pb"], num(m["pb"], 2, "x"))
    sheet.add("ev_ebitda", g, "EV/EBITDA", m["ev_ebitda"], num(m["ev_ebitda"], 1, "x"))
    sheet.add("dividend_yield", g, "Dividend yield", m["dividend_yield"], pct(m["dividend_yield"]))

    g = "Growth"
    sheet.add("revenue", g, f"Revenue ({fy})", m["revenue"], money(m["revenue"]))
    sheet.add("revenue_growth", g, "Revenue growth YoY", m["revenue_growth"], pct(m["revenue_growth"], True), f"vs {fyp}")
    sheet.add("revenue_cagr_3y", g, "Revenue CAGR 3y", m["revenue_cagr_3y"], pct(m["revenue_cagr_3y"], True))
    sheet.add("net_income", g, f"Net income ({fy})", m["net_income"], money(m["net_income"]))
    sheet.add("net_income_prev", g, f"Net income ({fyp})", m["net_income_prev"], money(m["net_income_prev"]))
    sheet.add("net_income_growth", g, "Net income growth YoY", m["net_income_growth"], pct(m["net_income_growth"], True))

    g = "Profitability"
    sheet.add("gross_margin", g, "Gross margin", m["gross_margin"], pct(m["gross_margin"]), f"prev {pct(m['gross_margin_prev'])}")
    sheet.add("op_margin", g, "Operating margin", m["op_margin"], pct(m["op_margin"]), f"prev {pct(m['op_margin_prev'])}")
    sheet.add("net_margin", g, "Net margin", m["net_margin"], pct(m["net_margin"]), f"prev {pct(m['net_margin_prev'])}")
    sheet.add("roe", g, "ROE", m["roe"], pct(m["roe"]))
    sheet.add("roce", g, "ROCE", m["roce"], pct(m["roce"]))
    sheet.add("roa", g, "ROA", m["roa"], pct(m["roa"]))

    g = "Balance sheet and cash flow"
    sheet.add("debt_to_equity", g, "Debt/Equity", m["debt_to_equity"], num(m["debt_to_equity"], 2, "x"))
    sheet.add("interest_coverage", g, "Interest coverage (EBIT/interest)", m["interest_coverage"],
              num(m["interest_coverage"], 1, "x"), f"prev {num(m['interest_coverage_prev'], 1, 'x')}")
    sheet.add("current_ratio", g, "Current ratio", m["current_ratio"], num(m["current_ratio"], 2, "x"))
    sheet.add("ocf", g, "Operating cash flow", m["ocf"], money(m["ocf"]))
    sheet.add("fcf", g, "Free cash flow", m["fcf"], money(m["fcf"]))
    sheet.add("ocf_to_ni", g, "Operating cash flow / net income", m["ocf_to_ni"], num(m["ocf_to_ni"], 2, "x"))

    for key, b, title in (("annual", annual_bridge, "Why profit changed (annual)"),
                          ("quarterly", q_bridge, "Why profit changed (latest quarter)")):
        if not b:
            continue
        basis = "YoY" if key == "annual" else b.get("basis", "")
        sheet.add(f"{key}_ni_change", title, f"Net income change {b['period_old']} to {b['period_new']}",
                  b["delta_ni"], money(b["delta_ni"]), f"{pct(b['ni_change_pct'], True)} {basis}")
        sheet.add(f"{key}_rev_effect", title, "Effect of revenue change (at old margin)", b["revenue_effect"], money(b["revenue_effect"]))
        sheet.add(f"{key}_margin_effect", title, "Effect of operating margin change", b["margin_effect"], money(b["margin_effect"]),
                  f"operating margin moved {b['op_margin_change_pp']:+.1f} pp")
        sheet.add(f"{key}_nonop_effect", title, "Effect of non-operating items (other income less interest)", b["non_operating"], money(b["non_operating"]))
        sheet.add(f"{key}_tax_effect", title, "Effect of tax and other deductions", b["tax_and_other"], money(b["tax_and_other"]))
        if b.get("gross_margin_change_pp") is not None:
            sheet.add(f"{key}_gm_pp", title, "Gross margin change", b["gross_margin_change_pp"], f"{b['gross_margin_change_pp']:+.1f} pp")
        if b.get("opex_ratio_change_pp") is not None:
            sheet.add(f"{key}_opex_pp", title, "Operating expense ratio change", b["opex_ratio_change_pp"], f"{b['opex_ratio_change_pp']:+.1f} pp")
        if b.get("interest_change") is not None:
            sheet.add(f"{key}_interest_chg", title, "Change in interest expense", b["interest_change"], money(b["interest_change"]))

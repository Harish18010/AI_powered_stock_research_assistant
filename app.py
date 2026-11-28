from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stock_ai import config
from stock_ai.agent import ResearchService
from stock_ai.analytics.technicals import add_indicator_columns
from stock_ai.data.providers import DataUnavailable
from stock_ai.report import build_report

st.set_page_config(page_title="AI Stock Research Assistant", layout="wide")


@st.cache_resource
def get_service() -> ResearchService:
    return ResearchService()


svc = get_service()

SUGGESTED = ["Why did this company's profit decline?", "What are the major risks?",
             "Is the stock expensive on valuation?", "What is the technical trend telling us?",
             "Summarise recent news and announcements"]

with st.sidebar:
    st.title("Stock Research AI")
    default = "DEMO" if config.demo_mode() else "RELIANCE"
    raw = st.text_input("NSE symbol", value=default, help="RELIANCE, TCS, INFY. For BSE add .BO (e.g. 500325.BO)")
    refresh = st.button("Refresh data")
    st.caption(f"LLM: **{svc.llm.provider}** ({svc.llm.model})" if svc.llm.available
               else "LLM: not configured. Answers fall back to computed facts. Set GEMINI_API_KEY.")
    st.caption("Information only. Not investment advice.")

try:
    with st.spinner("Loading market data..."):
        ctx = svc.context(raw, refresh=refresh)
except (ValueError, DataUnavailable) as e:
    st.error(str(e))
    st.stop()

d, m, t, sheet = ctx.data, ctx.metrics, ctx.tech, ctx.sheet
st.header(f"{d.name}  ·  {d.ticker}")
if d.is_demo:
    st.warning("SYNTHETIC DEMO DATA. This is not a real company.")

tab_dash, tab_chat, tab_report, tab_docs = st.tabs(["Dashboard", "Ask the analyst", "Research report", "Documents"])


def fmt(key: str) -> str:
    f = sheet.get(key)
    return f.display if f else "n/a"


with tab_dash:
    tiles = [("Price", "price"), ("Market cap", "market_cap"), ("P/E", "pe"),
             ("ROCE", "roce"), ("Debt/Equity", "debt_to_equity"), ("1Y return", "ret_1y")]
    for row_tiles in (tiles[:3], tiles[3:]):
        for col, (label, key) in zip(st.columns(3), row_tiles):
            col.metric(label, fmt(key))

    left, right = st.columns([3, 2])
    with left:
        df = add_indicator_columns(d.prices).tail(250)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low, close=df.Close, name="Price"), 1, 1)
        for name in ("SMA20", "SMA50", "SMA200"):
            fig.add_trace(go.Scatter(x=df.index, y=df[name], name=name, line=dict(width=1)), 1, 1)
        fig.add_trace(go.Scatter(x=df.index, y=df.RSI14, name="RSI 14", line=dict(width=1)), 2, 1)
        fig.add_hline(y=70, line_dash="dot", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", row=2, col=1)
        fig.add_trace(go.Bar(x=df.index, y=df.MACD_hist, name="MACD hist"), 3, 1)
        fig.add_trace(go.Scatter(x=df.index, y=df.MACD, name="MACD", line=dict(width=1)), 3, 1)
        fig.add_trace(go.Scatter(x=df.index, y=df.MACD_signal, name="Signal", line=dict(width=1)), 3, 1)
        fig.update_layout(height=620, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=1.02))
        st.plotly_chart(fig, width="stretch")
        st.caption("  ·  ".join(x[0].upper() + x[1:] for x in t["signals"]))

    with right:
        b = ctx.annual_bridge
        if b:
            st.subheader("Why profit moved")
            cr = 1e7 if d.currency == "INR" else 1e6
            unit = "Rs Cr" if d.currency == "INR" else f"{d.currency} M"
            wf = go.Figure(go.Waterfall(
                x=[b["period_old"], "Revenue", "Margin", "Non-operating", "Tax & other", b["period_new"]],
                measure=["absolute", "relative", "relative", "relative", "relative", "total"],
                y=[b["ni_old"] / cr, b["revenue_effect"] / cr, b["margin_effect"] / cr,
                   b["non_operating"] / cr, b["tax_and_other"] / cr, 0],
                text=[f"{v / cr:,.1f}" for v in (b["ni_old"], b["revenue_effect"], b["margin_effect"],
                                                  b["non_operating"], b["tax_and_other"], b["ni_new"])],
            ))
            wf.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=f"Net income ({unit})", showlegend=False)
            st.plotly_chart(wf, width="stretch")

        st.subheader("Risk flags")
        if not ctx.flags:
            st.success("No rule-based risk flags triggered.")
        for f in ctx.flags:
            st.markdown(f"**[{f.severity.upper()}] {f.title}**: {f.detail}  `{', '.join(f.fact_ids)}`")

    st.subheader("All computed facts")
    st.dataframe([{"Ref": f.id, "Group": f.group, "Metric": f.label, "Value": f.display, "Note": f.note}
                  for f in sheet.facts if not f.key.startswith(("flag_", "signal_"))],
                 width="stretch", hide_index=True)


def show_answer(res: dict) -> None:
    st.markdown(res["answer"])
    g = res["grounding"]
    badge = {"grounded": "Grounded", "review": "Review needed", "uncited": "No citations"}[g["status"]]
    st.caption(f"{badge} · {g['citations_found']} citations · {res['mode']} mode"
               + (f" · {res['note']}" if res["note"] else ""))
    if g["unsupported_numbers"]:
        st.warning(f"Numbers not found in the sources: {', '.join(g['unsupported_numbers'])}")
    if g["invalid_citations"]:
        st.warning(f"Unknown citations: {', '.join(g['invalid_citations'])}")
    if res["citations"]:
        with st.expander(f"Sources ({len(res['citations'])})"):
            for c in res["citations"]:
                st.markdown(f"**[{c['id']}]** {c['type']}: *{c['label']}*  \n{c['text']}  \n`{c['source']}`")


with tab_chat:
    hist = st.session_state.setdefault("chat", {}).setdefault(d.ticker, [])
    picked = None
    cols = st.columns(len(SUGGESTED))
    for i, (col, q) in enumerate(zip(cols, SUGGESTED)):
        if col.button(q, key=f"sug{i}", width="stretch"):
            picked = q
    typed = st.chat_input("Ask about this company...")
    question = picked or typed
    if question:
        with st.spinner("Researching..."):
            hist.append({"q": question, "res": svc.ask(raw, question)})
    for turn in reversed(hist):
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            show_answer(turn["res"])


with tab_report:
    if st.button("Generate research report", type="primary"):
        with st.spinner("Writing report..."):
            st.session_state.setdefault("reports", {})[d.ticker] = build_report(svc, raw)
    rep = st.session_state.get("reports", {}).get(d.ticker)
    if rep:
        c1, c2, _ = st.columns([1, 1, 4])
        c1.download_button("Download PDF", rep.to_pdf(), file_name=f"{config.symbol_of(d.ticker)}_report.pdf", mime="application/pdf")
        c2.download_button("Download Markdown", rep.to_markdown(), file_name=f"{config.symbol_of(d.ticker)}_report.md")
        st.markdown(rep.to_markdown())


with tab_docs:
    st.write("Upload annual reports, quarterly results or exchange announcements (PDF, TXT, MD). "
             "They are indexed and cited in answers and reports.")
    up = st.file_uploader("Add document", type=["pdf", "txt", "md"])
    if up and st.button("Index document"):
        with st.spinner("Reading and indexing the PDF. Large reports can take about a minute..."):
            n = svc.add_document(raw, up.name, up.getvalue())
        if n:
            st.success(f"Indexed {n} passages from {up.name}")
        else:
            st.error("No readable text found (scanned PDFs need OCR).")
    st.subheader("Indexed passages")
    st.dataframe([{"Ref": c.id, "Type": c.source_type, "Title": c.title, "Location": c.location, "Preview": c.text[:120]}
                  for c in ctx.store.chunks], width="stretch", hide_index=True)
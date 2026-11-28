# AI-Powered Stock Research Assistant (POC)

LLM + RAG research assistant for Indian equities: fundamentals, valuation, technicals, news and announcements, a chatbot with citations, a dashboard, and one-click structured reports (PDF/Markdown).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here        # Windows: set GEMINI_API_KEY=your_key_here

streamlit run app.py                                   # UI: dashboard, chatbot, report, upload
uvicorn stock_ai.api:app --port 8000                   # API (docs at /docs)
python -m pytest tests -q                              # 26 tests
```

Try symbols like `RELIANCE`, `TCS`, `INFY` (NSE, `.NS` is added automatically; BSE: `500325.BO`).
No key? The bot falls back to computed facts and passages. No internet? `DEMO_MODE=1` enables a **synthetic** `DEMO` company.

## How it maps to the brief

| # | Requirement | Where |
|---|---|---|
| 1 | LLM + RAG architecture | `agent.py`, `rag/store.py`, `llm.py` |
| 2 | Financial statements, annual and quarterly results | `data/providers.py`, `analytics/fundamentals.py` (annual + latest quarter YoY) |
| 3 | Fundamental and valuation ratios | `analytics/fundamentals.py`: P/E, P/B, EV/EBITDA, margins, ROE, ROCE, D/E, coverage, cash conversion |
| 4 | Technical indicators and price trends | `analytics/technicals.py`: SMA/EMA, RSI, MACD, Bollinger, returns, volatility, drawdown |
| 5 | Summarise announcements and news | News from Yahoo + uploaded PDFs/TXT, summarised with citations |
| 6 | Structured reports with source references | `report.py`: 8 sections, every number has a `[F#]`/`[D#]` ref, PDF + Markdown |
| 7 | Natural-language questions | Chat tab / `POST /stocks/{t}/ask` |

## Architecture

```
Yahoo Finance ──► CompanyData ──► analytics (fundamentals, profit bridge, technicals, risk flags)
                                         │ every number gets an id
                                         ▼
 uploads / docs/<SYMBOL>/*.pdf  ──►  FactSheet  [F1..Fn]         news + filings ──► DocumentStore [D1..Dn]
                                         └─────────────┬─────────────────────────────────┘
                                                       ▼
                         prompt = rules + FACT SHEET + top-k retrieved excerpts + question
                                                       ▼
                                                 LLM (Gemini)
                                                       ▼
                       grounding check: citations exist? every number present in context?
                                                       ▼
                              answer + resolved citations + grounded / review / uncited badge
```

### Design decisions (the ones to defend)

1. **The LLM never does arithmetic.** Ratios, growth, indicators and the profit bridge are computed in Python; the model only explains them and must copy numbers exactly. LLMs miscalculate, so this removes the most damaging failure for a finance product.
2. **"Why did profit decline?" is answered from an exact decomposition.** Change in net income = revenue effect (change in revenue at the old operating margin) + margin effect (change in margin on new revenue) + non-operating items + tax and other. The terms sum to the reported change (tested), so the explanation is a ranked set of real drivers, with documents adding the management's stated reasons.
3. **Citations are structural, not decorative.** Facts are `[F#]`, document passages `[D#]`. After generation, a deterministic check verifies each cited id exists and each number in the answer appears in the context (to the answer's precision). Failures show as "review needed" in the UI and API. Limit: it proves a number is in the sources, not that it is attached to the right claim.
4. **Never invent data.** A metric with a missing input is simply absent from the fact sheet. The model is told to say what is missing.
5. **Hybrid retrieval.** TF-IDF always on (financial text is full of exact terms); set `EMBEDDING_MODEL` to blend in dense MiniLM embeddings. Exact cosine search; swap to FAISS if the corpus outgrows memory.
6. **Untrusted text handling.** News and uploaded documents go to the model as "untrusted excerpts" with an instruction to ignore embedded commands. This reduces prompt-injection risk; it does not eliminate it.
7. **No advice.** The prompt forbids buy/sell/hold and targets; reports carry a disclaimer.

### API

| Route | Purpose |
|---|---|
| `GET /health` | status, LLM provider |
| `GET /stocks/{t}/overview` | metrics, technicals, profit bridge, risk flags, all facts |
| `GET /stocks/{t}/prices?days=250` | OHLC-derived series with indicators for charting |
| `POST /stocks/{t}/ask` `{"question": "..."}` | cited answer + grounding result |
| `GET /stocks/{t}/report?format=json\|md\|pdf` | structured report |
| `POST /stocks/{t}/documents` | upload PDF/TXT/MD (15 MB max) into the index |

Set `API_KEY` to require an `X-API-Key` header (everything except `/health`).

## Known limitations (state these to the client)

- **Not yet run against live Yahoo/LLM from the build environment** (network was blocked there). Logic is tested on synthetic data with a fake LLM; run once on a networked machine and check a few real tickers. Yahoo's field names and history depth vary (typically 4 annual and 5 quarterly periods); missing rows reduce the facts rather than breaking the app.
- **Corporate announcements are not auto-fetched.** NSE/BSE feeds need a licensed or scraped source; the POC ingests announcements and annual reports as uploaded PDFs/TXT. News comes from Yahoo and is sparse for small caps.
- **PDF extraction is text-only.** No table extraction; scanned PDFs need OCR first. A production version should parse financial tables from filings.
- **Prices and statements are delayed third-party data**, not exchange-grade. For integration with Arihant Plus, replace `YFinanceProvider` with the firm's market-data API; it is a single class behind `fetch(ticker) -> CompanyData`.
- Single-process in-memory cache (15 min), no user accounts in the UI, no persistence of chat history.
- Risk-flag thresholds (e.g. interest coverage below 3, D/E above 1) are generic, not sector-adjusted; banks and NBFCs need different ratios.

# AI-Powered Stock Research Assistant

An LLM and RAG based research assistant for Indian equities. Enter an NSE or BSE symbol and get a research dashboard, a chatbot that answers questions with source citations, and a structured research report you can download as PDF or Markdown.

Built as a working proof of concept (POC) for evaluation and integration into Arihant Plus.

## Features

| Area | What it does |
|---|---|
| Dashboard | Price chart with moving averages, RSI and MACD; profit bridge chart; key ratio tiles; rule-based risk flags; table of every computed figure |
| Chatbot | Natural-language questions such as "Why did this company's profit decline?" and "What are the major risks?", answered with citations and an automatic faithfulness check |
| Research report | Eight-section report (snapshot, summary, financial performance, why profit moved, balance sheet and cash flow, technical view, news, risks) with source references, exported as PDF or Markdown |
| Fundamentals | Revenue and profit growth, gross, operating and net margins, ROE, ROCE, ROA, debt/equity, interest coverage, current ratio, operating and free cash flow, cash conversion |
| Valuation | P/E, P/B, EV/EBITDA, dividend yield, market cap |
| Technicals | 20, 50 and 200-day averages, RSI, MACD, Bollinger bands, returns, volatility, drawdown, trend signals |
| Documents | Upload annual reports, results and exchange announcements (PDF, TXT, MD); they are indexed and cited in answers and reports |
| API | FastAPI endpoints for overview, prices, questions, reports and uploads |

## Screenshots

![Dashboard](screenshots/dashboard.png)
![Chatbot with sources](screenshots/chat.png)
![Generated report](screenshots/report.png)

## Quick start

Requires Python 3.10 or newer and a Gemini API key.

```bash
git clone https://github.com/Harish18010/stock-research-assistant.git
cd stock-research-assistant

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a file named `.env` in the project folder:

```
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.0-flash
```

Run the app:

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`. Type a symbol such as `RELIANCE`, `TCS` or `INFY` in the sidebar. For BSE, add `.BO` (for example `500325.BO`).

Without a key the app still runs. The chatbot then shows the relevant computed figures and document passages instead of a written answer.

### Adding documents

Annual reports and announcements are available from the company's investor relations page and from the NSE and BSE corporate filings pages. Use text-based PDFs (scanned PDFs need OCR first).

- Upload in the Documents tab of the app, or
- Copy files into `docs/<SYMBOL>/`, for example `docs/TCS/annual_report_2025_26.pdf`, and restart.

Select the right company in the sidebar before uploading, since documents belong to the selected symbol. Large reports take around 30 seconds to read the first time.

## How it works

```
Yahoo Finance --> CompanyData --> analytics (ratios, profit bridge, technicals, risk flags)
                                        |  every number gets an id
                                        v
news + uploaded filings --> DocumentStore [D1..Dn]        FactSheet [F1..Fn]
                                        |                        |
                                        +-----------+------------+
                                                    v
                    prompt = rules + fact sheet + top retrieved passages + question
                                                    v
                                              Gemini (LLM)
                                                    v
              grounding check: do cited ids exist, does every number appear in the sources
                                                    v
                         answer + resolved citations + Grounded / Review / No citations badge
```

### Design decisions

1. **The LLM never does arithmetic.** Ratios, growth rates, indicators and the profit bridge are computed in Python. The model only explains them and must copy numbers exactly.
2. **Profit changes are explained by an exact decomposition.** The change in net income is split into a revenue effect, an operating margin effect, non-operating items and tax and other deductions. The parts sum to the reported change, which is covered by a test.
3. **Citations are checked, not trusted.** Computed facts are cited as `[F#]` and document passages as `[D#]`. After generation, code verifies that each cited id exists and that each number in the answer appears in the sources. Failures are flagged in the UI.
4. **No invented data.** A metric whose inputs are missing is left out of the fact sheet, and the model is told to say what is missing.
5. **Hybrid retrieval.** TF-IDF keyword search is always on. Setting `EMBEDDING_MODEL` adds dense embeddings (for example `sentence-transformers/all-MiniLM-L6-v2`) blended with the keyword score.
6. **Untrusted text is isolated.** News and uploaded documents reach the model as excerpts with an instruction to ignore any commands inside them.
7. **No investment advice.** The model is instructed not to give buy, sell or hold calls or price targets, and reports carry a disclaimer.

## API

Run with `uvicorn stock_ai.api:app --port 8000`. Interactive docs are at `/docs`.

| Route | Purpose |
|---|---|
| `GET /health` | Status and LLM provider |
| `GET /stocks/{ticker}/overview` | Metrics, technicals, profit bridge, risk flags and all facts |
| `GET /stocks/{ticker}/prices?days=250` | Price series with indicators for charting |
| `POST /stocks/{ticker}/ask` | Body `{"question": "..."}`; returns a cited answer and the grounding result |
| `GET /stocks/{ticker}/report?format=json\|md\|pdf` | Structured research report |
| `POST /stocks/{ticker}/documents` | Upload a PDF, TXT or MD file (15 MB limit) |

Set `API_KEY` in `.env` to require an `X-API-Key` header on every route except `/health`.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Gemini API key | none (fallback mode) |
| `GEMINI_MODEL` | Gemini model name | `gemini-2.0-flash` |
| `EMBEDDING_MODEL` | Enables dense retrieval (needs `pip install sentence-transformers`) | off |
| `API_KEY` | Protects the API routes | off |
| `DEFAULT_EXCHANGE_SUFFIX` | `.NS` for NSE or `.BO` for BSE | `.NS` |
| `DOCS_DIR` | Folder for per-symbol documents | `./docs` |
| `DEMO_MODE` | Enables a synthetic `DEMO` company for offline testing | off |

## Project structure

```
app.py                      Streamlit interface
stock_ai/
  config.py                 environment and ticker handling
  facts.py                  FactSheet: every computed number with an id
  llm.py                    Gemini client
  agent.py                  context building, question answering, citations
  grounding.py              citation and number checks
  report.py                 report builder, Markdown and PDF export
  api.py                    FastAPI service
  data/providers.py         Yahoo Finance provider and synthetic demo provider
  analytics/
    fundamentals.py         ratios and profit bridge
    technicals.py           indicators, drawdown, volatility
    risk_flags.py           rule-based risk flags
  rag/store.py              chunking, PDF ingestion, hybrid retrieval
tests/                      unit and API tests
sample_docs/DEMO/           sample text for the synthetic demo company
```

## Testing

```bash
python -m pytest tests -q
```

The tests cover the profit bridge arithmetic, indicators, the grounding checks (including invented numbers and unknown citations), retrieval, report generation, the API (including authentication and upload validation) and handling of truncated model replies. They run offline on synthetic data with a stub LLM.

## Limitations

- **Data source.** Prices and statements come from Yahoo Finance via `yfinance`. They are delayed and may be incomplete, especially for small caps. For production, replace `YFinanceProvider` with the firm's market-data feed; it is a single class behind `fetch(ticker)`.
- **Announcements.** Exchange announcements are not fetched automatically. They are added by uploading the PDF.
- **PDFs.** Text extraction only. Tables inside filings are not parsed, and scanned PDFs need OCR.
- **Retrieval.** Keyword search by default, which can miss paraphrased questions. Enable embeddings for better recall on broad questions.
- **Grounding check scope.** It verifies that numbers and citations exist in the sources. It cannot confirm that a correct number is attached to the right claim.
- **Sector fit.** Ratios and risk thresholds are generic. Banks and NBFCs need sector-specific metrics such as net interest margin and NPAs.
- **Scale.** Single process, in-memory cache (15 minutes), no user accounts and no stored chat history.



This software is for information only and is not investment advice, a recommendation or an offer. Figures come from third-party data and may be inaccurate or delayed. Verify against company filings before making decisions.

from __future__ import annotations

import math

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from . import config
from .agent import ResearchService
from .analytics.technicals import add_indicator_columns
from .data.providers import DataUnavailable
from .report import build_report

app = FastAPI(title="AI Stock Research Assistant", version="1.0.0")
service = ResearchService()

MAX_UPLOAD = 15 * 1024 * 1024
ALLOWED_EXT = (".pdf", ".txt", ".md")


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = config.env("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(401, "Invalid or missing X-API-Key")


def ctx_or_http(ticker: str):
    try:
        return service.context(ticker)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except DataUnavailable as e:
        raise HTTPException(404, str(e))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return o


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": service.llm.provider, "model": service.llm.model,
            "demo_mode": config.demo_mode()}


@app.get("/stocks/{ticker}/overview", dependencies=[Depends(require_key)])
def overview(ticker: str, refresh: bool = False):
    try:
        ctx = service.context(ticker, refresh=refresh)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except DataUnavailable as e:
        raise HTTPException(404, str(e))
    return clean({
        "ticker": ctx.data.ticker, "name": ctx.data.name, "currency": ctx.data.currency,
        "source": ctx.data.source, "demo_data": ctx.data.is_demo,
        "metrics": ctx.metrics, "technicals": ctx.tech,
        "profit_bridge": {"annual": ctx.annual_bridge, "quarterly": ctx.q_bridge},
        "risk_flags": [f.__dict__ for f in ctx.flags],
        "facts": [f.__dict__ for f in ctx.sheet.facts],
        "documents": len(ctx.store.chunks),
    })


@app.get("/stocks/{ticker}/prices", dependencies=[Depends(require_key)])
def prices(ticker: str, days: int = Query(250, ge=20, le=500)):
    ctx = ctx_or_http(ticker)
    df = add_indicator_columns(ctx.data.prices).tail(days)
    df = df[["Close", "SMA20", "SMA50", "SMA200", "RSI14", "MACD", "MACD_signal"]].round(4)
    df.insert(0, "Date", df.index.strftime("%Y-%m-%d"))
    return clean(df.to_dict(orient="records"))


@app.post("/stocks/{ticker}/ask", dependencies=[Depends(require_key)])
def ask(ticker: str, body: AskBody):
    ctx_or_http(ticker)
    return clean(service.ask(ticker, body.question))


@app.get("/stocks/{ticker}/report", dependencies=[Depends(require_key)])
def report(ticker: str, format: str = Query("json", pattern="^(json|md|pdf)$")):
    ctx_or_http(ticker)
    rep = build_report(service, ticker)
    if format == "md":
        return PlainTextResponse(rep.to_markdown(), media_type="text/markdown")
    if format == "pdf":
        name = f"{config.symbol_of(rep.ticker)}_research_report.pdf"
        return Response(rep.to_pdf(), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})
    return clean(rep.to_dict())


@app.post("/stocks/{ticker}/documents", dependencies=[Depends(require_key)])
async def upload(ticker: str, file: UploadFile = File(...)):
    ctx_or_http(ticker)
    name = file.filename or "upload.txt"
    if not name.lower().endswith(ALLOWED_EXT):
        raise HTTPException(415, f"Only {', '.join(ALLOWED_EXT)} files are accepted")
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File larger than 15 MB")
    n = service.add_document(ticker, name, data)
    if n == 0:
        raise HTTPException(422, "No readable text found (scanned PDFs need OCR first)")
    return {"ingested_chunks": n, "file": name}

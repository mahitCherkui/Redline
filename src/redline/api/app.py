"""FastAPI service: filings, changes, scores, the paper portfolio and semantic search.

    uvicorn redline.api.app:app --reload        # docs at http://localhost:8000/docs
    curl -H "X-API-Key: dev-key" localhost:8000/filings/1000000
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel

from redline import __version__
from redline.api.ratelimit import TokenBucketLimiter, TTLCache
from redline.config import get_settings
from redline.portfolio.paper import PaperLedger
from redline.search.index import SearchIndex
from redline.search.rag import answer
from redline.storage import Lake


class Page(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[dict[str, Any]]


class AskResponse(BaseModel):
    question: str
    mode: str
    answer: str
    citations: list[dict[str, Any]]


def _records(df: pd.DataFrame) -> list[dict]:
    out = json.loads(df.to_json(orient="records", date_format="iso"))
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in out]


def _page(df: pd.DataFrame, limit: int, offset: int) -> Page:
    return Page(total=len(df), limit=limit, offset=offset, items=_records(df.iloc[offset:offset + limit]))


class Repository:
    """Read-only views over the lake, loaded once per process."""

    def __init__(self, lake: Lake):
        self.lake = lake
        self.firms = lake.read("firms")
        self.features = lake.read("features").merge(self.firms[["permno", "ticker", "name"]], on="permno", how="left")
        self.changes = lake.read("changes").merge(lake.read("labels"), on="text_hash", how="left")
        self.scores_oos = lake.read("scores_oos") if lake.exists("scores_oos") else pd.DataFrame()
        self.live = lake.read("scores") if lake.exists("scores") else pd.DataFrame()
        self.accessions = set(lake.read("filings")["accession"])

    @lru_cache(maxsize=1)  # noqa: B019 - one repository per process
    def search_index(self) -> SearchIndex:
        docs = self.changes[~self.changes["is_boilerplate"]].drop_duplicates("text_hash")
        docs = docs.merge(self.features[["accession", "ticker", "fiscal_year", "form"]], on="accession", how="left")
        return SearchIndex(docs)


app = FastAPI(title="Redline API", version=__version__,
              description="SEC filing change detection and signal research. Research and paper trading only.")
settings = get_settings()
limiter = TokenBucketLimiter(rate_per_s=settings.rate_limit_rps, burst=settings.rate_limit_burst)
cache = TTLCache(ttl_s=60, redis_url=settings.redis_url)


@lru_cache(maxsize=1)
def repo() -> Repository:
    return Repository(Lake(settings.lake))


def auth(request: Request, x_api_key: str | None = Header(default=None)) -> str:
    if not x_api_key or x_api_key not in settings.api_keys:
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")
    if not limiter.allow(x_api_key):
        raise HTTPException(status_code=429, detail="rate limit exceeded",
                            headers={"Retry-After": str(limiter.retry_after(x_api_key))})
    return x_api_key


@app.get("/health")
def health() -> dict:
    lake = Lake(settings.lake)
    return {"status": "ok", "version": __version__, "data_ready": lake.exists("features")}


@app.get("/filings/{cik}", response_model=Page)
def filings(cik: int, limit: int = Query(20, le=200), offset: int = Query(0, ge=0),
            _: str = Depends(auth)) -> Page:
    df = repo().features[repo().features["cik"] == cik]
    if df.empty:
        raise HTTPException(404, f"no filings with features for CIK {cik}")
    cols = ["accession", "cik", "ticker", "name", "form", "fiscal_year", "effective_date",
            "sim_cosine", "llm_score", "d_llm_score", "n_added", "n_deleted", "n_edited"]
    return _page(df.sort_values("effective_date", ascending=False)[cols], limit, offset)


@app.get("/changes/{accession}", response_model=Page)
def changes(accession: str, label: str | None = None, include_boilerplate: bool = False,
            limit: int = Query(50, le=500), offset: int = Query(0, ge=0), _: str = Depends(auth)) -> Page:
    key = f"changes:{accession}:{label}:{include_boilerplate}:{limit}:{offset}"
    if (hit := cache.get(key)) is not None:
        return Page(**hit)
    if accession not in repo().accessions:
        raise HTTPException(404, f"unknown filing {accession}")
    df = repo().changes[repo().changes["accession"] == accession]  # may be empty: nothing changed
    if not include_boilerplate:
        df = df[~df["is_boilerplate"]]
    if label:
        df = df[df["label"] == label]
    cols = ["section", "change_type", "label", "severity", "confidence", "source", "similarity", "redline", "text_hash"]
    page = _page(df.sort_values(["section", "position"])[cols], limit, offset)
    cache.set(key, page.model_dump())
    return page


@app.get("/scores", response_model=Page)
def scores(date: str | None = Query(None, description="YYYY-MM; default latest live scores"),
           limit: int = Query(50, le=1000), offset: int = Query(0, ge=0), _: str = Depends(auth)) -> Page:
    r = repo()
    if date is None:
        df = r.live
    else:
        df = r.scores_oos[r.scores_oos["month"] == date[:7]]
        df = df.merge(r.firms[["permno", "ticker", "name"]], on="permno", how="left")
    if df.empty:
        raise HTTPException(404, f"no scores for {date or 'latest'}")
    return _page(df.sort_values("score", ascending=False), limit, offset)


@app.get("/portfolio")
def portfolio(_: str = Depends(auth)) -> dict:
    ledger = PaperLedger(settings.ledger_path)
    entries = ledger.entries()
    if not entries:
        raise HTTPException(404, "paper ledger is empty; run the pipeline's score step")
    last = entries[-1]
    w = pd.Series(last["weights"]).astype(float)
    firms = repo().firms.set_index("permno")
    top = lambda s: [{"permno": int(k), "ticker": firms["ticker"].get(int(k)), "weight": float(v)} for k, v in s.items()]  # noqa: E731
    return {"asof": last["asof"], "decided_at_utc": last["decided_at_utc"], "model_version": last["model_version"],
            "git_commit": last["git_commit"], "n_long": last["n_long"], "n_short": last["n_short"],
            "top_long": top(w.nlargest(10)), "top_short": top(w.nsmallest(10)),
            "history": [{"asof": e["asof"], "n_long": e["n_long"], "n_short": e["n_short"]} for e in entries],
            "disclaimer": "Research and paper trading only. Not investment advice."}


@app.get("/search", response_model=Page)
def search(q: str = Query(..., min_length=2), label: str | None = None, fiscal_year: int | None = None,
           k: int = Query(10, le=50), _: str = Depends(auth)) -> Page:
    hits = repo().search_index().search(q, k=k, label=label, fiscal_year=fiscal_year)
    cols = ["accession", "ticker", "fiscal_year", "section", "label", "severity", "text", "rerank_score"]
    return _page(hits[cols], k, 0)


@app.get("/ask", response_model=AskResponse)
def ask(q: str = Query(..., min_length=5), label: str | None = None, fiscal_year: int | None = None,
        llm: bool = True, _: str = Depends(auth)) -> AskResponse:
    hits = repo().search_index().search(q, k=8, label=label, fiscal_year=fiscal_year)
    a = answer(q, hits, use_llm=llm, model=settings.teacher_model)
    return AskResponse(question=q, mode=a.mode, answer=a.text, citations=a.citations)

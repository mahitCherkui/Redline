"""Async EDGAR client: full-index discovery and filing download.

SEC fair-access rules: at most 10 requests/second and a declared User-Agent that identifies
you ("Your Name your.email@example.com"). The client refuses to run without one.
"""

from __future__ import annotations

import asyncio
import io
import logging
import random
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from html import escape as html_escape
from pathlib import Path

import httpx
import pandas as pd

from redline.text import content_hash

log = logging.getLogger(__name__)

FULL_INDEX = "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/master.idx"
ARCHIVE = "https://www.sec.gov/Archives/"
FORMS = ("10-K", "10-Q")


class RateLimiter:
    """Token bucket shared by all concurrent requests."""

    def __init__(self, rate: float, burst: int = 1):
        self.rate = rate
        self.capacity = burst
        self.tokens = float(burst)
        self.updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= 1:
                    self.tokens -= 1
                    return
                await asyncio.sleep((1 - self.tokens) / self.rate)


@dataclass
class EdgarClient:
    user_agent: str
    max_rps: float = 10.0
    max_retries: int = 5
    concurrency: int = 8

    def __post_init__(self) -> None:
        if not self.user_agent or "@" not in self.user_agent:
            raise ValueError("SEC_USER_AGENT must be set to 'Your Name your.email@example.com'")
        self.limiter = RateLimiter(min(self.max_rps, 10.0))
        self._sem = asyncio.Semaphore(self.concurrency)

    async def get(self, client: httpx.AsyncClient, url: str) -> bytes:
        for attempt in range(self.max_retries + 1):
            await self.limiter.acquire()
            try:
                resp = await client.get(url)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=resp.request, response=resp)
                resp.raise_for_status()
                return resp.content
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.max_retries:
                    raise
                backoff = min(60.0, 2 ** attempt) + random.random()
                log.warning("GET %s failed (%s); retry %d in %.1fs", url, exc, attempt + 1, backoff)
                await asyncio.sleep(backoff)
        raise RuntimeError("unreachable")

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(headers={"User-Agent": self.user_agent,
                                          "Accept-Encoding": "gzip, deflate"},
                                 timeout=30.0, follow_redirects=True)

    async def index(self, years: Iterable[int], forms: tuple[str, ...] = FORMS) -> pd.DataFrame:
        frames = []
        async with self._client() as client:
            for year in years:
                for q in range(1, 5):
                    try:
                        raw = await self.get(client, FULL_INDEX.format(year=year, q=q))
                    except httpx.HTTPStatusError:
                        continue  # future quarter
                    frames.append(parse_master_index(raw.decode("latin-1"), forms))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    async def download(self, rows: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
        """Download each filing's .txt submission. Idempotent: existing files are skipped."""
        out_dir.mkdir(parents=True, exist_ok=True)

        async def one(client: httpx.AsyncClient, row: pd.Series) -> dict:
            path = out_dir / str(row["cik"]) / f"{row['accession']}.txt"
            if path.exists():
                return {"accession": row["accession"], "path": str(path), "sha256": None, "skipped": True}
            async with self._sem:
                data = await self.get(client, ARCHIVE + row["filename"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return {"accession": row["accession"], "path": str(path),
                    "sha256": content_hash(data), "skipped": False}

        async with self._client() as client:
            results = await asyncio.gather(*(one(client, r) for _, r in rows.iterrows()))
        return pd.DataFrame(results)


def parse_master_index(text: str, forms: tuple[str, ...] = FORMS) -> pd.DataFrame:
    """Parse EDGAR master.idx ("CIK|Company Name|Form Type|Date Filed|Filename")."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("-----")) + 1
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep="|", header=None,
                     names=["cik", "company", "form", "date_filed", "filename"], dtype=str)
    df = df[df["form"].isin(forms)].copy()
    df["cik"] = df["cik"].astype(int)
    df["date_filed"] = pd.to_datetime(df["date_filed"])
    df["accession"] = df["filename"].str.extract(r"(\d{10}-\d{2}-\d{6})", expand=False)
    return df.reset_index(drop=True)


def parse_acceptance_datetime(submission_header: str) -> pd.Timestamp | None:
    """Extract <ACCEPTANCE-DATETIME>YYYYMMDDHHMMSS from an EDGAR .txt submission header.

    This, not the period end or the filing date, is the point-in-time key for every feature.
    """
    marker = "<ACCEPTANCE-DATETIME>"
    i = submission_header.find(marker)
    if i < 0:
        return None
    return pd.to_datetime(submission_header[i + len(marker): i + len(marker) + 14],
                          format="%Y%m%d%H%M%S")


_HEADER_FIELDS = {
    "accession": r"ACCESSION NUMBER:\s*(\S+)",
    "form": r"CONFORMED SUBMISSION TYPE:\s*(\S+)",
    "period": r"CONFORMED PERIOD OF REPORT:\s*(\d{8})",
    "company": r"COMPANY CONFORMED NAME:\s*(.+)",
    "cik": r"CENTRAL INDEX KEY:\s*(\d+)",
    "sic": r"STANDARD INDUSTRIAL CLASSIFICATION:.*?\[(\d{4})\]",
    "fye": r"FISCAL YEAR END:\s*(\d{4})",
}


def parse_submission_header(text: str) -> dict:
    """Fields from the <SEC-HEADER> of a full .txt submission (the first filer's company data).

    Returns accession, form, period_end, accepted_at, company, cik, sic, fye_month; missing
    fields are None. `accepted_at` is Eastern time, as EDGAR reports it.
    """
    end = text.find("</SEC-HEADER>")
    header = text[: end if end > 0 else 20000]
    out: dict = {}
    for key, pat in _HEADER_FIELDS.items():
        m = re.search(pat, header)
        out[key] = m.group(1).strip() if m else None
    out["cik"] = int(out["cik"]) if out["cik"] else None
    out["sic"] = int(out["sic"]) if out["sic"] else None
    out["fye_month"] = int(out.pop("fye")[:2]) if out.get("fye") else None
    period = out.pop("period")
    out["period_end"] = pd.to_datetime(period, format="%Y%m%d") if period else None
    out["accepted_at"] = parse_acceptance_datetime(header)
    return out


_DOC_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)


def extract_primary_document(text: str, form: str) -> str | None:
    """HTML of the main document (e.g. the 10-K itself, not exhibits) from a .txt submission.

    Picks the first <DOCUMENT> whose <TYPE> equals the form; falls back to the first document.
    Returns None when the submission holds no documents (e.g. a header-only file).
    """
    docs = _DOC_RE.findall(text)
    if not docs:
        return None
    chosen = docs[0]
    for d in docs:
        m = re.search(r"<TYPE>\s*([^\s<]+)", d, re.I)
        if m and m.group(1).upper() == form.upper():
            chosen = d
            break
    m = re.search(r"<TEXT>(.*?)(?:</TEXT>|\Z)", chosen, re.S | re.I)
    body = m.group(1) if m else chosen
    # Inline XBRL documents are wrapped in <XBRL>; plain-text filings (pre-2001) have no HTML.
    body = re.sub(r"</?XBRL>", "", body, flags=re.I).strip()
    if "<html" not in body[:5000].lower() and "<p" not in body[:5000].lower():
        body = "".join(f"<p>{html_escape(par.strip())}</p>" for par in re.split(r"\n\s*\n", body) if par.strip())
    return body


def fiscal_year_of(period_end: pd.Timestamp) -> int:
    """Compustat convention: a fiscal year ending January-May belongs to the prior year."""
    return period_end.year if period_end.month >= 6 else period_end.year - 1

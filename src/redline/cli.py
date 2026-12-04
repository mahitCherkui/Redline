"""Command-line entry point: `redline --help`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from redline.config import get_settings


def _log(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)


def cmd_run(a: argparse.Namespace) -> None:
    from redline.pipeline.flows import STEPS, Pipeline, PipelineConfig

    cfg = PipelineConfig(source=a.source, n_firms=a.firms, start_year=a.start, end_year=a.end,
                         seed=a.seed, embedder=a.embedder, teacher=a.teacher,
                         route_threshold=a.threshold, first_test_year=a.first_test_year)
    steps = a.steps or STEPS
    m = Pipeline(get_settings(), cfg).run(steps, force=a.force)
    print(json.dumps(m.get("research", {}).get("headline", {}), indent=2))
    print(f"\nReport: {get_settings().reports_dir / 'report.md'}")


def cmd_sql(a: argparse.Namespace) -> None:
    from redline.storage import Lake

    con = Lake(get_settings().lake).duck()
    query = Path(a.query[1:]).read_text() if a.query.startswith("@") else a.query
    for raw in query.split(";"):
        lines = raw.strip().splitlines()
        titles = [ln.strip("- ").strip() for ln in lines if ln.strip().startswith("--")]
        body = "\n".join(ln for ln in lines if not ln.strip().startswith("--")).strip()
        if not body:
            continue
        if titles:
            print(f"== {titles[-1]}")
        print(con.sql(body).df().to_string(max_rows=a.max_rows, max_colwidth=80))
        print()


def cmd_tailor(a: argparse.Namespace) -> None:
    from redline.careers.profiles import LEVEL_ORDER, PROFILES
    from redline.careers.tailor import build_pack, list_profiles

    if a.list:
        print(list_profiles())
        return
    s = get_settings()
    path = s.reports_dir / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    if not metrics:
        print("note: no reports/metrics.json yet (run `redline run`); numbers will be placeholders", file=sys.stderr)
    if a.all:
        out = Path(a.all)
        out.mkdir(parents=True, exist_ok=True)
        for p in PROFILES:
            for lv in LEVEL_ORDER:
                (out / f"{p.id}--{lv}.md").write_text(build_pack(p.id, lv, metrics, s.reports_dir))
        print(f"wrote {len(PROFILES) * len(LEVEL_ORDER)} packs to {out}")
        return
    if not a.role:
        sys.exit("--role is required (see --list)")
    md = build_pack(a.role, a.level, metrics, s.reports_dir)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md)
        print(f"wrote {a.out}")
    else:
        print(md)


def cmd_serve(a: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("redline.api.app:app", host=a.host, port=a.port, reload=a.reload)


def cmd_bench(a: argparse.Namespace) -> None:
    """Concurrent latency benchmark against a running API (for Locust see tests/load/)."""
    import httpx
    import numpy as np

    paths = ["/scores", "/search?q=artificial%20intelligence%20risk", "/portfolio"]
    s = get_settings()
    with httpx.Client(base_url=a.url, headers={"X-API-Key": a.key}) as c:
        filing = c.get("/scores").json()["items"][0]
        paths += [f"/filings/{filing['cik']}", f"/changes/{filing['accession']}"]

    statuses: dict[int, int] = {}

    async def run() -> list[float]:
        lat: list[float] = []
        sem = asyncio.Semaphore(a.concurrency)
        async with httpx.AsyncClient(base_url=a.url, headers={"X-API-Key": a.key}, timeout=30) as c:
            async def one(i: int) -> None:
                async with sem:
                    t = time.perf_counter()
                    r = await c.get(paths[i % len(paths)])
                    statuses[r.status_code] = statuses.get(r.status_code, 0) + 1
                    if r.status_code == 200:
                        lat.append((time.perf_counter() - t) * 1000)
            t0 = time.perf_counter()
            await asyncio.gather(*(one(i) for i in range(a.n)))
            lat.append(-(time.perf_counter() - t0))  # sentinel: wall time
        return lat

    lat = asyncio.run(run())
    wall = -lat.pop()
    arr = np.array(lat)
    out = {"requests": a.n, "ok": len(arr), "concurrency": a.concurrency, "p50_ms": float(np.percentile(arr, 50)),
           "p95_ms": float(np.percentile(arr, 95)), "p99_ms": float(np.percentile(arr, 99)),
           "rps": len(arr) / wall, "status_counts": statuses, "paths": paths,
           "note": "single uvicorn worker on localhost; start the server with REDLINE_RATE_LIMIT_RPS=100000 so the limiter does not throttle the benchmark"}
    (s.reports_dir / "loadtest.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_promote(a: argparse.Namespace) -> None:
    from redline.pipeline.tracking import ModelRegistry

    reg = ModelRegistry(get_settings().models_dir / "registry.json")
    print("promoted" if reg.promote_if_better("student", "gold_macro_f1") else "kept current production")
    print(json.dumps(reg.production("student"), indent=2))


def cmd_gold(a: argparse.Namespace) -> None:
    import pandas as pd

    from redline.classify.gold import stratified_sample, validate_gold
    from redline.storage import Lake

    lake = Lake(get_settings().lake)
    gold_dir = Path("eval/gold")
    gold_dir.mkdir(parents=True, exist_ok=True)
    if a.action == "export":
        ch = lake.read("changes")
        ch = ch[~ch["is_boilerplate"]].drop_duplicates("text_hash").merge(lake.read("labels")[["text_hash", "label"]], on="text_hash")
        s = stratified_sample(ch.rename(columns={"label": "model_label"}), "model_label", a.n)
        s = s[["text_hash", "accession", "section", "change_type", "prev_text", "text"]].assign(label="", severity="", notes="")
        s.to_csv(gold_dir / "to_label.csv", index=False)
        print(f"wrote {len(s)} rows to {gold_dir / 'to_label.csv'}; label them per eval/labeling_guidelines.md")
    else:
        df = pd.read_csv(gold_dir / "labeled.csv")
        df["severity"] = df["severity"].astype(int)
        validate_gold(df).to_parquet(gold_dir / "gold.parquet", index=False)
        print(f"froze {len(df)} gold rows at {gold_dir / 'gold.parquet'}")


def cmd_ingest_edgar(a: argparse.Namespace) -> None:
    from redline.ingest.edgar import EdgarClient

    s = get_settings()
    if not s.sec_user_agent:
        sys.exit("set SEC_USER_AGENT='Your Name your.email@example.com' (SEC fair-access policy)")
    client = EdgarClient(s.sec_user_agent, s.sec_max_rps)
    idx = asyncio.run(client.index(range(a.start, a.end + 1), tuple(a.forms)))
    if a.ciks:
        idx = idx[idx["cik"].isin(a.ciks)]
    print(f"{len(idx)} filings in index; downloading to {s.raw_dir}")
    res = asyncio.run(client.download(idx, s.raw_dir))
    idx.merge(res, on="accession").to_parquet(s.lake / "edgar_downloads.parquet", index=False)
    print("done. Next: build filings_index with acceptance times + load CRSP/factors (see docs/real-data.md)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="redline", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline (synthetic universe by default)")
    r.add_argument("--source", default="synthetic", choices=["synthetic", "edgar"])
    r.add_argument("--firms", type=int, default=300)
    r.add_argument("--start", type=int, default=2012)
    r.add_argument("--end", type=int, default=2023)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--embedder", default="tfidf")
    r.add_argument("--teacher", default="auto", choices=["auto", "simulated", "claude"])
    r.add_argument("--threshold", type=float, default=0.7, help="student confidence below which the teacher labels")
    r.add_argument("--first-test-year", type=int, default=2016)
    r.add_argument("--steps", nargs="*")
    r.add_argument("--force", action="store_true")
    r.set_defaults(func=cmd_run)

    q = sub.add_parser("sql", help="run SQL against the lake (DuckDB views); use @file.sql for a file")
    q.add_argument("query")
    q.add_argument("--max-rows", type=int, default=40)
    q.set_defaults(func=cmd_sql)

    t = sub.add_parser("tailor", help="role- and level-specific resume/demo/interview pack")
    t.add_argument("--role")
    t.add_argument("--level", default="mid", choices=["junior", "mid", "senior", "staff"])
    t.add_argument("--out")
    t.add_argument("--list", action="store_true")
    t.add_argument("--all", metavar="DIR", help="write every role x level pack into DIR")
    t.set_defaults(func=cmd_tailor)

    s = sub.add_parser("serve", help="start the API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    b = sub.add_parser("bench-api", help="latency benchmark against a running API")
    b.add_argument("--url", default="http://127.0.0.1:8000")
    b.add_argument("--key", default="dev-key")
    b.add_argument("--n", type=int, default=500)
    b.add_argument("--concurrency", type=int, default=10)
    b.set_defaults(func=cmd_bench)

    p = sub.add_parser("promote", help="promote the staging student to production if it is at least as good")
    p.set_defaults(func=cmd_promote)

    g = sub.add_parser("gold", help="export paragraphs to hand-label, or import the labeled CSV")
    g.add_argument("action", choices=["export", "import"])
    g.add_argument("--n", type=int, default=500)
    g.set_defaults(func=cmd_gold)

    e = sub.add_parser("ingest-edgar", help="download real 10-K/10-Q filings from EDGAR")
    e.add_argument("--start", type=int, required=True)
    e.add_argument("--end", type=int, required=True)
    e.add_argument("--forms", nargs="+", default=["10-K", "10-Q"])
    e.add_argument("--ciks", nargs="*", type=int)
    e.set_defaults(func=cmd_ingest_edgar)

    a = ap.parse_args(argv)
    _log(a.verbose)
    a.func(a)


if __name__ == "__main__":
    main()

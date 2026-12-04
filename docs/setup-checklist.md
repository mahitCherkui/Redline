# Setup checklist

Tick these off in order. The first block takes about five minutes and needs no accounts.

## A. Run it locally (no accounts needed)

- [ ] Python 3.11 or 3.12 installed (`python3 --version`)
- [ ] `make setup` (creates `.venv`, installs the package with the `dev`, `quant` and `llm` extras)
- [ ] macOS only, optional: `brew install libomp` so LightGBM loads (otherwise the GBM challenger uses scikit-learn)
- [ ] `make demo` → `reports/report.md` and `reports/metrics.json` exist
- [ ] `make test` → all tests pass
- [ ] `make lint` → ruff and mypy are clean
- [ ] `.venv/bin/redline sql @examples/data/queries.sql` prints six result tables

## B. Try each surface

- [ ] `make serve`, then open http://127.0.0.1:8000/docs and call `/scores` with header `X-API-Key: dev-key`
- [ ] With the API running: `REDLINE_RATE_LIMIT_RPS=100000 make serve` in one terminal, `make bench` in another
- [ ] `.venv/bin/pip install -e ".[dashboard]"`, then `make dashboard`
- [ ] Optional: `docker compose up api dashboard` (Docker Desktop running), then `docker compose run --rm pipeline run`

## C. Make it yours

- [ ] `.venv/bin/redline tailor --list` and pick your role and level
- [ ] `.venv/bin/redline tailor --role <role> --level <level> --out my-pack.md`
- [ ] Read the guide for your discipline: [data](roles/data.md), [AI/ML](roles/ai-ml.md), [software](roles/swe.md)
- [ ] Rehearse the demo script in your pack until it fits in 5 minutes
- [ ] Answer the pack's interview questions out loud, once

## D. Real data (needed before any number goes on a resume)

- [ ] `cp .env.example .env`; set `SEC_USER_AGENT="Your Name you@example.com"`
- [ ] Teacher credentials: `ant auth login`, or set `ANTHROPIC_API_KEY` in `.env`
- [ ] WRDS access for CRSP (through a university or employer), or accept a documented proxy
- [ ] Follow [real-data.md](real-data.md) steps 2–6
- [ ] Hand-label the gold set; get a second labeler for kappa
- [ ] Rerun `redline tailor`: the `[synthetic: …]` markers should be gone

## E. Publish

- [ ] Run `scripts/commit_in_steps.sh` to create the commit history (see below)
- [ ] Create an empty GitHub repository, then `git remote add origin <url>` and `git push -u origin main`
- [ ] Check the Actions tab: `ci` should be green
- [ ] Pin the repository on your profile; put the one-line research question and your headline (real) result in the description
- [ ] Optional: record a 3-minute screen capture of the demo script and link it from the README

### Committing

You asked to commit everything yourself, as a history of small commits rather than one large one. `scripts/commit_in_steps.sh` stages the project in about 40 logical steps (packaging, then each module with its tests, then infra, docs and examples) and commits each with a descriptive message.

```bash
bash scripts/commit_in_steps.sh --dry-run
```

```bash
bash scripts/commit_in_steps.sh
```

The first command prints the plan without touching git. The second creates the commits on your current branch with your own git identity. It refuses to run if anything is already staged, and it never pushes.

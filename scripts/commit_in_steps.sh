#!/usr/bin/env bash
# Commit the Redline project as 20 logical commits (dependency order:
# scaffolding -> core -> each module -> tests -> infra -> CI -> docs -> examples).
#
#   bash scripts/commit_in_steps.sh --dry-run        # print the plan, touch nothing
#   bash scripts/commit_in_steps.sh                  # create the commits on the current branch
#
# Uses your own git identity. Never pushes. Refuses to start if anything is already staged.
# Safe to re-run: steps whose files are already committed are skipped.

set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$(git rev-parse --show-toplevel)"

if [[ $DRY_RUN -eq 0 ]] && ! git diff --cached --quiet; then
  echo "Something is already staged. Commit or unstage it first (git restore --staged .)." >&2
  exit 1
fi

made=0
skipped=0

step() {
  local msg="$1"; shift
  local existing=()
  for p in "$@"; do
    if [[ -e "$p" ]]; then existing+=("$p"); else echo "  ! missing, skipped: $p" >&2; fi
  done
  if [[ ${#existing[@]} -eq 0 ]]; then skipped=$((skipped + 1)); return; fi

  if [[ $DRY_RUN -eq 1 ]]; then
    if [[ -n "$(git status --porcelain --untracked-files=all -- "${existing[@]}")" ]]; then
      made=$((made + 1))
      printf '%3d  %s\n' "$made" "$msg"
      printf '       %s\n' "${existing[@]}"
    else
      skipped=$((skipped + 1))
    fi
    return
  fi

  git add -- "${existing[@]}"
  if git diff --cached --quiet; then
    skipped=$((skipped + 1))
    return
  fi
  git commit --quiet -m "$msg"
  made=$((made + 1))
  printf '%3d  %s\n' "$made" "$msg"
}

# ---------------------------------------------------------------- 20 commits
step "chore: add project packaging, Makefile, gitignore and env template" \
  pyproject.toml Makefile .gitignore .env.example
step "feat(core): add settings, frozen change taxonomy, text hashing, Parquet lake and validation" \
  src/redline/__init__.py src/redline/config.py src/redline/taxonomy.py src/redline/text.py \
  src/redline/storage.py src/redline/validation
step "feat(ingest): add synthetic SEC universe, rate-limited EDGAR client and filing parser" \
  src/redline/ingest
step "feat(reference): add point-in-time CIK-PERMNO mapping and CRSP / Ken French loaders" \
  src/redline/reference
step "feat(diff): align paragraphs with Hungarian matching, add redlines and MinHash boilerplate detection" \
  src/redline/diff
step "feat(classify): add Claude teacher with structured outputs, versioned prompt and label cache" \
  src/redline/classify/__init__.py src/redline/classify/prompts.py src/redline/classify/cache.py \
  src/redline/classify/teacher.py
step "feat(classify): add distilled student, baselines, calibration, confidence routing and gold-set evaluation" \
  src/redline/classify/baselines.py src/redline/classify/calibration.py src/redline/classify/student.py \
  src/redline/classify/routing.py src/redline/classify/evaluate.py src/redline/classify/gold.py \
  src/redline/classify/hf_student.py
step "feat(research): add point-in-time features, sorts, factor alpha, event study and statistics" \
  src/redline/features src/redline/research/__init__.py src/redline/research/stats.py \
  src/redline/research/sorts.py src/redline/research/factor.py src/redline/research/event_study.py \
  src/redline/research/signal.py
step "feat(research): add purged walk-forward and the similarity vs LLM ablation backtest" \
  src/redline/research/walkforward.py src/redline/research/backtest.py
step "feat(portfolio): add cost model, neutral cvxpy optimizer and append-only paper ledger" \
  src/redline/portfolio
step "feat(pipeline): add fingerprinted DAG, tracking, registry, monitoring, report and Prefect flow" \
  src/redline/pipeline
step "feat(api): add FastAPI service with auth, rate limiting, caching, hybrid search and cited answers" \
  src/redline/search src/redline/api
step "feat(cli): add redline CLI and role-tailored career packs" \
  src/redline/careers src/redline/cli.py
step "test: add unit, integration and load tests plus the test report generator" \
  tests scripts/test_report.py
step "feat(dashboard): add Streamlit redline viewer and paper-portfolio view" \
  dashboard
step "build: add Dockerfile, docker compose, warehouse schema and Terraform" \
  infra docker-compose.yml
step "ci: add lint/type/test workflow, scheduled run and image deploy" \
  .github
step "docs: add architecture, real-data guide, labeling guidelines and setup checklist" \
  docs/architecture.md docs/real-data.md docs/setup-checklist.md eval
step "docs: add role guides, worked examples, sample run and role packs" \
  docs/roles examples
step "docs: rewrite README and add the step-by-step commit script" \
  README.md scripts/commit_in_steps.sh

# ---------------------------------------------------------------- anything left over
leftover="$(git status --porcelain --untracked-files=all)"
if [[ $DRY_RUN -eq 1 ]]; then
  echo
  echo "Dry run: $made commits planned. Nothing was changed."
  exit 0
fi
echo
echo "Created $made commits ($skipped steps had nothing new)."
if [[ -n "$leftover" ]]; then
  echo "Not committed by this script (review, then commit or ignore):"
  echo "$leftover"
fi
echo "Next: git log --oneline | head -80, then git push when you're ready."

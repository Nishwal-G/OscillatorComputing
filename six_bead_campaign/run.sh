#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-$PWD/.venv/bin/python}"
out="${SIX_OUT:-results/six_bead_T}"
workers="${WORKERS:-48}"
chains="${CHAINS:-48}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
driver=six_bead_campaign/campaign.py
if [[ ! -x "$py" ]]; then echo "Set PYTHON to your working project interpreter." >&2; exit 1; fi
case "${1:-help}" in
  check)
    "$py" -c 'import sys,numpy,pandas,matplotlib; from rowerlib.eventlab.analysis import phase_knots; from rowerlib.simulation import run_simulation; print(sys.executable)'
    test -x src/rowers_events || { echo "Build the event-enabled src/rowers_events first." >&2; exit 1; }
    ;;
  benchmark) shift; "$py" -u "$driver" benchmark --out "$out" "$@" ;;
  pilot|search)
    stage="$1"; shift
    n="${ITERATIONS:-1000}"
    if [[ "$stage" == pilot ]]; then n=2; fi
    "$py" -u "$driver" search --out "$out" --workers "$workers" --chains "$chains" --iterations "$n" "$@"
    ;;
  select) shift; "$py" -u "$driver" select --out "$out" --workers "$workers" "$@" ;;
  reports) shift; "$py" -u "$driver" reports --out "$out" --workers "${REPORT_WORKERS:-12}" "$@" ;;
  pack)
    "$py" - "$out" <<'PY'
import json,sys,tarfile
from pathlib import Path
out=Path(sys.argv[1])
report=out / Path(json.loads((out/"selection.json").read_text())["report"]).name
archive=out/(report.name+"_review.tar.gz")
with tarfile.open(archive.with_suffix(".tmp"),"w:gz") as tar:
    for filename in ["selection.json","baseline.json","proposal_summary.csv","seven_bead_benchmark.csv","search_history.csv","search_progress.png","validation.csv","settings.json"]:
        path=out/filename
        if path.exists(): tar.add(path,arcname=filename)
    paths=set(report.rglob("*.png"))|set(report.glob("characterisation/*/full/*.csv"))|set(report.glob("characterisation/*/phase_circles/*.csv"))|set(report.glob("messages/*/*.csv"))|set(report.glob("source/*/baseline/score.json"))
    for p in sorted(paths): tar.add(p,arcname=p.relative_to(out))
archive.with_suffix(".tmp").replace(archive)
print(archive)
PY
    ;;
  *) echo "Use check, benchmark, pilot, search, select, reports or pack." ;;
esac

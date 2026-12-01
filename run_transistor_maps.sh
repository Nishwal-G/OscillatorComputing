#!/usr/bin/env bash
# Run on the blade server. No local simulation is needed.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-plan}"
cores="${2:-10}"
if ! [[ "$cores" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Worker count must be a positive integer.' >&2
  exit 2
fi
if [[ ! -x .venv/bin/python ]]; then
  echo 'Missing .venv/bin/python. Activate/install the project environment on the server first.' >&2
  exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
config="${ROWER_MAP_CONFIG:-results/transistor_device_7/search_fast/best.json}"
settings="${ROWER_MAP_SETTINGS:-templates/computing/transistor_maps.json}"
out="${ROWER_MAP_OUT:-results/transistor_device_7/maps_3}"
args=(--config "$config" --settings "$settings" --out "$out" --map all --runs 10 --cores "$cores" --dt-divisor 2 --seed 645250000)
case "$mode" in
  plan) args+=(--plan-only) ;;
  smoke) args+=(--smoke --out "${out}_smoke") ;;
  all) ;;
  resume) args+=(--resume) ;;
  report) args=(--report-only --out "$out") ;;
  *) echo 'Usage: bash run_transistor_maps.sh plan|smoke|all|resume|report [allocated_workers]' >&2; exit 2 ;;
esac
exec .venv/bin/python -u rowers.py transistor-maps "${args[@]}"

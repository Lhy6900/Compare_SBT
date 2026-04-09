#!/usr/bin/env bash

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BENCHMARK_SCRIPT="${SCRIPT_DIR}/run_tracking_benchmark.py"
COMMON_DEFAULTS="${SCRIPT_DIR}/common_defaults.sh"
[[ -f "${COMMON_DEFAULTS}" ]] || {
  echo "Error: Missing shared defaults: ${COMMON_DEFAULTS}" >&2
  exit 2
}
# shellcheck source=/dev/null
source "${COMMON_DEFAULTS}"
DEFAULT_VENV_PYTHON="${COMPARE_SBT_DEFAULT_VENV_PYTHON}"

usage() {
  cat <<'EOF'
Usage:
  run_tracking_benchmark_batch.sh --log-root LOG_ROOT [options] NPZ [NPZ ...]

Description:
  For each UnifiedTrajectory NPZ, run:
    - bfm      -> --policy bfm_tracking
    - sonic    -> --policy sonic
    - twist    -> --policy twist
    - decoupled -> --policy decoupled

  Outputs are stored at:
    LOG_ROOT/<trajectory_name>/bfm
    LOG_ROOT/<trajectory_name>/sonic
    LOG_ROOT/<trajectory_name>/twist
    LOG_ROOT/<trajectory_name>/decoupled

  Each policy directory contains files emitted by run_tracking_benchmark.py,
  such as step_log.npz, summary.json, summary.csv, reference.mp4,
  tracking.mp4, compare.mp4, run.log, and for BFM also tracking_ctx.pkl.

Examples:
  bash compare_SBT/scripts/run_tracking_benchmark_batch.sh \
    --log-root /home/ubuntu/unitracker/compare_SBT/log \
    /tmp/walk1_subject1_unified.npz \
    /tmp/walk2_subject3_unified.npz

  bash compare_SBT/scripts/run_tracking_benchmark_batch.sh \
    --log-root /home/ubuntu/unitracker/compare_SBT/log \
    --max-steps 2000 \
    --xml-source sonic \
    --passive-source original \
    /tmp/walk1_subject1_unified.npz

Options:
  --log-root PATH         Required. Root directory for benchmark outputs.
  --python PATH           Python executable. Default: BFM-Zero .venv, then
                          $PYTHON_BIN, then python, then python3.
  --xml-source VALUE      Forwarded to run_tracking_benchmark.py.
  --passive-source VALUE  Forwarded to run_tracking_benchmark.py.
  --init-steps N          Forwarded to run_tracking_benchmark.py.
  --max-steps N           Forwarded to run_tracking_benchmark.py.
  --encoder-mode-id N     Forwarded to run_tracking_benchmark.py.
  --twist-device VALUE    Forwarded to run_tracking_benchmark.py.
  --video-width N         Forwarded to run_tracking_benchmark.py.
  --video-height N        Forwarded to run_tracking_benchmark.py.
  --video-fps N           Forwarded to run_tracking_benchmark.py.
  --record-mp4            Enable MP4 recording. Default behavior.
  --no-record-mp4         Disable MP4 recording.
  Note: when MP4 recording is enabled, run_tracking_benchmark.py now emits
        reference.mp4, tracking.mp4, and compare.mp4 by default.
  -h, --help              Show this message.
EOF
}

die() {
  echo "Error: $*" >&2
  exit 2
}

require_value() {
  if [[ $# -lt 2 ]]; then
    die "Missing value for $1"
  fi
}

resolve_python_bin() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    printf '%s\n' "${PYTHON_BIN}"
    return
  fi
  if [[ -x "${DEFAULT_VENV_PYTHON}" ]]; then
    printf '%s\n' "${DEFAULT_VENV_PYTHON}"
    return
  fi
  if command -v python >/dev/null 2>&1; then
    command -v python
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return
  fi
  die "Could not find a usable Python executable. Pass one with --python."
}

trajectory_dir_name() {
  local npz_path="$1"
  local name
  name="$(basename -- "${npz_path}")"
  name="${name%.npz}"
  name="${name%_unified}"
  printf '%s\n' "${name}"
}

run_one_policy() {
  local policy_dir_name="$1"
  local policy_name="$2"
  local npz_path="$3"
  local trajectory_dir="$4"
  local policy_output_dir="${trajectory_dir}/${policy_dir_name}"
  local run_log="${policy_output_dir}/run.log"
  local cmd=(
    "${PYTHON_BIN}"
    "${BENCHMARK_SCRIPT}"
    --policy "${policy_name}"
    --unified-trajectory-file "${npz_path}"
    --output-dir "${policy_output_dir}"
  )

  mkdir -p "${policy_output_dir}"

  if [[ -n "${XML_SOURCE}" ]]; then
    cmd+=(--xml-source "${XML_SOURCE}")
  fi
  if [[ -n "${PASSIVE_SOURCE}" ]]; then
    cmd+=(--passive-source "${PASSIVE_SOURCE}")
  fi
  if [[ -n "${INIT_STEPS}" ]]; then
    cmd+=(--init-steps "${INIT_STEPS}")
  fi
  if [[ -n "${MAX_STEPS}" ]]; then
    cmd+=(--max-steps "${MAX_STEPS}")
  fi
  if [[ -n "${ENCODER_MODE_ID}" ]]; then
    cmd+=(--encoder-mode-id "${ENCODER_MODE_ID}")
  fi
  if [[ -n "${TWIST_DEVICE}" ]]; then
    cmd+=(--twist-device "${TWIST_DEVICE}")
  fi
  if [[ -n "${VIDEO_WIDTH}" ]]; then
    cmd+=(--video-width "${VIDEO_WIDTH}")
  fi
  if [[ -n "${VIDEO_HEIGHT}" ]]; then
    cmd+=(--video-height "${VIDEO_HEIGHT}")
  fi
  if [[ -n "${VIDEO_FPS}" ]]; then
    cmd+=(--video-fps "${VIDEO_FPS}")
  fi
  if [[ "${RECORD_MP4}" -eq 1 ]]; then
    cmd+=(--record-mp4)
  fi

  echo
  echo "==> Running ${policy_dir_name} on ${npz_path}"
  echo "    output_dir: ${policy_output_dir}"
  printf '    command:'
  printf ' %q' "${cmd[@]}"
  printf '\n'

  if (
    cd "${PROJECT_ROOT}" &&
    "${cmd[@]}"
  ) 2>&1 | tee "${run_log}"; then
    echo "    status: ok"
    return 0
  fi

  echo "    status: failed"
  return 1
}

LOG_ROOT=""
PYTHON_BIN="${PYTHON_BIN:-}"
XML_SOURCE="${COMPARE_SBT_DEFAULT_XML_SOURCE}"
PASSIVE_SOURCE="${COMPARE_SBT_DEFAULT_PASSIVE_SOURCE}"
INIT_STEPS=""
MAX_STEPS=""
ENCODER_MODE_ID=""
TWIST_DEVICE=""
VIDEO_WIDTH=""
VIDEO_HEIGHT=""
VIDEO_FPS=""
RECORD_MP4=1
NPZ_PATHS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --log-root)
      require_value "$@"
      LOG_ROOT="$2"
      shift 2
      ;;
    --python)
      require_value "$@"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --xml-source)
      require_value "$@"
      XML_SOURCE="$2"
      shift 2
      ;;
    --passive-source)
      require_value "$@"
      PASSIVE_SOURCE="$2"
      shift 2
      ;;
    --init-steps)
      require_value "$@"
      INIT_STEPS="$2"
      shift 2
      ;;
    --max-steps)
      require_value "$@"
      MAX_STEPS="$2"
      shift 2
      ;;
    --encoder-mode-id)
      require_value "$@"
      ENCODER_MODE_ID="$2"
      shift 2
      ;;
    --twist-device)
      require_value "$@"
      TWIST_DEVICE="$2"
      shift 2
      ;;
    --video-width)
      require_value "$@"
      VIDEO_WIDTH="$2"
      shift 2
      ;;
    --video-height)
      require_value "$@"
      VIDEO_HEIGHT="$2"
      shift 2
      ;;
    --video-fps)
      require_value "$@"
      VIDEO_FPS="$2"
      shift 2
      ;;
    --record-mp4)
      RECORD_MP4=1
      shift
      ;;
    --no-record-mp4)
      RECORD_MP4=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      while [[ $# -gt 0 ]]; do
        NPZ_PATHS+=("$1")
        shift
      done
      ;;
    -*)
      die "Unknown option: $1"
      ;;
    *)
      NPZ_PATHS+=("$1")
      shift
      ;;
  esac
done

[[ -n "${LOG_ROOT}" ]] || die "--log-root is required"
[[ ${#NPZ_PATHS[@]} -gt 0 ]] || die "At least one NPZ path is required"
[[ -f "${BENCHMARK_SCRIPT}" ]] || die "Benchmark script not found: ${BENCHMARK_SCRIPT}"
PYTHON_BIN="$(resolve_python_bin)"

case "${XML_SOURCE}" in
  sonic|bfm) ;;
  *)
    die "--xml-source must be one of: sonic, bfm"
    ;;
esac

case "${PASSIVE_SOURCE}" in
  original|sonic|bfm) ;;
  *)
    die "--passive-source must be one of: original, sonic, bfm"
    ;;
esac

mkdir -p "${LOG_ROOT}"

POLICY_DIR_NAMES=("bfm" "sonic" "twist" "decoupled")
POLICY_NAMES=("bfm_tracking" "sonic" "twist" "decoupled")
FAILURES=0
FAILED_RUNS=()

for npz_path in "${NPZ_PATHS[@]}"; do
  if [[ ! -f "${npz_path}" ]]; then
    echo
    echo "==> Skipping missing NPZ: ${npz_path}"
    FAILURES=$((FAILURES + 1))
    FAILED_RUNS+=("${npz_path} (missing)")
    continue
  fi

  trajectory_name="$(trajectory_dir_name "${npz_path}")"
  trajectory_dir="${LOG_ROOT}/${trajectory_name}"

  echo
  echo "============================================================"
  echo "Trajectory: ${npz_path}"
  echo "Output root: ${trajectory_dir}"
  echo "============================================================"

  for i in "${!POLICY_NAMES[@]}"; do
    if ! run_one_policy \
      "${POLICY_DIR_NAMES[$i]}" \
      "${POLICY_NAMES[$i]}" \
      "${npz_path}" \
      "${trajectory_dir}"; then
      FAILURES=$((FAILURES + 1))
      FAILED_RUNS+=("${trajectory_name}/${POLICY_DIR_NAMES[$i]}")
    fi
  done
done

echo
echo "Finished batch benchmark."
if [[ "${FAILURES}" -gt 0 ]]; then
  echo "Failed runs (${FAILURES}):"
  for failed_run in "${FAILED_RUNS[@]}"; do
    echo "  - ${failed_run}"
  done
  exit 1
fi

echo "All runs completed successfully."

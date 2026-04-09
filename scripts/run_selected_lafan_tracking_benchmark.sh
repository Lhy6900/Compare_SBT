#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONVERT_SCRIPT="${SCRIPT_DIR}/convert_bfm_lafan_to_unified_trajectory.py"
BATCH_SCRIPT="${SCRIPT_DIR}/run_tracking_benchmark_batch.sh"
COMMON_DEFAULTS="${SCRIPT_DIR}/common_defaults.sh"
[[ -f "${COMMON_DEFAULTS}" ]] || {
  echo "Error: Missing shared defaults: ${COMMON_DEFAULTS}" >&2
  exit 2
}
# shellcheck source=/dev/null
source "${COMMON_DEFAULTS}"
DEFAULT_VENV_PYTHON="${COMPARE_SBT_DEFAULT_VENV_PYTHON}"
DEFAULT_LAFAN_PATH="${COMPARE_SBT_DEFAULT_LAFAN_PATH}"
DEFAULT_LOG_ROOT="${COMPARE_SBT_DEFAULT_LOG_ROOT}"
DEFAULT_NPZ_DIR="${COMPARE_SBT_DEFAULT_NPZ_DIR}"
DEFAULT_MOTIONS=("${COMPARE_SBT_DEFAULT_SELECTED_MOTIONS[@]}")

usage() {
  cat <<'EOF'
Usage:
  run_selected_lafan_tracking_benchmark.sh [options]

Description:
  Convert selected motions from BFM-Zero lafan_29dof.pkl into UnifiedTrajectory
  NPZ files, then run compare_SBT tracking benchmark for
  bfm / sonic / twist / decoupled.

Default motions:
  walk3_subject4
  walk4_subject1
  run2_subject4
  jumps1_subject1
  fallAndGetUp1_subject1
  fightAndSports1_subject4

Outputs:
  Converted NPZ files:
    /tmp/compare_sbt_selected_lafan_npz/<motion>_unified.npz

  Benchmark logs:
    /home/ubuntu/unitracker/compare_SBT/log/<motion>/bfm
    /home/ubuntu/unitracker/compare_SBT/log/<motion>/sonic
    /home/ubuntu/unitracker/compare_SBT/log/<motion>/twist
    /home/ubuntu/unitracker/compare_SBT/log/<motion>/decoupled

  Each policy directory now includes:
    reference.mp4   # reference motion playback
    tracking.mp4    # policy rollout
    compare.mp4     # side-by-side reference vs policy
    step_log.npz / summary.json / summary.csv

Examples:
  bash compare_SBT/scripts/run_selected_lafan_tracking_benchmark.sh

  bash compare_SBT/scripts/run_selected_lafan_tracking_benchmark.sh \
    --max-steps 2000 \
    --no-record-mp4

  bash compare_SBT/scripts/run_selected_lafan_tracking_benchmark.sh \
    --motion walk3_subject4 \
    --motion walk4_subject1

Options:
  --motion NAME           Motion name to evaluate. Repeatable. If omitted,
                          the 6 default motions above are used.
  --lafan-path PATH       Path to lafan_29dof.pkl.
  --npz-dir PATH          Directory for converted UnifiedTrajectory NPZ files.
  --log-root PATH         Root directory for benchmark outputs.
  --python PATH           Python executable. Default: BFM-Zero .venv, then
                          $PYTHON_BIN, then python, then python3.
  --xml-source VALUE      Passed to conversion and benchmark scripts.
  --passive-source VALUE  Passed to benchmark script.
  --init-steps N          Passed to benchmark script.
  --max-steps N           Passed to benchmark script.
  --encoder-mode-id N     Passed to benchmark script.
  --twist-device VALUE    Passed to benchmark script.
  --video-width N         Passed to benchmark script.
  --video-height N        Passed to benchmark script.
  --video-fps N           Passed to benchmark script.
  --record-mp4            Enable MP4 recording. Default behavior.
  --no-record-mp4         Disable MP4 recording.
  --force-regenerate      Rebuild NPZ files even if they already exist.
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

LAFAN_PATH="${DEFAULT_LAFAN_PATH}"
NPZ_DIR="${DEFAULT_NPZ_DIR}"
LOG_ROOT="${DEFAULT_LOG_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-}"
XML_SOURCE="${COMPARE_SBT_DEFAULT_XML_SOURCE}"
PASSIVE_SOURCE="${COMPARE_SBT_DEFAULT_SELECTED_LAFAN_PASSIVE_SOURCE}"
INIT_STEPS=""
MAX_STEPS=""
ENCODER_MODE_ID=""
TWIST_DEVICE=""
VIDEO_WIDTH=""
VIDEO_HEIGHT=""
VIDEO_FPS=""
RECORD_MP4=1
FORCE_REGENERATE=0
MOTIONS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --motion)
      require_value "$@"
      MOTIONS+=("$2")
      shift 2
      ;;
    --lafan-path)
      require_value "$@"
      LAFAN_PATH="$2"
      shift 2
      ;;
    --npz-dir)
      require_value "$@"
      NPZ_DIR="$2"
      shift 2
      ;;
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
    --force-regenerate)
      FORCE_REGENERATE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1"
      ;;
  esac
done

[[ -f "${CONVERT_SCRIPT}" ]] || die "Convert script not found: ${CONVERT_SCRIPT}"
[[ -f "${BATCH_SCRIPT}" ]] || die "Batch script not found: ${BATCH_SCRIPT}"
[[ -f "${LAFAN_PATH}" ]] || die "LaFan file not found: ${LAFAN_PATH}"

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

PYTHON_BIN="$(resolve_python_bin)"

if [[ ${#MOTIONS[@]} -eq 0 ]]; then
  MOTIONS=("${DEFAULT_MOTIONS[@]}")
fi

mkdir -p "${NPZ_DIR}" "${LOG_ROOT}"

NPZ_PATHS=()

for motion_name in "${MOTIONS[@]}"; do
  output_npz="${NPZ_DIR}/${motion_name}_unified.npz"
  NPZ_PATHS+=("${output_npz}")

  if [[ "${FORCE_REGENERATE}" -eq 0 && -f "${output_npz}" ]]; then
    echo "Reusing existing UnifiedTrajectory: ${output_npz}"
    continue
  fi

  echo
  echo "==> Converting ${motion_name}"
  echo "    lafan_path: ${LAFAN_PATH}"
  echo "    output_npz: ${output_npz}"

  (
    cd "${PROJECT_ROOT}" &&
    "${PYTHON_BIN}" "${CONVERT_SCRIPT}" \
      --lafan-path "${LAFAN_PATH}" \
      --motion-name "${motion_name}" \
      --xml-source "${XML_SOURCE}" \
      --output "${output_npz}"
  )
done

BATCH_CMD=(
  bash
  "${BATCH_SCRIPT}"
  --log-root "${LOG_ROOT}"
  --python "${PYTHON_BIN}"
  --xml-source "${XML_SOURCE}"
  --passive-source "${PASSIVE_SOURCE}"
)

if [[ -n "${INIT_STEPS}" ]]; then
  BATCH_CMD+=(--init-steps "${INIT_STEPS}")
fi
if [[ -n "${MAX_STEPS}" ]]; then
  BATCH_CMD+=(--max-steps "${MAX_STEPS}")
fi
if [[ -n "${ENCODER_MODE_ID}" ]]; then
  BATCH_CMD+=(--encoder-mode-id "${ENCODER_MODE_ID}")
fi
if [[ -n "${TWIST_DEVICE}" ]]; then
  BATCH_CMD+=(--twist-device "${TWIST_DEVICE}")
fi
if [[ -n "${VIDEO_WIDTH}" ]]; then
  BATCH_CMD+=(--video-width "${VIDEO_WIDTH}")
fi
if [[ -n "${VIDEO_HEIGHT}" ]]; then
  BATCH_CMD+=(--video-height "${VIDEO_HEIGHT}")
fi
if [[ -n "${VIDEO_FPS}" ]]; then
  BATCH_CMD+=(--video-fps "${VIDEO_FPS}")
fi
if [[ "${RECORD_MP4}" -eq 1 ]]; then
  BATCH_CMD+=(--record-mp4)
else
  BATCH_CMD+=(--no-record-mp4)
fi

BATCH_CMD+=(--)
BATCH_CMD+=("${NPZ_PATHS[@]}")

echo
echo "Selected motions:"
for motion_name in "${MOTIONS[@]}"; do
  echo "  - ${motion_name}"
done

echo
echo "Launching benchmark batch..."
printf 'Command:'
printf ' %q' "${BATCH_CMD[@]}"
printf '\n'

(
  cd "${PROJECT_ROOT}" &&
  "${BATCH_CMD[@]}"
)

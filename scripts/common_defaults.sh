#!/usr/bin/env bash

# Shared default runtime config for compare_SBT shell entrypoints.

COMPARE_SBT_COMMON_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPARE_SBT_PROJECT_ROOT="$(cd "${COMPARE_SBT_COMMON_SCRIPT_DIR}/.." && pwd)"
COMPARE_SBT_WORKSPACE_ROOT="$(cd "${COMPARE_SBT_PROJECT_ROOT}/.." && pwd)"

COMPARE_SBT_DEFAULT_VENV_PYTHON="${COMPARE_SBT_WORKSPACE_ROOT}/bfm/BFM-Zero/.venv/bin/python"
COMPARE_SBT_DEFAULT_LAFAN_PATH="${COMPARE_SBT_WORKSPACE_ROOT}/bfm/BFM-Zero/humanoidverse/data/lafan_29dof.pkl"
COMPARE_SBT_DEFAULT_LOG_ROOT="${COMPARE_SBT_PROJECT_ROOT}/log"
COMPARE_SBT_DEFAULT_NPZ_DIR="/tmp/compare_sbt_selected_lafan_npz"

COMPARE_SBT_DEFAULT_XML_SOURCE="sonic"
COMPARE_SBT_DEFAULT_PASSIVE_SOURCE="original"
COMPARE_SBT_DEFAULT_SELECTED_LAFAN_PASSIVE_SOURCE="bfm"

COMPARE_SBT_DEFAULT_SELECTED_MOTIONS=(
  "walk3_subject4"
  "walk4_subject1"
  "run2_subject4"
  "jumps1_subject1"
  "fallAndGetUp1_subject1"
  "fightAndSports1_subject4"
)

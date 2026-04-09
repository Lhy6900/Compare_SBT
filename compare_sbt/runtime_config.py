"""Central runtime defaults shared by compare_SBT entry scripts.

`baseline.py` freezes framework/model assets. This module centralizes runtime
knobs (CLI defaults, preset choices, output roots) so live/benchmark scripts
and helper bash scripts do not drift.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from .baseline import FrameworkPaths

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
LOG_ROOT: Final[Path] = PROJECT_ROOT / "log"
PLOT_ROOT: Final[Path] = PROJECT_ROOT / "plot"
ARTIFACT_ROOT: Final[Path] = PROJECT_ROOT / "artifacts"
TRACKING_BENCHMARK_ARTIFACT_ROOT: Final[Path] = ARTIFACT_ROOT / "tracking_benchmark"

XML_SOURCE_CHOICES: Final[tuple[str, ...]] = ("sonic", "bfm")
PASSIVE_SOURCE_CHOICES: Final[tuple[str, ...]] = ("original", "sonic", "bfm")
POLICY_CHOICES: Final[tuple[str, ...]] = ("twist", "sonic", "bfm_tracking", "decoupled")
TWIST_MIMIC_SOURCE_CHOICES: Final[tuple[str, ...]] = ("default", "file")
SONIC_TOKEN_SOURCE_CHOICES: Final[tuple[str, ...]] = ("zero", "fixed", "external", "encoder")
DECOUPLED_ADAPTER_VERSION_CHOICES: Final[tuple[str, ...]] = ("v1", "v2")
DECOUPLED_UPPER_BODY_SOURCE_CHOICES: Final[tuple[str, ...]] = ("default", "file")

DEFAULT_XML_SOURCE: Final[str] = "sonic"
DEFAULT_PASSIVE_SOURCE: Final[str] = "original"
DEFAULT_SONIC_TOKEN_SOURCE: Final[str] = "encoder"
DEFAULT_SONIC_ENCODER_MODE_ID: Final[int] = 0
DEFAULT_TWIST_DEVICE: Final[str] = "cpu"

DEFAULT_BFM_TRACKING_LIVE_INIT_STEPS: Final[int] = 10
DEFAULT_BFM_GOAL_LIVE_INIT_STEPS: Final[int] = 500
DEFAULT_TRACKING_BENCHMARK_INIT_STEPS: Final[int] = 5
DEFAULT_TRACKING_BENCHMARK_FAILURE_ROOT_Z_THRESHOLD_M: Final[float] = 0.5
DEFAULT_TRACKING_BENCHMARK_FAILURE_STREAK_STEPS: Final[int] = 50
DEFAULT_TRACKING_BENCHMARK_VIDEO_WIDTH: Final[int] = 1280
DEFAULT_TRACKING_BENCHMARK_VIDEO_HEIGHT: Final[int] = 720

DEFAULT_DECOUPLED_LIVE_ADAPTER_VERSION: Final[str] = "v2"
DEFAULT_DECOUPLED_V2_ENABLE_WAIST_TO_TORSO_RPY: Final[bool] = True
DEFAULT_DECOUPLED_V2_USE_INTERNAL_WAYPOINT_DEMO: Final[bool] = True
DEFAULT_DECOUPLED_V2_DEMO_WAYPOINT_TIMES_S: Final[tuple[float, ...]] = (0.0, 2.0, 4.0)
DEFAULT_DECOUPLED_V2_DEMO_NAVIGATE_CMDS: Final[tuple[tuple[float, float, float], ...]] = (
    (0.0, 0.0, 0.0),
    (0.15, 0.0, 0.0),
    (0.0, 0.0, 0.0),
)
DEFAULT_DECOUPLED_V2_DEMO_BASE_HEIGHTS: Final[tuple[float, ...]] = (0.74, 0.76, 0.74)
DEFAULT_DECOUPLED_V2_DEMO_UPPER_BODY_OFFSETS: Final[tuple[tuple[float, ...], ...]] = (
    (0.0,) * 17,
    (
        0.0,
        0.0,
        0.08,
        0.0,
        0.15,
        0.0,
        0.10,
        0.0,
        0.0,
        0.0,
        0.0,
        -0.15,
        0.0,
        0.10,
        0.0,
        0.0,
        0.0,
    ),
    (0.0,) * 17,
)

DEFAULT_SELECTED_LAFAN_MOTIONS: Final[tuple[str, ...]] = (
    "walk3_subject4",
    "walk4_subject1",
    "run2_subject4",
    "jumps1_subject1",
    "fallAndGetUp1_subject1",
    "fightAndSports1_subject4",
)
DEFAULT_SELECTED_LAFAN_TMP_DIR: Final[str] = "/tmp/compare_sbt_selected_lafan_npz"


def resolve_xml_path(paths: FrameworkPaths, xml_source: str) -> str:
    if xml_source == "sonic":
        return paths.sonic_g1_29dof_xml
    if xml_source == "bfm":
        return paths.bfm_scene_xml
    raise ValueError(f"Unsupported xml_source: {xml_source}")


def resolve_passive_reference_xml(paths: FrameworkPaths, passive_source: str) -> str | None:
    if passive_source == "original":
        return None
    if passive_source == "sonic":
        return paths.sonic_g1_29dof_xml
    if passive_source == "bfm":
        return paths.bfm_scene_xml
    raise ValueError(f"Unsupported passive_source: {passive_source}")


def default_tracking_benchmark_output_dir(policy_name: str, motion_name: str) -> Path:
    return TRACKING_BENCHMARK_ARTIFACT_ROOT / f"{policy_name}_{motion_name}"

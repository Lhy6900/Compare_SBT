"""compare_sbt package.

This repo is intended to be a small, explicit benchmark harness with:
- a unified MuJoCo plant (`UnifiedMujocoPlant`)
- per-framework adapters (BFM / SONIC / TWIST) built on top

Baseline constants are intentionally hardcoded (absolute paths) per the project
requirements in `unisim.md`.
"""

from .unified_trajectory import (
    UNIFIED_TRAJECTORY_SCHEMA_VERSION,
    UnifiedTrajectory,
)
from .unified_trajectory_importers import (
    import_bfm_lafan_motion_to_unified_trajectory,
    list_bfm_lafan_motion_names,
)
from .bfm_tracking_ctx import (
    compile_bfm_tracking_ctx_from_unified_trajectory,
    save_bfm_tracking_ctx_from_unified_trajectory,
)
from .benchmark_logging import (
    TRACKING_BENCHMARK_LOG_SCHEMA_VERSION,
    TrackingBenchmarkLog,
)
from .benchmark_metrics import (
    TrackingBenchmarkSummary,
    evaluate_tracking_benchmark_log,
)
from .benchmark_runner import run_tracking_benchmark

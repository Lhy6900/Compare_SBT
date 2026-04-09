from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from compare_sbt import (  # noqa: E402
    UnifiedTrajectory,
    save_bfm_tracking_ctx_from_unified_trajectory,
)
from compare_sbt.baseline import FrameworkPaths  # noqa: E402


def main() -> None:
    paths = FrameworkPaths()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--unified-trajectory-file",
        required=True,
        help="Input UnifiedTrajectory NPZ file.",
    )
    parser.add_argument(
        "--model-folder",
        default=paths.bfm_zero_model_folder,
        help="BFM-Zero outer model folder containing checkpoint/ and config.json.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for BFM-Zero backward_map/project_z compilation.",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    trajectory = UnifiedTrajectory.load_npz(args.unified_trajectory_file)
    output_path = (
        Path(args.output)
        if args.output is not None
        else Path(PROJECT_ROOT) / "artifacts" / "bfm_tracking_ctx" / f"{trajectory.motion_name}.pkl"
    )

    ctx = save_bfm_tracking_ctx_from_unified_trajectory(
        trajectory,
        output_path,
        model_folder=args.model_folder,
        device=args.device,
    )

    print("UnifiedTrajectory:", args.unified_trajectory_file)
    print("motion_name:", trajectory.motion_name)
    print("model_folder:", args.model_folder)
    print("Saved ctx:", output_path)
    print("ctx_shape:", ctx.shape)
    print("ctx_dtype:", ctx.dtype)


if __name__ == "__main__":
    main()

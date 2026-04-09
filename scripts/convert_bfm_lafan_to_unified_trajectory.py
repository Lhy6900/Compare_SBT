from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from compare_sbt.baseline import FrameworkPaths
from compare_sbt.runtime_config import DEFAULT_XML_SOURCE, XML_SOURCE_CHOICES
from compare_sbt.unified_trajectory_importers import (
    import_bfm_lafan_motion_to_unified_trajectory,
    list_bfm_lafan_motion_names,
)


def main() -> None:
    paths = FrameworkPaths()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lafan-path",
        default=paths.bfm_zero_lafan_29dof_pkl,
        help="Path to BFM-Zero lafan_29dof.pkl",
    )
    parser.add_argument("--motion-name")
    parser.add_argument("--list-motions", action="store_true")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument(
        "--xml-source",
        choices=XML_SOURCE_CHOICES,
        default=DEFAULT_XML_SOURCE,
    )
    parser.add_argument(
        "--body-config-path",
        default=paths.bfm_zero_g1_29dof_yaml,
        help="Path to BFM-Zero g1_29dof.yaml for body_names order.",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    if args.list_motions:
        for name in list_bfm_lafan_motion_names(args.lafan_path):
            print(name)
        return

    if not args.motion_name:
        raise ValueError("--motion-name is required unless --list-motions is used")

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path(PROJECT_ROOT) / "artifacts" / "unified_trajectory" / f"{args.motion_name}.npz"
    )

    traj = import_bfm_lafan_motion_to_unified_trajectory(
        lafan_path=args.lafan_path,
        motion_name=args.motion_name,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        xml_source=args.xml_source,
        body_config_path=args.body_config_path,
    )
    traj.save_npz(output_path)

    print("Saved UnifiedTrajectory:", output_path)
    print("schema_version:", traj.schema_version)
    print("source_name:", traj.source_name)
    print("motion_name:", traj.motion_name)
    print("num_frames:", traj.num_frames)
    print("num_bodies:", traj.num_bodies)
    print("fps:", traj.fps)


if __name__ == "__main__":
    main()

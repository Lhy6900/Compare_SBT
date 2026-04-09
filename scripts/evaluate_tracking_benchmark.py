from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from compare_sbt import UnifiedTrajectory
from compare_sbt.benchmark_logging import TrackingBenchmarkLog
from compare_sbt.benchmark_metrics import evaluate_tracking_benchmark_log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-log-file", required=True)
    parser.add_argument("--unified-trajectory-file")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    step_log = TrackingBenchmarkLog.load_npz(args.step_log_file)
    trajectory_file = args.unified_trajectory_file or step_log.unified_trajectory_file
    trajectory = UnifiedTrajectory.load_npz(trajectory_file)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path(args.step_log_file).resolve().parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = evaluate_tracking_benchmark_log(step_log, trajectory)
    summary_json_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary.csv"
    summary.save_json(summary_json_path)
    summary.save_csv(summary_csv_path)

    print("step_log:", args.step_log_file)
    print("UnifiedTrajectory:", trajectory_file)
    print("summary_json:", summary_json_path)
    print("summary_csv:", summary_csv_path)
    print("num_steps:", summary.num_steps)
    print("duration_s:", round(summary.duration_s, 6))
    print("JointErrorMean:", round(summary.joint_error_mean, 6))
    print("LinkPosErrorAllMean:", round(summary.link_pos_error_all_mean, 6))
    print("LinkPosErrorUpperMean:", round(summary.link_pos_error_upper_mean, 6))
    print("LinkPosErrorLowerMean:", round(summary.link_pos_error_lower_mean, 6))
    print("SlipTimeRatio:", round(summary.slip_time_ratio, 6))
    print("ActionRateMean:", round(summary.action_rate_mean, 6))


if __name__ == "__main__":
    main()

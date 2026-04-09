"""Offline metrics for the unified tracking benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
from pathlib import Path

import numpy as np

from .baseline import CANONICAL_29_JOINT_NAMES
from .benchmark_logging import TrackingBenchmarkLog
from .unified_trajectory import UnifiedTrajectory


ROOT_BODY_NAME = "pelvis"
SLIP_VEL_THRESHOLD_MPS = 0.05

WRIST_JOINT_NAMES: tuple[str, ...] = (
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

WRIST_BODY_NAMES: tuple[str, ...] = (
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)

LOWER_BODY_NAMES: tuple[str, ...] = (
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
)

UPPER_BODY_NAMES: tuple[str, ...] = (
    "waist_yaw_link",
    "waist_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
)

ALL_EVAL_BODY_NAMES: tuple[str, ...] = LOWER_BODY_NAMES + UPPER_BODY_NAMES
FOOT_BODY_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

EVAL_JOINT_NAMES: tuple[str, ...] = tuple(
    name for name in CANONICAL_29_JOINT_NAMES if name not in WRIST_JOINT_NAMES
)
ARM_JOINT_NAMES: tuple[str, ...] = tuple(CANONICAL_29_JOINT_NAMES[15:29])
HAND_EE_BODY_NAMES: tuple[str, ...] = (
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


@dataclass(frozen=True)
class TrackingBenchmarkSummary:
    policy_name: str
    motion_name: str
    num_steps: int
    duration_s: float
    joint_error_mean: float
    link_pos_error_all_mean: float
    link_pos_error_upper_mean: float
    link_pos_error_lower_mean: float
    slip_time_ratio: float
    action_rate_mean: float
    slip_frame_count: int
    contact_frame_count: int
    joint_eval_count: int
    body_eval_count_all: int
    body_eval_count_upper: int
    body_eval_count_lower: int
    arm_joint_error_mean: float = 0.0
    hand_ee_pos_error_mean: float = 0.0
    joint_error_full_mean: float = 0.0
    root_vel_xy_mse: float = float("nan")
    root_vx_mse: float = float("nan")
    root_vy_mse: float = float("nan")
    root_yaw_rate_error_mean: float = float("nan")
    failure_event_count: int = 0
    failure_event_times_s: tuple[float, ...] = ()
    slip_velocity_threshold_mps: float = SLIP_VEL_THRESHOLD_MPS

    def to_dict(self) -> dict[str, int | float | str | list[float]]:
        return {
            "policy_name": self.policy_name,
            "motion_name": self.motion_name,
            "num_steps": int(self.num_steps),
            "duration_s": float(self.duration_s),
            "joint_error_mean": float(self.joint_error_mean),
            "link_pos_error_all_mean": float(self.link_pos_error_all_mean),
            "link_pos_error_upper_mean": float(self.link_pos_error_upper_mean),
            "link_pos_error_lower_mean": float(self.link_pos_error_lower_mean),
            "slip_time_ratio": float(self.slip_time_ratio),
            "action_rate_mean": float(self.action_rate_mean),
            "slip_frame_count": int(self.slip_frame_count),
            "contact_frame_count": int(self.contact_frame_count),
            "joint_eval_count": int(self.joint_eval_count),
            "body_eval_count_all": int(self.body_eval_count_all),
            "body_eval_count_upper": int(self.body_eval_count_upper),
            "body_eval_count_lower": int(self.body_eval_count_lower),
            "arm_joint_error_mean": float(self.arm_joint_error_mean),
            "hand_ee_pos_error_mean": float(self.hand_ee_pos_error_mean),
            "joint_error_full_mean": float(self.joint_error_full_mean),
            "root_vel_xy_mse": float(self.root_vel_xy_mse),
            "root_vx_mse": float(self.root_vx_mse),
            "root_vy_mse": float(self.root_vy_mse),
            "root_yaw_rate_error_mean": float(self.root_yaw_rate_error_mean),
            "failure_event_count": int(self.failure_event_count),
            "failure_event_times_s": [float(v) for v in self.failure_event_times_s],
            "slip_velocity_threshold_mps": float(self.slip_velocity_threshold_mps),
        }

    def save_json(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)

    def save_csv(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        row = self.to_dict()
        if isinstance(row.get("failure_event_times_s"), list):
            row["failure_event_times_s"] = json.dumps(row["failure_event_times_s"])
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)


def evaluate_tracking_benchmark_log(
    log: TrackingBenchmarkLog,
    trajectory: UnifiedTrajectory,
) -> TrackingBenchmarkSummary:
    log.validate()
    trajectory.validate()

    if log.num_steps <= 0:
        raise ValueError("Benchmark log contains no evaluation steps.")

    query_times = np.asarray(log.time_s, dtype=np.float64)
    q_ref = interpolate_trajectory_field(
        trajectory.time_s,
        trajectory.joint_pos_canonical,
        query_times,
    )
    root_lin_vel_ref = interpolate_trajectory_field(
        trajectory.time_s,
        trajectory.root_lin_vel_xyz,
        query_times,
    )
    root_ang_vel_ref = interpolate_trajectory_field(
        trajectory.time_s,
        trajectory.root_ang_vel_xyz,
        query_times,
    )
    body_ref_full = interpolate_trajectory_field(
        trajectory.time_s,
        trajectory.body_pos_w,
        query_times,
    )

    joint_eval_idx = _resolve_name_indices(CANONICAL_29_JOINT_NAMES, EVAL_JOINT_NAMES, kind="joint")
    arm_joint_idx = _resolve_name_indices(CANONICAL_29_JOINT_NAMES, ARM_JOINT_NAMES, kind="joint")
    body_log_idx = _resolve_name_indices(log.body_names, ALL_EVAL_BODY_NAMES, kind="body")
    body_upper_idx = _resolve_name_indices(log.body_names, UPPER_BODY_NAMES, kind="body")
    body_lower_idx = _resolve_name_indices(log.body_names, LOWER_BODY_NAMES, kind="body")
    hand_ee_idx = _resolve_name_indices(log.body_names, HAND_EE_BODY_NAMES, kind="body")
    root_log_idx = _resolve_single_index(log.body_names, ROOT_BODY_NAME, kind="body")
    root_traj_idx = _resolve_single_index(trajectory.body_names, ROOT_BODY_NAME, kind="body")
    foot_log_idx = _resolve_name_indices(log.body_names, log.foot_body_names, kind="body")
    foot_contact_idx = _resolve_name_indices(
        log.foot_body_names,
        FOOT_BODY_NAMES,
        kind="foot body",
    )
    body_ref_idx = _resolve_name_indices(
        trajectory.body_names,
        log.body_names,
        kind="trajectory body",
    )

    body_ref = body_ref_full[:, body_ref_idx, :]

    joint_err = np.abs(log.q_meas_canonical[:, joint_eval_idx] - q_ref[:, joint_eval_idx])
    joint_err_full = np.abs(log.q_meas_canonical - q_ref)
    arm_joint_err = np.abs(log.q_meas_canonical[:, arm_joint_idx] - q_ref[:, arm_joint_idx])

    meas_rel = log.body_pos_w - log.body_pos_w[:, root_log_idx : root_log_idx + 1, :]
    ref_rel = body_ref - body_ref[:, root_log_idx : root_log_idx + 1, :]
    body_err = np.linalg.norm(meas_rel - ref_rel, axis=-1)
    hand_ee_pos_err = body_err[:, hand_ee_idx]

    foot_vel_xy = np.linalg.norm(log.body_lin_vel_w[:, foot_log_idx, :2], axis=-1)
    foot_contact_flags = np.asarray(log.foot_contact_flags[:, foot_contact_idx], dtype=bool)
    slip_flags = foot_contact_flags & (foot_vel_xy > SLIP_VEL_THRESHOLD_MPS)
    contact_frame_count = int(np.count_nonzero(foot_contact_flags))
    slip_frame_count = int(np.count_nonzero(slip_flags))

    if contact_frame_count > 0:
        slip_time_ratio = float(slip_frame_count / contact_frame_count)
    else:
        slip_time_ratio = 0.0

    if log.num_steps >= 2:
        action_rate = np.abs(np.diff(log.q_des_canonical[:, joint_eval_idx], axis=0)) / float(
            log.control_dt
        )
        action_rate_mean = float(np.mean(action_rate))
    else:
        action_rate_mean = 0.0

    duration_s = float(query_times[-1] - query_times[0]) if log.num_steps >= 2 else float(query_times[-1])
    root_lin_vel_meas = (
        np.asarray(log.root_lin_vel_w, dtype=np.float64)
        if log.root_lin_vel_w is not None
        else np.asarray(log.body_lin_vel_w[:, root_log_idx, :], dtype=np.float64)
    )
    root_ang_vel_meas = (
        np.asarray(log.root_ang_vel_w, dtype=np.float64)
        if log.root_ang_vel_w is not None
        else np.full_like(root_ang_vel_ref, np.nan, dtype=np.float64)
    )
    root_vel_err_xy = root_lin_vel_meas[:, :2] - root_lin_vel_ref[:, :2]
    root_vx_mse = float(np.mean(np.square(root_vel_err_xy[:, 0])))
    root_vy_mse = float(np.mean(np.square(root_vel_err_xy[:, 1])))
    root_vel_xy_mse = float(np.mean(np.square(root_vel_err_xy)))
    root_wz_abs_err = np.abs(root_ang_vel_meas[:, 2] - root_ang_vel_ref[:, 2])
    if np.all(np.isnan(root_wz_abs_err)):
        root_yaw_rate_error_mean = float("nan")
    else:
        root_yaw_rate_error_mean = float(np.nanmean(root_wz_abs_err))
    failure_event_times_s = (
        ()
        if log.failure_event_time_s is None
        else tuple(float(v) for v in np.asarray(log.failure_event_time_s, dtype=np.float64))
    )

    del root_traj_idx  # kept above to validate that the trajectory really contains the root body.

    return TrackingBenchmarkSummary(
        policy_name=log.policy_name,
        motion_name=log.motion_name,
        num_steps=log.num_steps,
        duration_s=duration_s,
        joint_error_mean=float(np.mean(joint_err)),
        link_pos_error_all_mean=float(np.mean(body_err[:, body_log_idx])),
        link_pos_error_upper_mean=float(np.mean(body_err[:, body_upper_idx])),
        link_pos_error_lower_mean=float(np.mean(body_err[:, body_lower_idx])),
        slip_time_ratio=slip_time_ratio,
        action_rate_mean=action_rate_mean,
        slip_frame_count=slip_frame_count,
        contact_frame_count=contact_frame_count,
        joint_eval_count=len(joint_eval_idx),
        body_eval_count_all=len(body_log_idx),
        body_eval_count_upper=len(body_upper_idx),
        body_eval_count_lower=len(body_lower_idx),
        arm_joint_error_mean=float(np.mean(arm_joint_err)),
        hand_ee_pos_error_mean=float(np.mean(hand_ee_pos_err)),
        joint_error_full_mean=float(np.mean(joint_err_full)),
        root_vel_xy_mse=root_vel_xy_mse,
        root_vx_mse=root_vx_mse,
        root_vy_mse=root_vy_mse,
        root_yaw_rate_error_mean=root_yaw_rate_error_mean,
        failure_event_count=len(failure_event_times_s),
        failure_event_times_s=failure_event_times_s,
    )


def interpolate_trajectory_field(
    time_grid: np.ndarray,
    values: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    grid = np.asarray(time_grid, dtype=np.float64).reshape(-1)
    arr = np.asarray(values, dtype=np.float64)
    qt = np.asarray(query_times, dtype=np.float64).reshape(-1)

    if arr.shape[0] != grid.shape[0]:
        raise ValueError(
            f"Trajectory field first dim {arr.shape[0]} does not match time grid {grid.shape[0]}"
        )
    if grid.shape[0] == 0:
        raise ValueError("Trajectory time grid is empty.")
    if np.any(qt < grid[0] - 1e-9) or np.any(qt > grid[-1] + 1e-9):
        raise ValueError(
            f"Query times out of bounds: range=({float(qt.min()):.6f}, {float(qt.max()):.6f}) "
            f"trajectory=({float(grid[0]):.6f}, {float(grid[-1]):.6f})"
        )
    if grid.shape[0] == 1:
        return np.repeat(arr[:1], qt.shape[0], axis=0)

    idx1 = np.searchsorted(grid, qt, side="right")
    idx1 = np.clip(idx1, 1, grid.shape[0] - 1)
    idx0 = idx1 - 1

    t0 = grid[idx0]
    t1 = grid[idx1]
    denom = np.maximum(t1 - t0, 1e-12)
    weight = (qt - t0) / denom
    expand = (slice(None),) + (None,) * (arr.ndim - 1)
    w = weight[expand]
    return arr[idx0] * (1.0 - w) + arr[idx1] * w


def _resolve_name_indices(
    available_names: tuple[str, ...] | list[str],
    required_names: tuple[str, ...] | list[str],
    *,
    kind: str,
) -> np.ndarray:
    name_to_idx = {str(name): i for i, name in enumerate(available_names)}
    indices: list[int] = []
    for name in required_names:
        if name not in name_to_idx:
            raise KeyError(f"{kind} '{name}' not found in available names.")
        indices.append(int(name_to_idx[name]))
    return np.asarray(indices, dtype=np.int64)


def _resolve_single_index(
    available_names: tuple[str, ...] | list[str],
    required_name: str,
    *,
    kind: str,
) -> int:
    indices = _resolve_name_indices(available_names, [required_name], kind=kind)
    return int(indices[0])

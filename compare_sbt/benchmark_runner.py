"""Unified headless runner for the tracking benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .benchmark_logging import TrackingBenchmarkLog, TrackingBenchmarkRecorder
from .benchmark_metrics import FOOT_BODY_NAMES
from .mujoco_plant import UnifiedMujocoPlant
from .unified_trajectory import UnifiedTrajectory


@dataclass(frozen=True)
class FailureResetConfig:
    reset_on_failure: bool = True
    root_z_drop_threshold_m: float = 0.5
    consecutive_steps: int = 50


def run_tracking_benchmark(
    adapter: Any,
    plant: UnifiedMujocoPlant,
    trajectory: UnifiedTrajectory,
    *,
    policy_name: str,
    xml_source: str,
    passive_source: str,
    unified_trajectory_file: str,
    init_steps: int | None = None,
    max_steps: int | None = None,
    video_recorder: Any | None = None,
    failure_reset_config: FailureResetConfig | None = None,
) -> TrackingBenchmarkLog:
    """Run one headless benchmark episode and return the full step log."""
    trajectory.validate()

    if max_steps is not None and int(max_steps) <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")

    control_dt = float(adapter.control_dt)
    resolved_init_steps = _resolve_init_steps(adapter, init_steps)
    failure_cfg = failure_reset_config or FailureResetConfig()
    if int(failure_cfg.consecutive_steps) <= 0:
        raise ValueError(
            "failure consecutive_steps must be positive, "
            f"got {failure_cfg.consecutive_steps}"
        )
    if float(failure_cfg.root_z_drop_threshold_m) < 0.0:
        raise ValueError(
            "failure root_z_drop_threshold_m must be nonnegative, "
            f"got {failure_cfg.root_z_drop_threshold_m}"
        )

    eval_times = _build_eval_time_grid(
        trajectory=trajectory,
        control_dt=control_dt,
        max_steps=max_steps,
    )
    if eval_times.shape[0] == 0:
        raise ValueError(
            "Reference clip is too short for benchmarking: no evaluation step fits "
            f"within end_time={float(trajectory.time_s[-1]):.6f} and control_dt={control_dt:.6f}"
        )

    if video_recorder is not None and hasattr(video_recorder, "set_expected_total_frames"):
        expected_frames = 1 + resolved_init_steps + int(eval_times.shape[0])
        video_recorder.set_expected_total_frames(expected_frames)

    if video_recorder is not None:
        video_recorder.capture_frame()

    for _ in range(resolved_init_steps):
        adapter.step_init_once(do_step=True)
        if video_recorder is not None:
            video_recorder.capture_frame()

    recorder = TrackingBenchmarkRecorder(
        plant,
        body_names=trajectory.body_names,
        foot_body_names=FOOT_BODY_NAMES,
    )
    root_qpos_adr, root_qvel_adr = _find_root_addresses(plant)
    root_z_ref_eval = _interp_linear_sequence(
        np.asarray(trajectory.time_s, dtype=np.float64),
        np.asarray(trajectory.root_pos_xyz[:, 2], dtype=np.float64),
        eval_times,
    )
    failure_streak = 0
    failure_latched = False

    for idx, time_s in enumerate(eval_times):
        out = adapter.step_once(do_step=True)
        recorder.append(time_s=float(time_s), step_result=out)
        if video_recorder is not None:
            video_recorder.capture_frame()

        root_z_meas = float(plant.data.qpos[root_qpos_adr + 2])
        root_z_ref = float(root_z_ref_eval[idx])
        root_z_gap_m = root_z_ref - root_z_meas
        below_ref = root_z_gap_m > float(failure_cfg.root_z_drop_threshold_m)

        if below_ref:
            failure_streak += 1
        else:
            failure_streak = 0
            failure_latched = False

        should_trigger_failure = (
            below_ref
            and failure_streak >= int(failure_cfg.consecutive_steps)
            and not failure_latched
        )
        if should_trigger_failure:
            recorder.record_failure_event(
                step_index=int(out.step_index),
                time_s=float(time_s),
                root_z_gap_m=float(root_z_gap_m),
            )
            print(
                "[failure] "
                f"step={int(out.step_index)} "
                f"time_s={float(time_s):.3f} "
                f"root_z_gap_m={float(root_z_gap_m):.3f} "
                f"reset={bool(failure_cfg.reset_on_failure)}"
            )
            failure_latched = True

            if failure_cfg.reset_on_failure:
                _reset_plant_to_reference_state(
                    plant,
                    trajectory,
                    query_t=float(time_s),
                    root_qpos_adr=root_qpos_adr,
                    root_qvel_adr=root_qvel_adr,
                )
                _reset_adapter_runtime_state(adapter)
                failure_streak = 0
                failure_latched = False

    return recorder.build_log(
        policy_name=policy_name,
        motion_name=trajectory.motion_name,
        xml_source=xml_source,
        passive_source=passive_source,
        unified_trajectory_file=unified_trajectory_file,
        control_dt=control_dt,
        sim_dt=float(plant.sim_timestep),
        init_steps=resolved_init_steps,
        reset_on_failure=bool(failure_cfg.reset_on_failure),
        failure_root_z_threshold_m=float(failure_cfg.root_z_drop_threshold_m),
        failure_streak_steps=int(failure_cfg.consecutive_steps),
    )


def _resolve_init_steps(adapter: Any, init_steps: int | None) -> int:
    if init_steps is not None:
        resolved = int(init_steps)
    else:
        if not hasattr(adapter, "init_interp_steps"):
            raise AttributeError("Adapter does not expose `init_interp_steps`.")
        resolved = int(adapter.init_interp_steps)

    if resolved <= 0:
        raise ValueError(f"init_steps must be positive, got {resolved}")
    return resolved


def _build_eval_time_grid(
    *,
    trajectory: UnifiedTrajectory,
    control_dt: float,
    max_steps: int | None,
) -> np.ndarray:
    start_time = float(trajectory.time_s[0])
    end_time = float(trajectory.time_s[-1])
    times: list[float] = []
    step_count = 0

    while True:
        query_t = start_time + (step_count + 1) * float(control_dt)
        if query_t > end_time + 1e-9:
            break
        times.append(query_t)
        step_count += 1
        if max_steps is not None and step_count >= int(max_steps):
            break

    return np.asarray(times, dtype=np.float64)


def _find_root_addresses(plant: UnifiedMujocoPlant) -> tuple[int, int]:
    joint_names = [plant.model.joint(i).name for i in range(plant.model.njnt)]
    for candidate in ("floating_base_joint", "pelvis_root"):
        if candidate in joint_names:
            j_id = joint_names.index(candidate)
            return int(plant.model.jnt_qposadr[j_id]), int(plant.model.jnt_dofadr[j_id])
    return 0, 0


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        out = a + float(alpha) * (b - a)
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta_0 = float(np.arccos(dot))
    sin_theta_0 = float(np.sin(theta_0))
    if abs(sin_theta_0) <= 1e-12:
        return a.copy()
    theta = theta_0 * float(alpha)
    s0 = float(np.sin(theta_0 - theta) / sin_theta_0)
    s1 = float(np.sin(theta) / sin_theta_0)
    out = s0 * a + s1 * b
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _interp_linear_sequence(
    source_times: np.ndarray,
    values: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    grid = np.asarray(source_times, dtype=np.float64).reshape(-1)
    arr = np.asarray(values, dtype=np.float64)
    qt = np.asarray(query_times, dtype=np.float64).reshape(-1)

    if arr.shape[0] != grid.shape[0]:
        raise ValueError(
            f"Interpolation source length mismatch: values={arr.shape[0]} times={grid.shape[0]}"
        )
    if grid.shape[0] == 0:
        raise ValueError("Interpolation source time grid is empty.")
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


def _sample_reference_state_at_time(
    trajectory: UnifiedTrajectory,
    query_t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray(trajectory.time_s, dtype=np.float64)
    t = float(np.clip(query_t, float(times[0]), float(times[-1])))
    idx1 = int(np.searchsorted(times, t, side="right"))
    if idx1 <= 0:
        i0 = i1 = 0
        alpha = 0.0
    elif idx1 >= len(times):
        i0 = i1 = len(times) - 1
        alpha = 0.0
    else:
        i0 = idx1 - 1
        i1 = idx1
        dt = float(times[i1] - times[i0])
        alpha = 0.0 if dt <= 1e-12 else float((t - times[i0]) / dt)

    root_pos = (1.0 - alpha) * trajectory.root_pos_xyz[i0] + alpha * trajectory.root_pos_xyz[i1]
    root_quat = _quat_slerp_wxyz(trajectory.root_quat_wxyz[i0], trajectory.root_quat_wxyz[i1], alpha)
    joint_pos = (
        (1.0 - alpha) * trajectory.joint_pos_canonical[i0]
        + alpha * trajectory.joint_pos_canonical[i1]
    )
    root_lin_vel = (
        (1.0 - alpha) * trajectory.root_lin_vel_xyz[i0]
        + alpha * trajectory.root_lin_vel_xyz[i1]
    )
    root_ang_vel = (
        (1.0 - alpha) * trajectory.root_ang_vel_xyz[i0]
        + alpha * trajectory.root_ang_vel_xyz[i1]
    )
    joint_vel = (
        (1.0 - alpha) * trajectory.joint_vel_canonical[i0]
        + alpha * trajectory.joint_vel_canonical[i1]
    )
    return (
        np.asarray(root_pos, dtype=np.float64),
        np.asarray(root_quat, dtype=np.float64),
        np.asarray(joint_pos, dtype=np.float64),
        np.asarray(root_lin_vel, dtype=np.float64),
        np.asarray(root_ang_vel, dtype=np.float64),
        np.asarray(joint_vel, dtype=np.float64),
    )


def _reset_plant_to_reference_state(
    plant: UnifiedMujocoPlant,
    trajectory: UnifiedTrajectory,
    *,
    query_t: float,
    root_qpos_adr: int,
    root_qvel_adr: int,
) -> None:
    mujoco = __import__("mujoco")
    (
        root_pos,
        root_quat,
        joint_pos,
        root_lin_vel,
        root_ang_vel,
        joint_vel,
    ) = _sample_reference_state_at_time(trajectory, query_t)
    joint_qpos_adrs = np.asarray(plant._qpos_adrs, dtype=np.int32)
    joint_qvel_adrs = np.asarray(plant._dof_adrs, dtype=np.int32)

    plant.data.qpos[:] = 0.0
    plant.data.qvel[:] = 0.0
    if hasattr(plant.data, "ctrl"):
        plant.data.ctrl[:] = 0.0
    plant.data.qpos[root_qpos_adr : root_qpos_adr + 3] = root_pos
    plant.data.qpos[root_qpos_adr + 3 : root_qpos_adr + 7] = root_quat
    plant.data.qpos[joint_qpos_adrs] = joint_pos
    plant.data.qvel[root_qvel_adr : root_qvel_adr + 3] = root_lin_vel
    plant.data.qvel[root_qvel_adr + 3 : root_qvel_adr + 6] = root_ang_vel
    plant.data.qvel[joint_qvel_adrs] = joint_vel
    mujoco.mj_forward(plant.model, plant.data)


def _reset_adapter_runtime_state(adapter: Any) -> None:
    if hasattr(adapter, "reset_runtime_state"):
        adapter.reset_runtime_state()

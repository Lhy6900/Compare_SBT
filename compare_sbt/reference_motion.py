"""Shared reference-motion loaders and converters.

This module treats SONIC's reference-motion directory as the current
workspace-level unified motion source.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .unified_trajectory import UnifiedTrajectory


TWIST_MIMIC_25_FROM_CANONICAL_IDX = np.asarray(
    [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        22,
        23,
        24,
        25,
        26,
    ],
    dtype=np.int64,
)


@dataclass(frozen=True)
class UnifiedReferenceMotion:
    """Motion clip loaded from SONIC's released reference-motion directory."""

    motion_dir: str
    joint_pos_isaaclab: np.ndarray  # [T, 29]
    joint_vel_isaaclab: np.ndarray  # [T, 29]
    root_quat_wxyz: np.ndarray  # [T, 4]
    root_pos_xyz: np.ndarray  # [T, 3]
    root_lin_vel_xyz: np.ndarray  # [T, 3], world frame
    root_ang_vel_xyz: np.ndarray  # [T, 3], world frame

    @property
    def timesteps(self) -> int:
        return int(self.joint_pos_isaaclab.shape[0])


@dataclass(frozen=True)
class DecoupledSemanticCommandSequence:
    """UnifiedTrajectory view for decoupled v2 semantic replay."""

    motion_source: str
    time_s: np.ndarray  # [T], starts at 0
    target_upper_body_pose: np.ndarray  # [T, 17] = waist(3) + arms/wrists(14)
    navigate_cmd: np.ndarray  # [T, 3] = vx, vy, wz in heading-aligned local frame
    base_height_command: np.ndarray  # [T]

    @property
    def num_frames(self) -> int:
        return int(self.time_s.shape[0])


def _load_csv(path: str) -> np.ndarray:
    arr = np.asarray(np.loadtxt(path, delimiter=",", skiprows=1), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def _normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64)
    if qq.ndim == 1:
        qq = qq[None, :]
    norm = np.linalg.norm(qq, axis=-1, keepdims=True)
    norm = np.clip(norm, 1e-12, None)
    return qq / norm


def _quat_conjugate_wxyz(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64)
    out = qq.copy()
    out[..., 1:] *= -1.0
    return out


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _quat_to_exp_map_wxyz(q: np.ndarray) -> np.ndarray:
    qq = _normalize_quat_wxyz(q)
    neg_mask = qq[..., 0] < 0.0
    qq = qq.copy()
    qq[neg_mask] *= -1.0

    w = np.clip(qq[..., 0], -1.0, 1.0)
    vec = qq[..., 1:]
    sin_half = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arccos(w)[..., None]

    axis = np.zeros_like(vec)
    valid = sin_half[..., 0] > 1e-8
    axis[valid] = vec[valid] / sin_half[valid]
    axis[~valid, 2] = 1.0
    return axis * angle


def _quat_rotate_inverse_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qq = _normalize_quat_wxyz(q)
    vv = np.asarray(v, dtype=np.float64)
    q_w = qq[..., 0]
    q_vec = qq[..., 1:]
    a = vv * (2.0 * q_w * q_w - 1.0)[..., None]
    b = np.cross(q_vec, vv) * (2.0 * q_w)[..., None]
    dot = np.sum(q_vec * vv, axis=-1, keepdims=True)
    c = q_vec * (2.0 * dot)
    return a - b + c


def _quat_to_euler_wxyz(q: np.ndarray) -> np.ndarray:
    qq = _normalize_quat_wxyz(q)
    qw = qq[..., 0]
    qx = qq[..., 1]
    qy = qq[..., 2]
    qz = qq[..., 3]

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = np.where(
        np.abs(sinp) >= 1.0,
        np.copysign(np.pi / 2.0, sinp),
        np.arcsin(np.clip(sinp, -1.0, 1.0)),
    )

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.stack([roll, pitch, yaw], axis=-1)


def _heading_quat_wxyz(q: np.ndarray) -> np.ndarray:
    qq = _normalize_quat_wxyz(q)
    yaw = _quat_to_euler_wxyz(qq)[..., 2]
    zeros = np.zeros_like(yaw)
    return np.stack([np.cos(yaw / 2.0), zeros, zeros, np.sin(yaw / 2.0)], axis=-1)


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
        norm = float(np.linalg.norm(out))
        return out / max(norm, 1e-12)

    theta_0 = float(np.arccos(dot))
    sin_theta_0 = float(np.sin(theta_0))
    if abs(sin_theta_0) <= 1e-12:
        return a.copy()
    theta = theta_0 * float(alpha)
    s0 = float(np.sin(theta_0 - theta) / sin_theta_0)
    s1 = float(np.sin(theta) / sin_theta_0)
    out = s0 * a + s1 * b
    norm = float(np.linalg.norm(out))
    return out / max(norm, 1e-12)


def _finite_difference(arr: np.ndarray, dt: float) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    out = np.zeros_like(x)
    if x.shape[0] <= 1:
        return out
    out[:-1] = (x[1:] - x[:-1]) / float(dt)
    out[-1] = out[-2]
    return out


def _angular_velocity_from_quat_sequence_wxyz(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    q = _normalize_quat_wxyz(quat_wxyz)
    out = np.zeros((q.shape[0], 3), dtype=np.float64)
    if q.shape[0] <= 1:
        return out
    dq = _quat_mul_wxyz(q[1:], _quat_conjugate_wxyz(q[:-1]))
    out[:-1] = _quat_to_exp_map_wxyz(dq) / float(dt)
    out[-1] = out[-2]
    return out


def _build_resample_time_grid(source_times: np.ndarray, *, target_dt: float) -> np.ndarray:
    dt = float(target_dt)
    if dt <= 0.0:
        raise ValueError(f"target_dt must be positive, got {target_dt}")

    times = np.asarray(source_times, dtype=np.float64).reshape(-1)
    start_time = float(times[0])
    end_time = float(times[-1])
    if end_time < start_time:
        raise ValueError("source_times must be non-decreasing")

    query_times = [start_time]
    step = 1
    while True:
        query_t = start_time + step * dt
        if query_t > end_time + 1e-9:
            break
        query_times.append(query_t)
        step += 1
    return np.asarray(query_times, dtype=np.float64)


def _interp_linear_sequence(
    source_times: np.ndarray,
    values: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    src_t = np.asarray(source_times, dtype=np.float64).reshape(-1)
    q_t = np.asarray(query_times, dtype=np.float64).reshape(-1)
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[0] != src_t.shape[0]:
        raise ValueError(
            "Linear interpolation length mismatch: "
            f"times={src_t.shape[0]} values={arr.shape[0]}"
        )
    if arr.ndim == 1:
        return np.interp(q_t, src_t, arr).astype(np.float64)

    flat = arr.reshape(arr.shape[0], -1)
    out = np.empty((q_t.shape[0], flat.shape[1]), dtype=np.float64)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(q_t, src_t, flat[:, col])
    return out.reshape((q_t.shape[0],) + arr.shape[1:])


def _interp_quat_sequence_wxyz(
    source_times: np.ndarray,
    quats_wxyz: np.ndarray,
    query_times: np.ndarray,
) -> np.ndarray:
    src_t = np.asarray(source_times, dtype=np.float64).reshape(-1)
    q_t = np.asarray(query_times, dtype=np.float64).reshape(-1)
    quats = _normalize_quat_wxyz(quats_wxyz)
    if quats.shape != (src_t.shape[0], 4):
        raise ValueError(
            "Quaternion interpolation shape mismatch: "
            f"times={src_t.shape[0]} quats={quats.shape}"
        )

    out = np.empty((q_t.shape[0], 4), dtype=np.float64)
    for i, t in enumerate(q_t):
        idx1 = int(np.searchsorted(src_t, t, side="right"))
        if idx1 <= 0:
            out[i] = quats[0]
            continue
        if idx1 >= src_t.shape[0]:
            out[i] = quats[-1]
            continue
        idx0 = idx1 - 1
        t0 = float(src_t[idx0])
        t1 = float(src_t[idx1])
        if t1 <= t0 + 1e-12:
            out[i] = quats[idx0]
            continue
        alpha = float((t - t0) / (t1 - t0))
        out[i] = _quat_slerp_wxyz(quats[idx0], quats[idx1], alpha)
    return _normalize_quat_wxyz(out)


def _resample_unified_trajectory_streams(
    trajectory: UnifiedTrajectory,
    *,
    target_dt: float,
) -> dict[str, np.ndarray]:
    trajectory.validate()

    source_times = np.asarray(trajectory.time_s, dtype=np.float64)
    query_times = _build_resample_time_grid(source_times, target_dt=target_dt)

    joint_pos = _interp_linear_sequence(
        source_times,
        np.asarray(trajectory.joint_pos_canonical, dtype=np.float64),
        query_times,
    )
    root_pos = _interp_linear_sequence(
        source_times,
        np.asarray(trajectory.root_pos_xyz, dtype=np.float64),
        query_times,
    )
    root_quat = _interp_quat_sequence_wxyz(
        source_times,
        np.asarray(trajectory.root_quat_wxyz, dtype=np.float64),
        query_times,
    )

    dt = float(target_dt)
    joint_vel = _finite_difference(joint_pos, dt)
    root_lin_vel = _finite_difference(root_pos, dt)
    root_ang_vel = _angular_velocity_from_quat_sequence_wxyz(root_quat, dt)

    return {
        "time_s": query_times,
        "joint_pos_canonical": np.asarray(joint_pos, dtype=np.float64),
        "joint_vel_canonical": np.asarray(joint_vel, dtype=np.float64),
        "root_pos_xyz": np.asarray(root_pos, dtype=np.float64),
        "root_quat_wxyz": np.asarray(root_quat, dtype=np.float64),
        "root_lin_vel_xyz": np.asarray(root_lin_vel, dtype=np.float64),
        "root_ang_vel_xyz": np.asarray(root_ang_vel, dtype=np.float64),
    }


def load_unified_reference_motion_from_sonic_dir(
    motion_dir: str,
    *,
    fallback_dt: float = 0.02,
) -> UnifiedReferenceMotion:
    """Load SONIC's released reference-motion directory as a shared clip."""
    motion_path = Path(motion_dir)
    if not motion_path.is_dir():
        raise FileNotFoundError(motion_dir)

    joint_pos = _load_csv(str(motion_path / "joint_pos.csv"))
    joint_vel = _load_csv(str(motion_path / "joint_vel.csv"))
    body_quat = _load_csv(str(motion_path / "body_quat.csv"))
    body_pos = _load_csv(str(motion_path / "body_pos.csv"))

    if joint_pos.shape[1] != 29:
        raise ValueError(f"Expected 29 columns in joint_pos.csv, got {joint_pos.shape}")
    if joint_vel.shape[1] != 29:
        raise ValueError(f"Expected 29 columns in joint_vel.csv, got {joint_vel.shape}")
    if body_quat.shape[1] < 4:
        raise ValueError(f"Expected at least 4 columns in body_quat.csv, got {body_quat.shape}")
    if body_pos.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns in body_pos.csv, got {body_pos.shape}")

    T = int(joint_pos.shape[0])
    if joint_vel.shape[0] != T or body_quat.shape[0] != T or body_pos.shape[0] != T:
        raise ValueError(
            "Reference motion CSV length mismatch: "
            f"joint_pos={joint_pos.shape[0]} joint_vel={joint_vel.shape[0]} "
            f"body_quat={body_quat.shape[0]} body_pos={body_pos.shape[0]}"
        )

    root_quat = _normalize_quat_wxyz(body_quat[:, 0:4])
    root_pos = np.asarray(body_pos[:, 0:3], dtype=np.float64)

    lin_vel_path = motion_path / "body_lin_vel.csv"
    if lin_vel_path.exists():
        body_lin_vel = _load_csv(str(lin_vel_path))
        if body_lin_vel.shape[0] != T or body_lin_vel.shape[1] < 3:
            raise ValueError(f"Unexpected body_lin_vel.csv shape: {body_lin_vel.shape}")
        root_lin_vel = np.asarray(body_lin_vel[:, 0:3], dtype=np.float64)
    else:
        root_lin_vel = _finite_difference(root_pos, fallback_dt)

    ang_vel_path = motion_path / "body_ang_vel.csv"
    if ang_vel_path.exists():
        body_ang_vel = _load_csv(str(ang_vel_path))
        if body_ang_vel.shape[0] != T or body_ang_vel.shape[1] < 3:
            raise ValueError(f"Unexpected body_ang_vel.csv shape: {body_ang_vel.shape}")
        root_ang_vel = np.asarray(body_ang_vel[:, 0:3], dtype=np.float64)
    else:
        root_ang_vel = _angular_velocity_from_quat_sequence_wxyz(root_quat, fallback_dt)

    return UnifiedReferenceMotion(
        motion_dir=str(motion_path),
        joint_pos_isaaclab=np.asarray(joint_pos, dtype=np.float64),
        joint_vel_isaaclab=np.asarray(joint_vel, dtype=np.float64),
        root_quat_wxyz=root_quat,
        root_pos_xyz=root_pos,
        root_lin_vel_xyz=root_lin_vel,
        root_ang_vel_xyz=root_ang_vel,
    )


def build_sonic_reference_motion_from_unified_trajectory(
    trajectory: UnifiedTrajectory,
    *,
    isaaclab_to_canonical_idx: np.ndarray,
    motion_source: str | None = None,
    target_dt: float = 0.02,
) -> UnifiedReferenceMotion:
    """Convert UnifiedTrajectory into SONIC's encoder-side reference view."""
    trajectory.validate()

    idx = np.asarray(isaaclab_to_canonical_idx, dtype=np.int64).reshape(-1)
    if idx.shape != (29,):
        raise ValueError(
            "Expected isaaclab_to_canonical_idx shape (29,), "
            f"got {idx.shape}"
        )
    if sorted(idx.tolist()) != list(range(29)):
        raise ValueError(
            "isaaclab_to_canonical_idx must be a permutation of canonical joint indices 0..28"
        )

    resampled = _resample_unified_trajectory_streams(trajectory, target_dt=target_dt)
    joint_pos_canonical = resampled["joint_pos_canonical"]
    joint_vel_canonical = resampled["joint_vel_canonical"]

    return UnifiedReferenceMotion(
        motion_dir=motion_source or f"UnifiedTrajectory:{trajectory.motion_name}",
        joint_pos_isaaclab=joint_pos_canonical[:, idx].copy(),
        joint_vel_isaaclab=joint_vel_canonical[:, idx].copy(),
        root_quat_wxyz=resampled["root_quat_wxyz"].copy(),
        root_pos_xyz=resampled["root_pos_xyz"].copy(),
        root_lin_vel_xyz=resampled["root_lin_vel_xyz"].copy(),
        root_ang_vel_xyz=resampled["root_ang_vel_xyz"].copy(),
    )


def build_decoupled_v2_sequence_from_unified_trajectory(
    trajectory: UnifiedTrajectory,
    *,
    motion_source: str | None = None,
) -> DecoupledSemanticCommandSequence:
    """Convert UnifiedTrajectory into decoupled v2 semantic goals.

    The semantic pose is taken directly from canonical joints `12:29`
    (`waist(3) + arms/wrists(14)`), while navigation commands are derived from
    root motion in a heading-aligned local frame:
    - `vx, vy`: root linear velocity projected into the root heading frame
    - `wz`: root angular velocity z component in the same heading frame
    - `h`: root world z position
    """
    trajectory.validate()

    time_s = np.asarray(trajectory.time_s, dtype=np.float64).reshape(-1)
    if time_s.shape[0] == 0:
        raise ValueError("UnifiedTrajectory must contain at least one frame")
    if not np.all(np.isfinite(time_s)):
        raise ValueError("UnifiedTrajectory time_s must be finite")

    relative_time_s = time_s - float(time_s[0])
    if np.any(np.diff(relative_time_s) < -1e-9):
        raise ValueError("UnifiedTrajectory time_s must be nondecreasing")

    joint_pos_canonical = np.asarray(trajectory.joint_pos_canonical, dtype=np.float64)
    if joint_pos_canonical.ndim != 2 or joint_pos_canonical.shape[1] != 29:
        raise ValueError(
            f"Expected joint_pos_canonical shape [T, 29], got {joint_pos_canonical.shape}"
        )
    target_upper_body_pose = joint_pos_canonical[:, 12:29].copy()

    root_quat_wxyz = np.asarray(trajectory.root_quat_wxyz, dtype=np.float64)
    root_lin_vel_xyz = np.asarray(trajectory.root_lin_vel_xyz, dtype=np.float64)
    root_ang_vel_xyz = np.asarray(trajectory.root_ang_vel_xyz, dtype=np.float64)
    root_pos_xyz = np.asarray(trajectory.root_pos_xyz, dtype=np.float64)

    heading_quat = _heading_quat_wxyz(root_quat_wxyz)
    root_lin_vel_heading = _quat_rotate_inverse_wxyz(heading_quat, root_lin_vel_xyz)
    root_ang_vel_heading = _quat_rotate_inverse_wxyz(heading_quat, root_ang_vel_xyz)
    navigate_cmd = np.concatenate(
        [
            root_lin_vel_heading[:, 0:2],
            root_ang_vel_heading[:, 2:3],
        ],
        axis=-1,
    )

    return DecoupledSemanticCommandSequence(
        motion_source=motion_source or f"UnifiedTrajectory:{trajectory.motion_name}",
        time_s=relative_time_s.copy(),
        target_upper_body_pose=target_upper_body_pose,
        navigate_cmd=np.asarray(navigate_cmd, dtype=np.float64),
        base_height_command=np.asarray(root_pos_xyz[:, 2], dtype=np.float64).copy(),
    )


def build_twist_mimic_sequence_from_unified_trajectory(
    trajectory: UnifiedTrajectory,
    *,
    target_dt: float = 0.02,
) -> np.ndarray:
    """Convert UnifiedTrajectory into TWIST mimic_obs [T, 33]."""
    trajectory.validate()

    resampled = _resample_unified_trajectory_streams(trajectory, target_dt=target_dt)

    q_canonical = np.asarray(resampled["joint_pos_canonical"], dtype=np.float64)
    if q_canonical.ndim != 2 or q_canonical.shape[1] != 29:
        raise ValueError(f"Expected joint_pos_canonical shape [T, 29], got {q_canonical.shape}")

    twist_25 = q_canonical[:, TWIST_MIMIC_25_FROM_CANONICAL_IDX]
    root_rpy = _quat_to_euler_wxyz(resampled["root_quat_wxyz"])
    root_vel_local = _quat_rotate_inverse_wxyz(
        resampled["root_quat_wxyz"],
        resampled["root_lin_vel_xyz"],
    )
    root_ang_vel_local = _quat_rotate_inverse_wxyz(
        resampled["root_quat_wxyz"],
        resampled["root_ang_vel_xyz"],
    )

    mimic = np.concatenate(
        [
            np.asarray(resampled["root_pos_xyz"], dtype=np.float64)[:, 2:3],
            root_rpy,
            root_vel_local,
            root_ang_vel_local[:, 2:3],
            twist_25,
        ],
        axis=-1,
    )
    if mimic.shape[1] != 33:
        raise ValueError(f"Expected TWIST mimic sequence shape [T, 33], got {mimic.shape}")
    return np.asarray(mimic, dtype=np.float64)

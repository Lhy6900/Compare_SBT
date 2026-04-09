"""Importers that convert external motion sources into UnifiedTrajectory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml

from .baseline import FrameworkPaths
from .mujoco_plant import UnifiedMujocoPlant
from .runtime_config import resolve_xml_path
from .unified_trajectory import UnifiedTrajectory


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict YAML at {path}, got {type(data)}")
    return data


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


def _angular_velocity_from_quat_sequence_wxyz(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    q = _normalize_quat_wxyz(quat_wxyz)
    out = np.zeros((q.shape[0], 3), dtype=np.float64)
    if q.shape[0] <= 1:
        return out
    dq = _quat_mul_wxyz(q[1:], _quat_conjugate_wxyz(q[:-1]))
    out[:-1] = _quat_to_exp_map_wxyz(dq) / float(dt)
    out[-1] = out[-2]
    return out


def _finite_difference(arr: np.ndarray, dt: float) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    out = np.zeros_like(x)
    if x.shape[0] <= 1:
        return out
    out[:-1] = (x[1:] - x[:-1]) / float(dt)
    out[-1] = out[-2]
    return out


def _to_wxyz_from_xyzw(quat_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion shape [...,4], got {q.shape}")
    return q[..., [3, 0, 1, 2]]


@dataclass(frozen=True)
class BfmLafanMotion:
    motion_name: str
    fps: float
    root_trans_offset: np.ndarray  # [T, 3]
    root_rot_xyzw: np.ndarray  # [T, 4]
    dof: np.ndarray  # [T, 29]
    pose_aa: np.ndarray | None = None
    smpl_joints: np.ndarray | None = None


def load_bfm_lafan_dict(path: str | Path) -> dict[str, dict[str, Any]]:
    data = joblib.load(Path(path))
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict motion dataset at {path}, got {type(data)}")
    return data


def list_bfm_lafan_motion_names(path: str | Path) -> list[str]:
    return sorted(load_bfm_lafan_dict(path).keys())


def _extract_bfm_lafan_motion(
    dataset: dict[str, dict[str, Any]],
    motion_name: str,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> BfmLafanMotion:
    if motion_name not in dataset:
        raise KeyError(f"Motion '{motion_name}' not found. Available sample: {sorted(dataset.keys())[:10]}")

    raw = dataset[motion_name]
    if not isinstance(raw, dict):
        raise TypeError(f"Expected dict motion entry for '{motion_name}', got {type(raw)}")

    root_trans = np.asarray(raw["root_trans_offset"], dtype=np.float64)
    root_rot = np.asarray(raw["root_rot"], dtype=np.float64)
    dof = np.asarray(raw["dof"], dtype=np.float64)
    fps = float(raw["fps"])

    T = root_trans.shape[0]
    if root_rot.shape != (T, 4):
        raise ValueError(f"root_rot shape mismatch for '{motion_name}': {root_rot.shape}")
    if dof.shape != (T, 29):
        raise ValueError(f"dof shape mismatch for '{motion_name}': {dof.shape}")
    if not (0 <= start_frame < T):
        raise ValueError(f"start_frame out of range: {start_frame}, total={T}")

    end = T if end_frame is None else min(int(end_frame), T)
    if end <= start_frame:
        raise ValueError(
            f"Invalid frame slice: start_frame={start_frame}, end_frame={end_frame}, total={T}"
        )

    sl = slice(start_frame, end)
    pose_aa = np.asarray(raw["pose_aa"], dtype=np.float64)[sl] if "pose_aa" in raw else None
    smpl_joints = (
        np.asarray(raw["smpl_joints"], dtype=np.float64)[sl] if "smpl_joints" in raw else None
    )

    return BfmLafanMotion(
        motion_name=motion_name,
        fps=fps,
        root_trans_offset=root_trans[sl],
        root_rot_xyzw=root_rot[sl],
        dof=dof[sl],
        pose_aa=pose_aa,
        smpl_joints=smpl_joints,
    )


def _load_bfm_zero_body_names(path: str | Path) -> tuple[str, ...]:
    cfg = _load_yaml(str(path))
    robot_cfg = cfg.get("robot", {})
    if not isinstance(robot_cfg, dict):
        raise TypeError(f"Expected top-level 'robot' dict in {path}, got {type(robot_cfg)}")
    raw = robot_cfg.get("body_names")
    if not isinstance(raw, list):
        raise TypeError(f"Expected body_names list in {path}, got {type(raw)}")
    return tuple(str(x) for x in raw)


def import_bfm_lafan_motion_to_unified_trajectory(
    *,
    lafan_path: str | Path,
    motion_name: str,
    start_frame: int = 0,
    end_frame: int | None = None,
    xml_source: str = "sonic",
    body_config_path: str | Path | None = None,
    source_name: str = "bfm_lafan_29dof",
) -> UnifiedTrajectory:
    """Convert one BFM-Zero lafan motion entry into UnifiedTrajectory."""
    paths = FrameworkPaths()
    body_names = _load_bfm_zero_body_names(body_config_path or paths.bfm_zero_g1_29dof_yaml)
    dataset = load_bfm_lafan_dict(lafan_path)
    motion = _extract_bfm_lafan_motion(
        dataset,
        motion_name,
        start_frame=start_frame,
        end_frame=end_frame,
    )

    root_quat_wxyz = _normalize_quat_wxyz(_to_wxyz_from_xyzw(motion.root_rot_xyzw))
    joint_pos = np.asarray(motion.dof, dtype=np.float64)
    T = joint_pos.shape[0]
    dt = 1.0 / motion.fps

    joint_vel = _finite_difference(joint_pos, dt)
    root_pos = np.asarray(motion.root_trans_offset, dtype=np.float64)
    root_lin_vel = _finite_difference(root_pos, dt)
    root_ang_vel = _angular_velocity_from_quat_sequence_wxyz(root_quat_wxyz, dt)
    time_s = np.arange(T, dtype=np.float64) * dt

    plant = UnifiedMujocoPlant(xml_path=resolve_xml_path(paths, xml_source))
    mujoco = __import__("mujoco")

    joint_qpos_adrs = np.asarray(plant._qpos_adrs, dtype=np.int32)  # internal benchmark index

    root_joint_name_to_try = ("floating_base_joint", "pelvis_root")
    root_qpos_adr = None
    for candidate in root_joint_name_to_try:
        try:
            joint = plant.model.joint(candidate)
            root_qpos_adr = int(joint.qposadr[0]) if hasattr(joint.qposadr, "__len__") else int(joint.qposadr)
            break
        except Exception:
            continue
    if root_qpos_adr is None:
        # Fallback: free joint is almost always the first qpos slot.
        root_qpos_adr = 0

    body_ids = []
    for name in body_names:
        try:
            body_ids.append(plant.model.body(name).id)
        except Exception as exc:
            raise KeyError(f"Body '{name}' not found in benchmark XML '{plant.xml_path}'") from exc
    body_ids_arr = np.asarray(body_ids, dtype=np.int32)

    body_pos_w = np.zeros((T, len(body_names), 3), dtype=np.float64)
    body_quat_wxyz = np.zeros((T, len(body_names), 4), dtype=np.float64)

    for t in range(T):
        plant.data.qpos[:] = 0.0
        plant.data.qvel[:] = 0.0
        plant.data.qpos[root_qpos_adr : root_qpos_adr + 3] = root_pos[t]
        plant.data.qpos[root_qpos_adr + 3 : root_qpos_adr + 7] = root_quat_wxyz[t]
        plant.data.qpos[joint_qpos_adrs] = joint_pos[t]
        mujoco.mj_forward(plant.model, plant.data)
        body_pos_w[t] = np.asarray(plant.data.xpos[body_ids_arr], dtype=np.float64)
        body_quat_wxyz[t] = _normalize_quat_wxyz(
            np.asarray(plant.data.xquat[body_ids_arr], dtype=np.float64)
        )

    body_lin_vel_w = _finite_difference(body_pos_w, dt)
    body_ang_vel_w = np.zeros((T, len(body_names), 3), dtype=np.float64)
    for body_idx in range(len(body_names)):
        body_ang_vel_w[:, body_idx] = _angular_velocity_from_quat_sequence_wxyz(
            body_quat_wxyz[:, body_idx],
            dt,
        )

    traj = UnifiedTrajectory(
        source_name=source_name,
        motion_name=motion.motion_name,
        fps=motion.fps,
        time_s=time_s,
        joint_pos_canonical=joint_pos,
        joint_vel_canonical=joint_vel,
        root_pos_xyz=root_pos,
        root_quat_wxyz=root_quat_wxyz,
        root_lin_vel_xyz=root_lin_vel,
        root_ang_vel_xyz=root_ang_vel,
        body_names=body_names,
        body_pos_w=body_pos_w,
        body_quat_wxyz=body_quat_wxyz,
        body_lin_vel_w=body_lin_vel_w,
        body_ang_vel_w=body_ang_vel_w,
        pose_aa=motion.pose_aa,
        root_trans_offset=root_pos,
        smpl_joints=motion.smpl_joints,
    )
    traj.validate()
    return traj

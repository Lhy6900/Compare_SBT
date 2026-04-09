"""Unified full-state trajectory schema for compare_SBT.

This module defines the internal "source of truth" motion format we want to
converge to inside compare_SBT. The schema is intentionally richer than the
minimum needed by TWIST/SONIC because BFM tracking requires full-body state.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .baseline import CANONICAL_29_JOINT_NAMES


UNIFIED_TRAJECTORY_SCHEMA_VERSION = "unified_trajectory.v1"


def _as_float_array(x: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _as_str_tuple(x: tuple[str, ...] | list[str] | np.ndarray) -> tuple[str, ...]:
    arr = np.asarray(x, dtype=np.str_)
    if arr.ndim != 1:
        raise ValueError(f"Expected rank-1 string array, got shape {arr.shape}")
    return tuple(str(v) for v in arr.tolist())


@dataclass(frozen=True)
class UnifiedTrajectory:
    """Normalized full-state trajectory used as compare_SBT's internal truth format."""

    source_name: str
    motion_name: str
    fps: float
    time_s: np.ndarray
    joint_pos_canonical: np.ndarray
    joint_vel_canonical: np.ndarray
    root_pos_xyz: np.ndarray
    root_quat_wxyz: np.ndarray
    root_lin_vel_xyz: np.ndarray
    root_ang_vel_xyz: np.ndarray
    body_names: tuple[str, ...]
    body_pos_w: np.ndarray
    body_quat_wxyz: np.ndarray
    body_lin_vel_w: np.ndarray
    body_ang_vel_w: np.ndarray
    joint_names_canonical: tuple[str, ...] = CANONICAL_29_JOINT_NAMES
    schema_version: str = UNIFIED_TRAJECTORY_SCHEMA_VERSION
    pose_aa: np.ndarray | None = None
    root_trans_offset: np.ndarray | None = None
    smpl_joints: np.ndarray | None = None

    @property
    def num_frames(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def num_joints(self) -> int:
        return int(len(self.joint_names_canonical))

    @property
    def num_bodies(self) -> int:
        return int(len(self.body_names))

    def validate(self) -> None:
        """Validate field presence, dtype compatibility, and basic shape consistency."""
        if self.schema_version != UNIFIED_TRAJECTORY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version '{self.schema_version}', "
                f"expected '{UNIFIED_TRAJECTORY_SCHEMA_VERSION}'"
            )

        if self.num_joints != 29:
            raise ValueError(
                f"UnifiedTrajectory currently expects canonical_29 joints, got {self.num_joints}"
            )

        T = self.num_frames
        J = self.num_joints
        B = self.num_bodies

        _check_shape(self.time_s, (T,), "time_s")
        _check_shape(self.joint_pos_canonical, (T, J), "joint_pos_canonical")
        _check_shape(self.joint_vel_canonical, (T, J), "joint_vel_canonical")
        _check_shape(self.root_pos_xyz, (T, 3), "root_pos_xyz")
        _check_shape(self.root_quat_wxyz, (T, 4), "root_quat_wxyz")
        _check_shape(self.root_lin_vel_xyz, (T, 3), "root_lin_vel_xyz")
        _check_shape(self.root_ang_vel_xyz, (T, 3), "root_ang_vel_xyz")
        _check_shape(self.body_pos_w, (T, B, 3), "body_pos_w")
        _check_shape(self.body_quat_wxyz, (T, B, 4), "body_quat_wxyz")
        _check_shape(self.body_lin_vel_w, (T, B, 3), "body_lin_vel_w")
        _check_shape(self.body_ang_vel_w, (T, B, 3), "body_ang_vel_w")

        if self.pose_aa is not None:
            arr = _as_float_array(self.pose_aa)
            if arr.ndim != 3 or arr.shape[0] != T or arr.shape[2] != 3:
                raise ValueError(
                    f"pose_aa must have shape [T, J_or_B, 3] with T={T}, got {arr.shape}"
                )

        if self.root_trans_offset is not None:
            _check_shape(_as_float_array(self.root_trans_offset), (T, 3), "root_trans_offset")

        if self.smpl_joints is not None:
            arr = _as_float_array(self.smpl_joints)
            if arr.ndim != 3 or arr.shape[0] != T or arr.shape[2] != 3:
                raise ValueError(
                    f"smpl_joints must have shape [T, N, 3] with T={T}, got {arr.shape}"
                )

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        """Serialize to a dict suitable for `np.savez_compressed`."""
        self.validate()

        metadata = {
            "schema_version": self.schema_version,
            "source_name": self.source_name,
            "motion_name": self.motion_name,
            "fps": float(self.fps),
        }

        out: dict[str, np.ndarray] = {
            "metadata_json": np.asarray(json.dumps(metadata), dtype=np.str_),
            "time_s": _as_float_array(self.time_s),
            "joint_names_canonical": np.asarray(self.joint_names_canonical, dtype=np.str_),
            "joint_pos_canonical": _as_float_array(self.joint_pos_canonical),
            "joint_vel_canonical": _as_float_array(self.joint_vel_canonical),
            "root_pos_xyz": _as_float_array(self.root_pos_xyz),
            "root_quat_wxyz": _as_float_array(self.root_quat_wxyz),
            "root_lin_vel_xyz": _as_float_array(self.root_lin_vel_xyz),
            "root_ang_vel_xyz": _as_float_array(self.root_ang_vel_xyz),
            "body_names": np.asarray(self.body_names, dtype=np.str_),
            "body_pos_w": _as_float_array(self.body_pos_w),
            "body_quat_wxyz": _as_float_array(self.body_quat_wxyz),
            "body_lin_vel_w": _as_float_array(self.body_lin_vel_w),
            "body_ang_vel_w": _as_float_array(self.body_ang_vel_w),
        }

        if self.pose_aa is not None:
            out["pose_aa"] = _as_float_array(self.pose_aa)
        if self.root_trans_offset is not None:
            out["root_trans_offset"] = _as_float_array(self.root_trans_offset)
        if self.smpl_joints is not None:
            out["smpl_joints"] = _as_float_array(self.smpl_joints)

        return out

    def save_npz(self, path: str | Path) -> None:
        """Save to compressed NPZ."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **self.to_npz_dict())

    @classmethod
    def load_npz(cls, path: str | Path) -> "UnifiedTrajectory":
        """Load from compressed NPZ."""
        with np.load(Path(path), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            return cls(
                schema_version=str(metadata["schema_version"]),
                source_name=str(metadata["source_name"]),
                motion_name=str(metadata["motion_name"]),
                fps=float(metadata["fps"]),
                time_s=np.asarray(data["time_s"], dtype=np.float64),
                joint_names_canonical=_as_str_tuple(data["joint_names_canonical"]),
                joint_pos_canonical=np.asarray(data["joint_pos_canonical"], dtype=np.float64),
                joint_vel_canonical=np.asarray(data["joint_vel_canonical"], dtype=np.float64),
                root_pos_xyz=np.asarray(data["root_pos_xyz"], dtype=np.float64),
                root_quat_wxyz=np.asarray(data["root_quat_wxyz"], dtype=np.float64),
                root_lin_vel_xyz=np.asarray(data["root_lin_vel_xyz"], dtype=np.float64),
                root_ang_vel_xyz=np.asarray(data["root_ang_vel_xyz"], dtype=np.float64),
                body_names=_as_str_tuple(data["body_names"]),
                body_pos_w=np.asarray(data["body_pos_w"], dtype=np.float64),
                body_quat_wxyz=np.asarray(data["body_quat_wxyz"], dtype=np.float64),
                body_lin_vel_w=np.asarray(data["body_lin_vel_w"], dtype=np.float64),
                body_ang_vel_w=np.asarray(data["body_ang_vel_w"], dtype=np.float64),
                pose_aa=(
                    np.asarray(data["pose_aa"], dtype=np.float64)
                    if "pose_aa" in data
                    else None
                ),
                root_trans_offset=(
                    np.asarray(data["root_trans_offset"], dtype=np.float64)
                    if "root_trans_offset" in data
                    else None
                ),
                smpl_joints=(
                    np.asarray(data["smpl_joints"], dtype=np.float64)
                    if "smpl_joints" in data
                    else None
                ),
            )


def _check_shape(arr: np.ndarray, expected: tuple[int, ...], name: str) -> None:
    got = tuple(np.asarray(arr).shape)
    if got != expected:
        raise ValueError(f"{name} shape mismatch: expected {expected}, got {got}")


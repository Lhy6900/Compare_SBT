"""SONIC adapter built on top of the unified benchmark MuJoCo plant.

Current scope matches `unisim.md` C.2 first milestone:
- keep the benchmark plant interface in canonical_29 order
- reproduce SONIC's policy-side observation and action projection path
- do not depend on DDS / full deploy runtime

This first version intentionally targets the released decoder policy path:
- decoder ONNX: `policy/release/model_decoder.onnx`
- observation config: `policy/release/observation_config.yaml`
- token input: pluggable provider (zero / fixed / mutable external)

The released SONIC decoder expects:
- input tensor: `obs_dict` with shape `[1, 994]`
- output tensor: `action` with shape `[1, 29]`

Observation semantics follow the original deploy code:
- `body_q` means `(q - default_angles)` in IsaacLab order
- `body_dq` is joint velocity in IsaacLab order
- `last_action` is the raw decoder output in IsaacLab order from the previous tick
- historical chunks are laid out oldest -> newest
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import yaml

from ..baseline import CANONICAL_29_JOINT_NAMES, FrameworkPaths
from ..mujoco_plant import UnifiedMujocoPlant
from ..reference_motion import (
    build_sonic_reference_motion_from_unified_trajectory,
    load_unified_reference_motion_from_sonic_dir,
)
from ..unified_trajectory import UnifiedTrajectory


def _ensure_exists(path: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(path)


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict YAML at {path}, got {type(data)}")
    return data


def _normalize_quat_wxyz(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(qq))
    if n < 1e-12:
        return np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return qq / n


def _quat_conjugate_wxyz(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64).reshape(4)
    return np.asarray([qq[0], -qq[1], -qq[2], -qq[3]], dtype=np.float64)


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in np.asarray(q1, dtype=np.float64).reshape(4)]
    w2, x2, y2, z2 = [float(v) for v in np.asarray(q2, dtype=np.float64).reshape(4)]
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in _normalize_quat_wxyz(q)]
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz
    return np.asarray(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _heading_quat_wxyz(q: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in _normalize_quat_wxyz(q)]
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return np.asarray([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)], dtype=np.float64)


# SONIC `policy_parameters.hpp` constants.
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10.0 * 2.0 * np.pi
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ * NATURAL_FREQ
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ * NATURAL_FREQ
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ * NATURAL_FREQ
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ * NATURAL_FREQ

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

EFFORT_LIMIT_5020 = 25.0
EFFORT_LIMIT_7520_14 = 88.0
EFFORT_LIMIT_7520_22 = 139.0
EFFORT_LIMIT_4010 = 5.0


@dataclass(frozen=True)
class SonicStaticSpec:
    """Frozen SONIC constants in canonical / IsaacLab order."""

    canonical_joint_names: tuple[str, ...]
    canonical_to_isaaclab_idx: np.ndarray
    isaaclab_to_canonical_idx: np.ndarray
    tau_limit_canonical: np.ndarray
    action_scale_canonical: np.ndarray
    default_q_canonical: np.ndarray
    kp_canonical: np.ndarray
    kd_canonical: np.ndarray


SONIC_STATIC_SPEC = SonicStaticSpec(
    canonical_joint_names=CANONICAL_29_JOINT_NAMES,
    # For each canonical joint index, where that joint lives in IsaacLab order.
    canonical_to_isaaclab_idx=np.asarray(
        [
            0,
            3,
            6,
            9,
            13,
            17,
            1,
            4,
            7,
            10,
            14,
            18,
            2,
            5,
            8,
            11,
            15,
            19,
            21,
            23,
            25,
            27,
            12,
            16,
            20,
            22,
            24,
            26,
            28,
        ],
        dtype=np.int64,
    ),
    # For each IsaacLab joint index, where that joint lives in canonical order.
    isaaclab_to_canonical_idx=np.asarray(
        [
            0,
            6,
            12,
            1,
            7,
            13,
            2,
            8,
            14,
            3,
            9,
            15,
            22,
            4,
            10,
            16,
            23,
            5,
            11,
            17,
            24,
            18,
            25,
            19,
            26,
            20,
            27,
            21,
            28,
        ],
        dtype=np.int64,
    ),
    tau_limit_canonical=np.asarray(
        [
            EFFORT_LIMIT_7520_22,
            EFFORT_LIMIT_7520_22,
            EFFORT_LIMIT_7520_14,
            EFFORT_LIMIT_7520_22,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_7520_22,
            EFFORT_LIMIT_7520_22,
            EFFORT_LIMIT_7520_14,
            EFFORT_LIMIT_7520_22,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_7520_14,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_4010,
            EFFORT_LIMIT_4010,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_5020,
            EFFORT_LIMIT_4010,
            EFFORT_LIMIT_4010,
        ],
        dtype=np.float64,
    ),
    action_scale_canonical=np.asarray(
        [
            0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,
            0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,
            0.25 * EFFORT_LIMIT_7520_14 / STIFFNESS_7520_14,
            0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,
            0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,
            0.25 * EFFORT_LIMIT_7520_14 / STIFFNESS_7520_14,
            0.25 * EFFORT_LIMIT_7520_22 / STIFFNESS_7520_22,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_7520_14 / STIFFNESS_7520_14,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,
            0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_5020 / STIFFNESS_5020,
            0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,
            0.25 * EFFORT_LIMIT_4010 / STIFFNESS_4010,
        ],
        dtype=np.float64,
    ),
    default_q_canonical=np.asarray(
        [
            -0.312,
            0.0,
            0.0,
            0.669,
            -0.363,
            0.0,
            -0.312,
            0.0,
            0.0,
            0.669,
            -0.363,
            0.0,
            0.0,
            0.0,
            0.0,
            0.2,
            0.2,
            0.0,
            0.6,
            0.0,
            0.0,
            0.0,
            0.2,
            -0.2,
            0.0,
            0.6,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    ),
    kp_canonical=np.asarray(
        [
            STIFFNESS_7520_22,
            STIFFNESS_7520_22,
            STIFFNESS_7520_14,
            STIFFNESS_7520_22,
            2.0 * STIFFNESS_5020,
            2.0 * STIFFNESS_5020,
            STIFFNESS_7520_22,
            STIFFNESS_7520_22,
            STIFFNESS_7520_14,
            STIFFNESS_7520_22,
            2.0 * STIFFNESS_5020,
            2.0 * STIFFNESS_5020,
            STIFFNESS_7520_14,
            2.0 * STIFFNESS_5020,
            2.0 * STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_4010,
            STIFFNESS_4010,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_5020,
            STIFFNESS_4010,
            STIFFNESS_4010,
        ],
        dtype=np.float64,
    ),
    kd_canonical=np.asarray(
        [
            DAMPING_7520_22,
            DAMPING_7520_22,
            DAMPING_7520_14,
            DAMPING_7520_22,
            2.0 * DAMPING_5020,
            2.0 * DAMPING_5020,
            DAMPING_7520_22,
            DAMPING_7520_22,
            DAMPING_7520_14,
            DAMPING_7520_22,
            2.0 * DAMPING_5020,
            2.0 * DAMPING_5020,
            DAMPING_7520_14,
            2.0 * DAMPING_5020,
            2.0 * DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_4010,
            DAMPING_4010,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_5020,
            DAMPING_4010,
            DAMPING_4010,
        ],
        dtype=np.float64,
    ),
)


LOWER_BODY_MUJOCO_ORDER_IN_ISAACLAB_INDEX = np.asarray(
    [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18], dtype=np.int64
)
WRIST_ISAACLAB_ORDER_IN_ISAACLAB_INDEX = np.asarray([23, 24, 25, 26, 27, 28], dtype=np.int64)


class SonicTokenProvider:
    """Small pluggable token source interface for the decoder."""

    name = "base"

    def __init__(self, token_dim: int) -> None:
        self.token_dim = int(token_dim)

    def get_token(self) -> np.ndarray:
        raise NotImplementedError


class ZeroTokenProvider(SonicTokenProvider):
    name = "zero"

    def get_token(self) -> np.ndarray:
        return np.zeros(self.token_dim, dtype=np.float64)


class FixedTokenProvider(SonicTokenProvider):
    name = "fixed"

    def __init__(self, token: np.ndarray) -> None:
        token_vec = np.asarray(token, dtype=np.float64).reshape(-1)
        super().__init__(int(token_vec.shape[0]))
        self._token = token_vec.copy()

    def get_token(self) -> np.ndarray:
        return self._token.copy()


class MutableExternalTokenProvider(SonicTokenProvider):
    name = "external"

    def __init__(self, token_dim: int, initial_token: np.ndarray | None = None) -> None:
        super().__init__(token_dim)
        self._token = np.zeros(self.token_dim, dtype=np.float64)
        if initial_token is not None:
            self.set_token(initial_token)

    def set_token(self, token: np.ndarray) -> None:
        token_vec = np.asarray(token, dtype=np.float64).reshape(-1)
        if token_vec.shape != (self.token_dim,):
            raise ValueError(f"Expected token shape {(self.token_dim,)}, got {token_vec.shape}")
        self._token = token_vec.copy()

    def get_token(self) -> np.ndarray:
        return self._token.copy()


class EncoderTokenProvider(SonicTokenProvider):
    name = "encoder"

    def __init__(self, token_dim: int) -> None:
        super().__init__(token_dim)
        self._token = np.zeros(self.token_dim, dtype=np.float64)

    def set_token(self, token: np.ndarray) -> None:
        token_vec = np.asarray(token, dtype=np.float64).reshape(-1)
        if token_vec.shape != (self.token_dim,):
            raise ValueError(f"Expected token shape {(self.token_dim,)}, got {token_vec.shape}")
        self._token = token_vec.copy()

    def get_token(self) -> np.ndarray:
        return self._token.copy()


@dataclass(frozen=True)
class SonicReferenceMotion:
    """Reference motion clip used by the local SONIC encoder path."""

    motion_dir: str
    joint_pos_isaaclab: np.ndarray  # [T, 29]
    joint_vel_isaaclab: np.ndarray  # [T, 29]
    root_quat_wxyz: np.ndarray  # [T, 4]
    root_pos_xyz: np.ndarray  # [T, 3]

    @property
    def timesteps(self) -> int:
        return int(self.joint_pos_isaaclab.shape[0])

    @staticmethod
    def _load_csv(path: str) -> np.ndarray:
        arr = np.asarray(np.loadtxt(path, delimiter=",", skiprows=1), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr

    @classmethod
    def from_dir(cls, motion_dir: str) -> "SonicReferenceMotion":
        ref = load_unified_reference_motion_from_sonic_dir(motion_dir)

        return cls(
            motion_dir=ref.motion_dir,
            joint_pos_isaaclab=ref.joint_pos_isaaclab,
            joint_vel_isaaclab=ref.joint_vel_isaaclab,
            root_quat_wxyz=ref.root_quat_wxyz,
            root_pos_xyz=ref.root_pos_xyz,
        )

    @classmethod
    def from_unified_trajectory(
        cls,
        trajectory: UnifiedTrajectory,
        *,
        motion_source: str | None = None,
        target_dt: float = 0.02,
    ) -> "SonicReferenceMotion":
        ref = build_sonic_reference_motion_from_unified_trajectory(
            trajectory,
            isaaclab_to_canonical_idx=SONIC_STATIC_SPEC.isaaclab_to_canonical_idx,
            motion_source=motion_source,
            target_dt=target_dt,
        )
        return cls(
            motion_dir=ref.motion_dir,
            joint_pos_isaaclab=ref.joint_pos_isaaclab,
            joint_vel_isaaclab=ref.joint_vel_isaaclab,
            root_quat_wxyz=ref.root_quat_wxyz,
            root_pos_xyz=ref.root_pos_xyz,
        )


class SonicHistoryBuffer:
    """Ring buffer for SONIC historical observations."""

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self._body_q = deque(maxlen=self.capacity)
        self._body_dq = deque(maxlen=self.capacity)
        self._last_action = deque(maxlen=self.capacity)
        self._base_ang_vel = deque(maxlen=self.capacity)
        self._gravity_dir = deque(maxlen=self.capacity)

    def append(
        self,
        *,
        body_q_isaaclab: np.ndarray,
        body_dq_isaaclab: np.ndarray,
        last_action_isaaclab: np.ndarray,
        base_ang_vel: np.ndarray,
        gravity_dir: np.ndarray,
    ) -> None:
        self._body_q.append(np.asarray(body_q_isaaclab, dtype=np.float64).copy())
        self._body_dq.append(np.asarray(body_dq_isaaclab, dtype=np.float64).copy())
        self._last_action.append(np.asarray(last_action_isaaclab, dtype=np.float64).copy())
        self._base_ang_vel.append(np.asarray(base_ang_vel, dtype=np.float64).copy())
        self._gravity_dir.append(np.asarray(gravity_dir, dtype=np.float64).copy())

    def clear(self) -> None:
        self._body_q.clear()
        self._body_dq.clear()
        self._last_action.clear()
        self._base_ang_vel.clear()
        self._gravity_dir.clear()

    @staticmethod
    def _sample_sequence(
        seq: deque[np.ndarray],
        *,
        num_frames: int,
        step_size: int,
        feature_dim: int,
    ) -> np.ndarray:
        frames: list[np.ndarray] = []
        data = list(seq)

        for offset in range((num_frames - 1) * step_size, -1, -step_size):
            idx = len(data) - 1 - offset
            if idx < 0:
                frames.append(np.zeros(feature_dim, dtype=np.float64))
            else:
                frames.append(np.asarray(data[idx], dtype=np.float64))

        return np.concatenate(frames, axis=0)

    def sample_body_q(self, *, num_frames: int, step_size: int) -> np.ndarray:
        return self._sample_sequence(
            self._body_q,
            num_frames=num_frames,
            step_size=step_size,
            feature_dim=29,
        )

    def sample_body_dq(self, *, num_frames: int, step_size: int) -> np.ndarray:
        return self._sample_sequence(
            self._body_dq,
            num_frames=num_frames,
            step_size=step_size,
            feature_dim=29,
        )

    def sample_last_action(self, *, num_frames: int, step_size: int) -> np.ndarray:
        return self._sample_sequence(
            self._last_action,
            num_frames=num_frames,
            step_size=step_size,
            feature_dim=29,
        )

    def sample_base_ang_vel(self, *, num_frames: int, step_size: int) -> np.ndarray:
        return self._sample_sequence(
            self._base_ang_vel,
            num_frames=num_frames,
            step_size=step_size,
            feature_dim=3,
        )

    def sample_gravity_dir(self, *, num_frames: int, step_size: int) -> np.ndarray:
        return self._sample_sequence(
            self._gravity_dir,
            num_frames=num_frames,
            step_size=step_size,
            feature_dim=3,
        )


@dataclass(frozen=True)
class SonicObservationSpec:
    name: str
    dim: int


@dataclass
class SonicStepResult:
    """Structured debug output for one SONIC control step."""

    obs_dim: int
    policy_input_dim: int
    token_norm: float
    action_raw: np.ndarray
    q_des: np.ndarray
    tau: np.ndarray
    num_q_clipped: int
    num_tau_clipped: int
    step_index: int


class SonicAdapter:
    """Drive `UnifiedMujocoPlant` with SONIC's decoder policy path."""

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        observation_yaml: str | None = None,
        model_onnx: str | None = None,
        encoder_onnx: str | None = None,
        reference_motion_dir: str | None = None,
        unified_trajectory: UnifiedTrajectory | None = None,
        encoder_mode_id: int = 0,
        control_rate_hz: float = 50.0,
        init_duration_s: float = 3.0,
        token_provider: SonicTokenProvider | None = None,
        token_source: str = "zero",
        fixed_token: np.ndarray | None = None,
    ) -> None:
        if unified_trajectory is not None and reference_motion_dir is not None:
            raise ValueError(
                "reference_motion_dir and unified_trajectory cannot be provided together"
            )
        self.paths = FrameworkPaths()
        self.plant = plant
        self.spec = SONIC_STATIC_SPEC
        self.observation_yaml = observation_yaml or self.paths.sonic_observation_yaml
        self.model_onnx = model_onnx or self.paths.sonic_decoder_onnx
        self.encoder_onnx = encoder_onnx or self.paths.sonic_encoder_onnx
        self.reference_motion_dir = (
            None
            if unified_trajectory is not None
            else (reference_motion_dir or self.paths.sonic_reference_motion_dir)
        )
        self.unified_trajectory = unified_trajectory
        self.reference_motion_source = (
            f"UnifiedTrajectory:{unified_trajectory.motion_name}"
            if unified_trajectory is not None
            else self.reference_motion_dir
        )
        self.encoder_mode_id = int(encoder_mode_id)
        self.token_source = str(token_source)

        for p in [self.observation_yaml, self.model_onnx]:
            _ensure_exists(p)

        if tuple(self.plant.canonical_joint_names) != tuple(CANONICAL_29_JOINT_NAMES):
            raise ValueError("Plant canonical joints do not match frozen canonical_29.")
        if self.unified_trajectory is not None:
            self.unified_trajectory.validate()

        self.obs_config_full = _load_yaml(self.observation_yaml)
        self.enabled_observations, self.token_dim = self._parse_observation_config(
            self.obs_config_full
        )

        self.obs_specs = self._build_observation_specs(self.enabled_observations, self.token_dim)
        self.obs_dim = int(sum(spec.dim for spec in self.obs_specs))
        self.history = SonicHistoryBuffer(capacity=self._required_history_capacity(self.obs_specs))

        self.token_provider = self._build_token_provider(
            token_provider=token_provider,
            token_source=token_source,
            fixed_token=fixed_token,
            token_dim=self.token_dim,
        )

        self.ort_session = onnxruntime.InferenceSession(
            self.model_onnx,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.ort_session.get_inputs()[0].name
        self.output_name = self.ort_session.get_outputs()[0].name

        model_input_shape = self.ort_session.get_inputs()[0].shape
        model_output_shape = self.ort_session.get_outputs()[0].shape
        self.model_input_dim = int(model_input_shape[-1])
        self.model_output_dim = int(model_output_shape[-1])

        if self.model_output_dim != 29:
            raise ValueError(f"Expected SONIC decoder output dim 29, got {self.model_output_dim}")
        if self.model_input_dim != self.obs_dim:
            raise ValueError(
                f"SONIC observation dimension mismatch: built {self.obs_dim}, model expects {self.model_input_dim}"
            )

        self.control_rate_hz = float(control_rate_hz)
        self.control_dt = 1.0 / self.control_rate_hz
        substeps_float = self.control_dt / float(self.plant.model.opt.timestep)
        self.control_substeps = int(round(substeps_float))
        if not np.isclose(self.control_substeps, substeps_float, atol=1e-9):
            raise ValueError(
                "control_dt / model_timestep must be close to integer. "
                f"Got {substeps_float} for dt={self.control_dt} and model_dt={self.plant.model.opt.timestep}."
            )

        self.init_interp_steps = max(int(round(float(init_duration_s) / self.control_dt)), 1)
        self.init_count = 0
        self.step_idx = 0
        self.last_action_raw = np.zeros(29, dtype=np.float64)
        self.motion_frame = 0
        self.motion_play = True
        self._heading_initialized = False
        self._heading_init_base_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._heading_init_ref_root_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.last_encoder_obs_dim = 0

        self.joint_limits = self.plant.get_canonical_joint_limits()
        self.actuator_ctrlrange = self.plant.get_canonical_actuator_ctrlrange()
        self._root_qpos_adr, self._root_qvel_adr = self._find_root_addresses()

        self.encoder_enabled = isinstance(self.token_provider, EncoderTokenProvider)
        self.encoder_session: onnxruntime.InferenceSession | None = None
        self.encoder_input_name = ""
        self.encoder_output_name = ""
        self.encoder_input_dim = 0
        self.encoder_output_dim = 0
        self.encoder_obs_specs: list[SonicObservationSpec] = []
        self.encoder_obs_offsets: dict[str, tuple[int, int]] = {}
        self.encoder_required_obs: set[str] = set()
        self.reference_motion: SonicReferenceMotion | None = None
        if self.encoder_enabled:
            self._setup_encoder()

    def reset_runtime_state(self) -> None:
        """Clear short-horizon buffers after an external plant reset."""
        self.history.clear()
        self.last_action_raw = np.zeros(29, dtype=np.float64)
        self._heading_initialized = False

    @staticmethod
    def _parse_observation_config(obs_config: dict[str, Any]) -> tuple[list[str], int]:
        raw_observations = obs_config.get("observations")
        if not isinstance(raw_observations, list):
            raise ValueError("SONIC observation config must contain a top-level 'observations' list")

        enabled_names: list[str] = []
        for item in raw_observations:
            if not isinstance(item, dict):
                raise TypeError(f"Expected observation entry dict, got {type(item)}")
            if bool(item.get("enabled", False)):
                name = item.get("name")
                if not isinstance(name, str):
                    raise TypeError(f"Expected observation name str, got {type(name)}")
                enabled_names.append(name)

        encoder_cfg = obs_config.get("encoder", {})
        token_dim = int(encoder_cfg.get("dimension", 0))

        return enabled_names, token_dim

    @staticmethod
    def _build_token_provider(
        *,
        token_provider: SonicTokenProvider | None,
        token_source: str,
        fixed_token: np.ndarray | None,
        token_dim: int,
    ) -> SonicTokenProvider:
        if token_provider is not None:
            if token_provider.token_dim != token_dim:
                raise ValueError(
                    f"Provided token provider dim {token_provider.token_dim} does not match config dim {token_dim}"
                )
            return token_provider

        if token_source == "zero":
            return ZeroTokenProvider(token_dim)
        if token_source == "fixed":
            if fixed_token is None:
                raise ValueError("fixed_token must be provided when token_source='fixed'")
            return FixedTokenProvider(np.asarray(fixed_token, dtype=np.float64).reshape(-1))
        if token_source == "external":
            return MutableExternalTokenProvider(token_dim=token_dim, initial_token=fixed_token)
        if token_source == "encoder":
            return EncoderTokenProvider(token_dim=token_dim)

        raise ValueError(f"Unsupported token_source: {token_source}")

    @staticmethod
    def _build_observation_specs(
        enabled_observations: list[str],
        token_dim: int,
    ) -> list[SonicObservationSpec]:
        supported: dict[str, int] = {
            "token_state": token_dim,
            "his_base_angular_velocity_10frame_step1": 30,
            "his_body_joint_positions_10frame_step1": 290,
            "his_body_joint_velocities_10frame_step1": 290,
            "his_last_actions_10frame_step1": 290,
            "his_gravity_dir_10frame_step1": 30,
        }

        specs: list[SonicObservationSpec] = []
        for name in enabled_observations:
            if name not in supported:
                raise ValueError(f"Unsupported SONIC observation term in adapter: '{name}'")
            specs.append(SonicObservationSpec(name=name, dim=int(supported[name])))

        return specs

    @staticmethod
    def _required_history_capacity(obs_specs: list[SonicObservationSpec]) -> int:
        capacity = 1
        for spec in obs_specs:
            if spec.name.endswith("_10frame_step1"):
                capacity = max(capacity, 10)
        return capacity

    @staticmethod
    def _enabled_encoder_observations(obs_config: dict[str, Any]) -> list[str]:
        encoder_cfg = obs_config.get("encoder", {})
        raw = encoder_cfg.get("encoder_observations", [])
        if not isinstance(raw, list):
            raise ValueError("encoder.encoder_observations must be a list")

        enabled: list[str] = []
        for item in raw:
            if not isinstance(item, dict):
                raise TypeError(f"Expected encoder observation dict, got {type(item)}")
            if bool(item.get("enabled", False)):
                name = item.get("name")
                if not isinstance(name, str):
                    raise TypeError(f"Expected encoder observation name str, got {type(name)}")
                enabled.append(name)
        return enabled

    @staticmethod
    def _encoder_mode_requirements(obs_config: dict[str, Any]) -> dict[int, set[str]]:
        encoder_cfg = obs_config.get("encoder", {})
        raw_modes = encoder_cfg.get("encoder_modes", [])
        out: dict[int, set[str]] = {}
        if not isinstance(raw_modes, list):
            return out

        for item in raw_modes:
            if not isinstance(item, dict):
                continue
            mode_id = int(item.get("mode_id", -1))
            req = item.get("required_observations", [])
            if mode_id < 0 or not isinstance(req, list):
                continue
            req_names = {str(x) for x in req}
            out[mode_id] = req_names
        return out

    @staticmethod
    def _build_encoder_observation_specs(enabled_names: list[str]) -> list[SonicObservationSpec]:
        supported: dict[str, int] = {
            "encoder_mode_4": 4,
            "motion_joint_positions_10frame_step5": 290,
            "motion_joint_velocities_10frame_step5": 290,
            "motion_root_z_position_10frame_step5": 10,
            "motion_root_z_position": 1,
            "motion_anchor_orientation": 6,
            "motion_anchor_orientation_10frame_step5": 60,
            "motion_joint_positions_lowerbody_10frame_step5": 120,
            "motion_joint_velocities_lowerbody_10frame_step5": 120,
            "vr_3point_local_target": 9,
            "vr_3point_local_orn_target": 12,
            "smpl_joints_10frame_step1": 720,
            "smpl_anchor_orientation_10frame_step1": 60,
            "motion_joint_positions_wrists_10frame_step1": 60,
        }

        specs: list[SonicObservationSpec] = []
        for name in enabled_names:
            if name not in supported:
                raise ValueError(f"Unsupported SONIC encoder observation term in adapter: '{name}'")
            specs.append(SonicObservationSpec(name=name, dim=int(supported[name])))
        return specs

    def _setup_encoder(self) -> None:
        _ensure_exists(self.encoder_onnx)

        enabled_encoder_obs = self._enabled_encoder_observations(self.obs_config_full)
        self.encoder_obs_specs = self._build_encoder_observation_specs(enabled_encoder_obs)
        self.encoder_required_obs = self._encoder_mode_requirements(self.obs_config_full).get(
            self.encoder_mode_id, set()
        )
        if not self.encoder_required_obs:
            # Fallback to a practical default (release g1 mode) if config lookup fails.
            self.encoder_required_obs = {
                "encoder_mode_4",
                "motion_joint_positions_10frame_step5",
                "motion_joint_velocities_10frame_step5",
                "motion_anchor_orientation_10frame_step5",
            }

        available = {spec.name for spec in self.encoder_obs_specs}
        missing_required = sorted(self.encoder_required_obs - available)
        if missing_required:
            raise ValueError(
                "Required encoder observations are not enabled in config: "
                f"{missing_required}"
            )

        self.encoder_session = onnxruntime.InferenceSession(
            self.encoder_onnx,
            providers=["CPUExecutionProvider"],
        )
        self.encoder_input_name = self.encoder_session.get_inputs()[0].name
        self.encoder_output_name = self.encoder_session.get_outputs()[0].name
        self.encoder_input_dim = int(self.encoder_session.get_inputs()[0].shape[-1])
        self.encoder_output_dim = int(self.encoder_session.get_outputs()[0].shape[-1])

        built_encoder_dim = int(sum(spec.dim for spec in self.encoder_obs_specs))
        if built_encoder_dim != self.encoder_input_dim:
            raise ValueError(
                f"SONIC encoder observation dimension mismatch: built {built_encoder_dim}, "
                f"model expects {self.encoder_input_dim}"
            )
        if self.encoder_output_dim != self.token_dim:
            raise ValueError(
                f"SONIC encoder output dim mismatch: model outputs {self.encoder_output_dim}, "
                f"token_dim={self.token_dim}"
            )

        self.encoder_obs_offsets = {}
        offset = 0
        for spec in self.encoder_obs_specs:
            self.encoder_obs_offsets[spec.name] = (offset, offset + spec.dim)
            offset += spec.dim

        if self.unified_trajectory is not None:
            self.reference_motion = SonicReferenceMotion.from_unified_trajectory(
                self.unified_trajectory,
                motion_source=self.reference_motion_source,
                target_dt=self.control_dt,
            )
        else:
            if self.reference_motion_dir is None:
                raise RuntimeError("Reference motion source is not configured")
            if not Path(self.reference_motion_dir).is_dir():
                raise FileNotFoundError(self.reference_motion_dir)
            self.reference_motion = SonicReferenceMotion.from_dir(self.reference_motion_dir)
        self.motion_frame = 0
        self.motion_play = True

    def _advance_motion_frame(self) -> None:
        if self.reference_motion is None or not self.motion_play:
            return
        self.motion_frame += 1
        if self.motion_frame >= self.reference_motion.timesteps:
            self.motion_frame = 0

    def _motion_target_frame(self, *, frame_idx: int, step_size: int) -> int:
        if self.reference_motion is None:
            raise RuntimeError("Reference motion is not initialized")
        target = self.motion_frame
        if self.motion_play:
            target += int(frame_idx) * int(step_size)
        return min(target, self.reference_motion.timesteps - 1)

    def _gather_motion_joint_positions(
        self,
        *,
        num_frames: int,
        step_size: int,
        joint_indexes: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.reference_motion is None:
            raise RuntimeError("Reference motion is not initialized")
        chunks: list[np.ndarray] = []
        for f in range(num_frames):
            t = self._motion_target_frame(frame_idx=f, step_size=step_size)
            q = self.reference_motion.joint_pos_isaaclab[t]
            if joint_indexes is not None:
                q = q[joint_indexes]
            chunks.append(np.asarray(q, dtype=np.float64))
        return np.concatenate(chunks, axis=0)

    def _gather_motion_joint_velocities(
        self,
        *,
        num_frames: int,
        step_size: int,
        joint_indexes: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.reference_motion is None:
            raise RuntimeError("Reference motion is not initialized")
        chunks: list[np.ndarray] = []
        for f in range(num_frames):
            t = self._motion_target_frame(frame_idx=f, step_size=step_size)
            if self.motion_play:
                dq = self.reference_motion.joint_vel_isaaclab[t]
            else:
                dq = np.zeros(29, dtype=np.float64)
            if joint_indexes is not None:
                dq = dq[joint_indexes]
            chunks.append(np.asarray(dq, dtype=np.float64))
        return np.concatenate(chunks, axis=0)

    def _gather_motion_root_z(self, *, num_frames: int, step_size: int) -> np.ndarray:
        if self.reference_motion is None:
            raise RuntimeError("Reference motion is not initialized")
        out = np.zeros(num_frames, dtype=np.float64)
        for f in range(num_frames):
            t = self._motion_target_frame(frame_idx=f, step_size=step_size)
            out[f] = float(self.reference_motion.root_pos_xyz[t, 2])
        return out

    def _compute_apply_delta_heading(self, root_quat_wxyz: np.ndarray) -> np.ndarray:
        if self.reference_motion is None:
            raise RuntimeError("Reference motion is not initialized")

        root_q = _normalize_quat_wxyz(root_quat_wxyz)
        if not self._heading_initialized:
            self._heading_initialized = True
            self._heading_init_base_quat = root_q.copy()
            self._heading_init_ref_root_quat = self.reference_motion.root_quat_wxyz[
                self.motion_frame
            ].copy()
        if self.motion_frame == 0:
            self._heading_init_ref_root_quat = self.reference_motion.root_quat_wxyz[0].copy()

        init_heading = _heading_quat_wxyz(self._heading_init_base_quat)
        data_heading_inv = _quat_conjugate_wxyz(_heading_quat_wxyz(self._heading_init_ref_root_quat))
        return _quat_mul_wxyz(init_heading, data_heading_inv)

    def _gather_motion_anchor_orientation(
        self,
        *,
        root_quat_wxyz: np.ndarray,
        num_frames: int,
        step_size: int,
    ) -> np.ndarray:
        if self.reference_motion is None:
            raise RuntimeError("Reference motion is not initialized")
        apply_delta_heading = self._compute_apply_delta_heading(root_quat_wxyz)
        base_quat = _normalize_quat_wxyz(root_quat_wxyz)

        chunks: list[np.ndarray] = []
        for f in range(num_frames):
            t = self._motion_target_frame(frame_idx=f, step_size=step_size)
            ref_root_quat = self.reference_motion.root_quat_wxyz[t]
            new_ref_root = _quat_mul_wxyz(apply_delta_heading, ref_root_quat)
            base_to_ref = _quat_mul_wxyz(_quat_conjugate_wxyz(base_quat), new_ref_root)
            rot = _quat_to_rotmat_wxyz(base_to_ref)
            chunks.append(
                np.asarray(
                    [rot[0, 0], rot[0, 1], rot[1, 0], rot[1, 1], rot[2, 0], rot[2, 1]],
                    dtype=np.float64,
                )
            )
        return np.concatenate(chunks, axis=0)

    def _build_encoder_obs(self, *, root_quat_wxyz: np.ndarray) -> np.ndarray:
        if self.encoder_session is None:
            raise RuntimeError("Encoder session is not initialized")

        obs = np.zeros(self.encoder_input_dim, dtype=np.float64)
        for spec in self.encoder_obs_specs:
            start, end = self.encoder_obs_offsets[spec.name]
            if spec.name not in self.encoder_required_obs:
                continue

            if spec.name == "encoder_mode_4":
                obs[start:end] = np.asarray(
                    [float(self.encoder_mode_id), 0.0, 0.0, 0.0], dtype=np.float64
                )
            elif spec.name == "motion_joint_positions_10frame_step5":
                obs[start:end] = self._gather_motion_joint_positions(num_frames=10, step_size=5)
            elif spec.name == "motion_joint_velocities_10frame_step5":
                obs[start:end] = self._gather_motion_joint_velocities(num_frames=10, step_size=5)
            elif spec.name == "motion_anchor_orientation_10frame_step5":
                obs[start:end] = self._gather_motion_anchor_orientation(
                    root_quat_wxyz=root_quat_wxyz, num_frames=10, step_size=5
                )
            elif spec.name == "motion_root_z_position_10frame_step5":
                obs[start:end] = self._gather_motion_root_z(num_frames=10, step_size=5)
            elif spec.name == "motion_root_z_position":
                obs[start:end] = self._gather_motion_root_z(num_frames=1, step_size=1)
            elif spec.name == "motion_anchor_orientation":
                obs[start:end] = self._gather_motion_anchor_orientation(
                    root_quat_wxyz=root_quat_wxyz, num_frames=1, step_size=1
                )
            elif spec.name == "motion_joint_positions_lowerbody_10frame_step5":
                obs[start:end] = self._gather_motion_joint_positions(
                    num_frames=10,
                    step_size=5,
                    joint_indexes=LOWER_BODY_MUJOCO_ORDER_IN_ISAACLAB_INDEX,
                )
            elif spec.name == "motion_joint_velocities_lowerbody_10frame_step5":
                obs[start:end] = self._gather_motion_joint_velocities(
                    num_frames=10,
                    step_size=5,
                    joint_indexes=LOWER_BODY_MUJOCO_ORDER_IN_ISAACLAB_INDEX,
                )
            elif spec.name == "motion_joint_positions_wrists_10frame_step1":
                obs[start:end] = self._gather_motion_joint_positions(
                    num_frames=10,
                    step_size=1,
                    joint_indexes=WRIST_ISAACLAB_ORDER_IN_ISAACLAB_INDEX,
                )
            elif spec.name == "smpl_anchor_orientation_10frame_step1":
                obs[start:end] = self._gather_motion_anchor_orientation(
                    root_quat_wxyz=root_quat_wxyz, num_frames=10, step_size=1
                )
            elif spec.name in {"vr_3point_local_target", "vr_3point_local_orn_target", "smpl_joints_10frame_step1"}:
                # Keep zeros when these optional sources are not connected.
                continue
            else:
                raise ValueError(f"Unsupported required encoder observation '{spec.name}'")

        self.last_encoder_obs_dim = int(obs.shape[0])
        return obs[None, :].astype(np.float32)

    def _update_encoder_token(self, *, root_quat_wxyz: np.ndarray) -> None:
        if not isinstance(self.token_provider, EncoderTokenProvider):
            return
        if self.encoder_session is None:
            raise RuntimeError("Encoder token provider is enabled but encoder session is missing")

        encoder_obs = self._build_encoder_obs(root_quat_wxyz=root_quat_wxyz)
        token_out = self.encoder_session.run(
            [self.encoder_output_name], {self.encoder_input_name: encoder_obs}
        )[0]
        token_vec = np.asarray(token_out, dtype=np.float64).reshape(-1)
        self.token_provider.set_token(token_vec)

    def set_external_token(self, token: np.ndarray) -> None:
        if not isinstance(self.token_provider, MutableExternalTokenProvider):
            raise TypeError("Current token provider is not mutable/external")
        self.token_provider.set_token(token)

    def _find_root_addresses(self) -> tuple[int, int]:
        joint_names = [self.plant.model.joint(i).name for i in range(self.plant.model.njnt)]
        for candidate in ("floating_base_joint", "pelvis_root"):
            if candidate in joint_names:
                j_id = joint_names.index(candidate)
                return int(self.plant.model.jnt_qposadr[j_id]), int(self.plant.model.jnt_dofadr[j_id])
        raise ValueError("Cannot find root joint name (floating_base_joint or pelvis_root)")

    def _get_root_quat_and_ang_vel(self) -> tuple[np.ndarray, np.ndarray]:
        qpos = self.plant.data.qpos
        qvel = self.plant.data.qvel
        root_quat_wxyz = np.asarray(
            qpos[self._root_qpos_adr + 3 : self._root_qpos_adr + 7], dtype=np.float64
        )
        root_ang_vel = np.asarray(
            qvel[self._root_qvel_adr + 3 : self._root_qvel_adr + 6], dtype=np.float64
        )
        return root_quat_wxyz, root_ang_vel

    @staticmethod
    def _gravity_dir_from_quat(quat_wxyz: np.ndarray) -> np.ndarray:
        qw, qx, qy, qz = [float(v) for v in quat_wxyz]
        return np.asarray(
            [
                2.0 * (-qz * qx + qw * qy),
                -2.0 * (qz * qy + qw * qx),
                1.0 - 2.0 * (qw * qw + qz * qz),
            ],
            dtype=np.float64,
        )

    def _canonical_to_isaaclab_q_minus_default(self, q_canonical: np.ndarray) -> np.ndarray:
        idx = self.spec.isaaclab_to_canonical_idx
        return q_canonical[idx] - self.spec.default_q_canonical[idx]

    def _canonical_to_isaaclab_dq(self, dq_canonical: np.ndarray) -> np.ndarray:
        return dq_canonical[self.spec.isaaclab_to_canonical_idx]

    def _append_current_state_to_history(
        self,
        *,
        q_canonical: np.ndarray,
        dq_canonical: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_ang_vel: np.ndarray,
    ) -> None:
        self.history.append(
            body_q_isaaclab=self._canonical_to_isaaclab_q_minus_default(q_canonical),
            body_dq_isaaclab=self._canonical_to_isaaclab_dq(dq_canonical),
            last_action_isaaclab=self.last_action_raw,
            base_ang_vel=root_ang_vel,
            gravity_dir=self._gravity_dir_from_quat(root_quat_wxyz),
        )

    def _build_policy_obs(self) -> np.ndarray:
        token = self.token_provider.get_token()
        if token.shape != (self.token_dim,):
            raise ValueError(f"Expected token shape {(self.token_dim,)}, got {token.shape}")

        chunks: list[np.ndarray] = []
        for spec in self.obs_specs:
            if spec.name == "token_state":
                chunks.append(token)
            elif spec.name == "his_base_angular_velocity_10frame_step1":
                chunks.append(self.history.sample_base_ang_vel(num_frames=10, step_size=1))
            elif spec.name == "his_body_joint_positions_10frame_step1":
                chunks.append(self.history.sample_body_q(num_frames=10, step_size=1))
            elif spec.name == "his_body_joint_velocities_10frame_step1":
                chunks.append(self.history.sample_body_dq(num_frames=10, step_size=1))
            elif spec.name == "his_last_actions_10frame_step1":
                chunks.append(self.history.sample_last_action(num_frames=10, step_size=1))
            elif spec.name == "his_gravity_dir_10frame_step1":
                chunks.append(self.history.sample_gravity_dir(num_frames=10, step_size=1))
            else:  # pragma: no cover
                raise ValueError(f"Unsupported SONIC observation '{spec.name}'")

        return np.concatenate(chunks, axis=0)[None, :].astype(np.float32)

    def _project_raw_action_to_q_des(self, raw_action_isaaclab: np.ndarray) -> tuple[np.ndarray, int]:
        q_des = self.spec.default_q_canonical + (
            raw_action_isaaclab[self.spec.canonical_to_isaaclab_idx] * self.spec.action_scale_canonical
        )
        q_des_clipped = np.clip(
            q_des,
            self.joint_limits["lower"],
            self.joint_limits["upper"],
        )
        num_q_clipped = int(np.count_nonzero(np.abs(q_des_clipped - q_des) > 1e-12))
        return q_des_clipped, num_q_clipped

    def _compute_tau_from_q_des(
        self,
        q_des: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        tau = self.spec.kp_canonical * (q_des - q) + self.spec.kd_canonical * (0.0 - dq)
        tau_lower = np.maximum(
            self.actuator_ctrlrange["lower"],
            -self.spec.tau_limit_canonical,
        )
        tau_upper = np.minimum(
            self.actuator_ctrlrange["upper"],
            self.spec.tau_limit_canonical,
        )
        tau_clipped = np.clip(
            tau,
            tau_lower,
            tau_upper,
        )
        num_tau_clipped = int(np.count_nonzero(np.abs(tau_clipped - tau) > 1e-12))
        return tau_clipped, num_tau_clipped

    def _apply_q_des_via_substep_pd(
        self,
        q_des: np.ndarray,
        *,
        do_step: bool,
    ) -> tuple[np.ndarray, int]:
        if not do_step:
            state = self.plant.get_canonical_state()
            tau, num_tau_clipped = self._compute_tau_from_q_des(q_des, state.q, state.dq)
            self.plant.set_torque(tau)
            return tau, num_tau_clipped

        last_tau = np.zeros_like(q_des)
        total_tau_clipped = 0

        for _ in range(self.control_substeps):
            state = self.plant.get_canonical_state()
            tau, num_tau_clipped = self._compute_tau_from_q_des(q_des, state.q, state.dq)
            self.plant.set_torque(tau)
            self.plant.step(1)
            last_tau = tau
            total_tau_clipped += num_tau_clipped

        return last_tau, total_tau_clipped

    def step_init_once(self, *, do_step: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
        state = self.plant.get_canonical_state()
        q = state.q
        progress = min(self.init_count + 1, self.init_interp_steps) / self.init_interp_steps
        q_des = q + (self.spec.default_q_canonical - q) * progress
        q_des = np.clip(q_des, self.joint_limits["lower"], self.joint_limits["upper"])
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)
        self.init_count += 1
        return q_des, tau, num_tau_clipped

    def step_once(self, *, do_step: bool = True) -> SonicStepResult:
        state = self.plant.get_canonical_state()
        q = state.q
        dq = state.dq
        root_quat_wxyz, root_ang_vel = self._get_root_quat_and_ang_vel()

        # SONIC logs the current robot state first, then gathers historical observations.
        self._append_current_state_to_history(
            q_canonical=q,
            dq_canonical=dq,
            root_quat_wxyz=root_quat_wxyz,
            root_ang_vel=root_ang_vel,
        )

        self._update_encoder_token(root_quat_wxyz=root_quat_wxyz)

        obs = self._build_policy_obs()
        raw_action = self.ort_session.run([self.output_name], {self.input_name: obs})[0]
        raw_action = np.asarray(raw_action, dtype=np.float64).reshape(-1)
        if raw_action.shape != (29,):
            raise ValueError(f"Expected SONIC raw action shape (29,), got {raw_action.shape}")

        q_des, num_q_clipped = self._project_raw_action_to_q_des(raw_action)
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)

        result = SonicStepResult(
            obs_dim=int(obs.shape[-1]),
            policy_input_dim=int(obs.shape[-1]),
            token_norm=float(np.linalg.norm(self.token_provider.get_token())),
            action_raw=raw_action.copy(),
            q_des=q_des.copy(),
            tau=tau.copy(),
            num_q_clipped=num_q_clipped,
            num_tau_clipped=num_tau_clipped,
            step_index=self.step_idx,
        )

        self.last_action_raw = raw_action.copy()
        self._advance_motion_frame()
        self.step_idx += 1
        return result

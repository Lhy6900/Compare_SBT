"""decoupled_wbc adapter built on top of the unified benchmark MuJoCo plant.

This adapter intentionally preserves the original split:
- lower body: one of two ONNX policies (`balance` / `walk`) producing 15-DoF q_des
- upper body: external/default provider producing 14-DoF q_des

The adapter fuses both branches into a full canonical_29 q_des, then applies
fixed PD inside the unified benchmark plant.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime
import yaml

from ..baseline import CANONICAL_29_JOINT_NAMES, FrameworkPaths
from ..mujoco_plant import UnifiedMujocoPlant


def _require_mujoco():
    try:
        import mujoco  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Failed to import `mujoco`. "
            "Use the workspace venv that already contains MuJoCo."
        ) from exc
    return mujoco


def _ensure_exists(path: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(path)


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict YAML at {path}, got {type(data)}")
    return data


def _as_vector(arr: np.ndarray | list[float] | tuple[float, ...], dim: int) -> np.ndarray:
    vec = np.asarray(arr, dtype=np.float64).reshape(-1)
    if vec.shape != (dim,):
        raise ValueError(f"Expected shape {(dim,)}, got {vec.shape}")
    return vec


def _quat_rotate_inverse_wxyz(quat_wxyz: np.ndarray, vec_xyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    v = np.asarray(vec_xyz, dtype=np.float64).reshape(3)
    w, x, y, z = [float(vv) for vv in q]
    q_conj = np.asarray([w, -x, -y, -z], dtype=np.float64)
    return np.asarray(
        [
            v[0] * (q_conj[0] ** 2 + q_conj[1] ** 2 - q_conj[2] ** 2 - q_conj[3] ** 2)
            + v[1] * 2.0 * (q_conj[1] * q_conj[2] - q_conj[0] * q_conj[3])
            + v[2] * 2.0 * (q_conj[1] * q_conj[3] + q_conj[0] * q_conj[2]),
            v[0] * 2.0 * (q_conj[1] * q_conj[2] + q_conj[0] * q_conj[3])
            + v[1] * (q_conj[0] ** 2 - q_conj[1] ** 2 + q_conj[2] ** 2 - q_conj[3] ** 2)
            + v[2] * 2.0 * (q_conj[2] * q_conj[3] - q_conj[0] * q_conj[1]),
            v[0] * 2.0 * (q_conj[1] * q_conj[3] - q_conj[0] * q_conj[2])
            + v[1] * 2.0 * (q_conj[2] * q_conj[3] + q_conj[0] * q_conj[1])
            + v[2] * (q_conj[0] ** 2 - q_conj[1] ** 2 - q_conj[2] ** 2 + q_conj[3] ** 2),
        ],
        dtype=np.float64,
    )


def _gravity_orientation_from_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    return _quat_rotate_inverse_wxyz(quat_wxyz, np.asarray([0.0, 0.0, -1.0], dtype=np.float64))


def _rotation_matrix_to_rpy_xyz(rot: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to roll/pitch/yaw with xyz convention."""
    R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    cos_pitch = np.cos(pitch)
    if abs(cos_pitch) > 1e-8:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return np.asarray([roll, pitch, yaw], dtype=np.float64)


def _normalize_upper_body_semantic_pose(
    pose: np.ndarray | list[float] | tuple[float, ...],
) -> np.ndarray:
    """Normalize semantic upper-body target to 17 dims: waist(3) + arms/wrists(14)."""
    arr = np.asarray(pose, dtype=np.float64).reshape(-1)
    if arr.shape == (17,):
        return arr.copy()
    if arr.shape == (14,):
        return np.concatenate([np.zeros(3, dtype=np.float64), arr], axis=0)
    if arr.shape == (29,):
        return arr[12:29].copy()
    raise ValueError(
        "Expected semantic upper-body pose with 14, 17, or 29 dims; "
        f"got {arr.shape}"
    )


@dataclass(frozen=True)
class DecoupledStaticSpec:
    canonical_joint_names: tuple[str, ...]
    lower_body_indices_canonical: np.ndarray  # (15,)
    upper_body_indices_canonical: np.ndarray  # (14,)
    obs_single_dim: int
    obs_history_len: int
    policy_input_dim: int
    lower_action_dim: int
    navigate_cmd_dim: int
    torso_rpy_dim: int
    upper_body_dim: int


DECOUPLED_STATIC_SPEC = DecoupledStaticSpec(
    canonical_joint_names=CANONICAL_29_JOINT_NAMES,
    lower_body_indices_canonical=np.arange(15, dtype=np.int64),
    upper_body_indices_canonical=np.arange(15, 29, dtype=np.int64),
    obs_single_dim=86,
    obs_history_len=6,
    policy_input_dim=516,
    lower_action_dim=15,
    navigate_cmd_dim=3,
    torso_rpy_dim=3,
    upper_body_dim=14,
)


class UpperBodyPoseProvider:
    """Pluggable upper-body target source for the decoupled adapter."""

    name = "base"

    def get_upper_body_q_des(self, *, step_index: int) -> np.ndarray:
        raise NotImplementedError


class DefaultUpperBodyPoseProvider(UpperBodyPoseProvider):
    name = "default"

    def __init__(self, upper_body_q_des: np.ndarray) -> None:
        self._q = _as_vector(upper_body_q_des, DECOUPLED_STATIC_SPEC.upper_body_dim).copy()

    def get_upper_body_q_des(self, *, step_index: int) -> np.ndarray:
        del step_index
        return self._q.copy()


class MutableExternalUpperBodyPoseProvider(UpperBodyPoseProvider):
    name = "external"

    def __init__(self, upper_body_q_des: np.ndarray) -> None:
        self._q = _as_vector(upper_body_q_des, DECOUPLED_STATIC_SPEC.upper_body_dim).copy()

    def set_upper_body_q_des(self, upper_body_q_des: np.ndarray) -> None:
        self._q = _as_vector(upper_body_q_des, DECOUPLED_STATIC_SPEC.upper_body_dim).copy()

    def get_upper_body_q_des(self, *, step_index: int) -> np.ndarray:
        del step_index
        return self._q.copy()


class SequenceUpperBodyPoseProvider(UpperBodyPoseProvider):
    name = "file"

    def __init__(self, sequence: np.ndarray, *, loop: bool = True) -> None:
        seq = np.asarray(sequence, dtype=np.float64)
        if seq.ndim != 2 or seq.shape[1] != DECOUPLED_STATIC_SPEC.upper_body_dim:
            raise ValueError(
                "Expected upper-body sequence shape [T, 14], "
                f"got {seq.shape}"
            )
        self._seq = seq.copy()
        self._loop = bool(loop)

    def get_upper_body_q_des(self, *, step_index: int) -> np.ndarray:
        if self._loop:
            idx = int(step_index) % int(self._seq.shape[0])
        else:
            idx = min(int(step_index), int(self._seq.shape[0]) - 1)
        return self._seq[idx].copy()


def load_upper_body_sequence_file(path: str) -> np.ndarray:
    """Load upper-body target sequence as [T, 14].

    Accepted per-frame layouts:
    - 14: upper body only
    - 17: waist(3) + upper body(14); waist is dropped
    - 29: canonical full-body; upper-body slice is taken
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        if len(data.files) == 0:
            raise ValueError(f"npz file has no arrays: {path}")
        arr = data[data.files[0]]
    elif suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            arr = json.load(f)
    else:
        try:
            arr = np.loadtxt(path, delimiter=",")
        except Exception:
            arr = np.loadtxt(path)

    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[None, :]
    if out.ndim != 2:
        raise ValueError(f"Expected rank-2 array for upper-body sequence, got {out.shape}")

    if out.shape[1] == DECOUPLED_STATIC_SPEC.upper_body_dim:
        return out
    if out.shape[1] == 17:
        return out[:, 3:].copy()
    if out.shape[1] == 29:
        return out[:, DECOUPLED_STATIC_SPEC.upper_body_indices_canonical].copy()
    raise ValueError(
        "Upper-body sequence must have 14, 17, or 29 columns; "
        f"got {out.shape[1]}"
    )


@dataclass
class DecoupledStepResult:
    """Structured debug output for one decoupled control step."""

    obs_dim: int
    policy_input_dim: int
    selected_policy: str
    navigate_cmd: np.ndarray
    base_height_command: float
    torso_rpy_cmd: np.ndarray
    lower_action_raw: np.ndarray
    q_des_lower: np.ndarray
    q_des_upper: np.ndarray
    q_des: np.ndarray
    tau: np.ndarray
    num_q_clipped: int
    num_tau_clipped: int
    step_index: int
    adapter_version: str = "v1"
    semantic_time_s: float | None = None
    upper_body_target_full: np.ndarray | None = None


@dataclass
class SemanticWaypointState:
    """Time-parameterized semantic command for decoupled_wbc."""

    target_upper_body_pose: np.ndarray  # (17,) = waist(3) + arms/wrists(14)
    navigate_cmd: np.ndarray  # (3,)
    base_height_command: float


class SemanticWaypointInterpolator:
    """Lightweight local equivalent of decoupled_wbc upper-body interpolation semantics."""

    def __init__(
        self,
        *,
        init_time: float,
        init_state: SemanticWaypointState,
    ) -> None:
        self._times: list[float] = [float(init_time)]
        self._states: list[SemanticWaypointState] = [self._copy_state(init_state)]

    @staticmethod
    def _copy_state(state: SemanticWaypointState) -> SemanticWaypointState:
        return SemanticWaypointState(
            target_upper_body_pose=state.target_upper_body_pose.copy(),
            navigate_cmd=state.navigate_cmd.copy(),
            base_height_command=float(state.base_height_command),
        )

    def get_action(self, time_s: float) -> SemanticWaypointState:
        t = float(time_s)
        if t <= self._times[0]:
            return self._copy_state(self._states[0])
        if t >= self._times[-1]:
            return self._copy_state(self._states[-1])

        idx = int(np.searchsorted(np.asarray(self._times, dtype=np.float64), t, side="right"))
        t0 = self._times[idx - 1]
        t1 = self._times[idx]
        s0 = self._states[idx - 1]
        s1 = self._states[idx]
        if t1 <= t0:
            return self._copy_state(s1)

        alpha = float((t - t0) / (t1 - t0))
        return SemanticWaypointState(
            target_upper_body_pose=(
                (1.0 - alpha) * s0.target_upper_body_pose + alpha * s1.target_upper_body_pose
            ),
            navigate_cmd=(1.0 - alpha) * s0.navigate_cmd + alpha * s1.navigate_cmd,
            base_height_command=(
                (1.0 - alpha) * float(s0.base_height_command)
                + alpha * float(s1.base_height_command)
            ),
        )

    def schedule_goal(
        self,
        goal: dict[str, Any],
        *,
        current_time_s: float,
    ) -> None:
        if "target_time" not in goal:
            return

        target_time = goal["target_time"]
        gc_time = float(goal.get("interpolation_garbage_collection_time", current_time_s))

        if isinstance(target_time, list):
            target_times = [float(v) for v in target_time]
        else:
            target_times = [float(target_time)]

        current_state = self.get_action(gc_time)
        future: list[tuple[float, SemanticWaypointState]] = []
        for t, state in zip(self._times, self._states):
            if float(t) > gc_time:
                future.append((float(t), self._copy_state(state)))

        self._times = [gc_time]
        self._states = [current_state]

        for t, state in future:
            self._times.append(t)
            self._states.append(state)

        raw_upper = goal.get("target_upper_body_pose")
        raw_nav = goal.get("navigate_cmd", np.zeros(3, dtype=np.float64))
        raw_height = goal.get("base_height_command", current_state.base_height_command)

        upper_list = self._normalize_goal_field(raw_upper, len(target_times), default=current_state.target_upper_body_pose)
        nav_list = self._normalize_goal_field(raw_nav, len(target_times), default=np.zeros(3, dtype=np.float64))
        height_list = self._normalize_goal_field(raw_height, len(target_times), default=np.asarray([current_state.base_height_command], dtype=np.float64))

        prev_state = self._states[-1]
        prev_time = self._times[-1]

        for idx, t in enumerate(target_times):
            target_state = SemanticWaypointState(
                target_upper_body_pose=_normalize_upper_body_semantic_pose(upper_list[idx]),
                navigate_cmd=_as_vector(nav_list[idx], 3),
                base_height_command=float(np.asarray(height_list[idx], dtype=np.float64).reshape(-1)[0]),
            )

            scheduled_time = max(float(t), prev_time)
            if abs(scheduled_time - prev_time) < 1e-12:
                self._states[-1] = target_state
                self._times[-1] = scheduled_time
            else:
                self._times.append(scheduled_time)
                self._states.append(target_state)

            prev_time = scheduled_time
            prev_state = target_state
            del prev_state

        merged = sorted(zip(self._times, self._states), key=lambda x: x[0])
        dedup_times: list[float] = []
        dedup_states: list[SemanticWaypointState] = []
        for t, s in merged:
            if dedup_times and abs(t - dedup_times[-1]) < 1e-12:
                dedup_states[-1] = s
            else:
                dedup_times.append(t)
                dedup_states.append(s)
        self._times = dedup_times
        self._states = dedup_states

    @staticmethod
    def _normalize_goal_field(
        value: Any,
        num_targets: int,
        *,
        default: np.ndarray,
    ) -> list[np.ndarray]:
        default_arr = np.asarray(default, dtype=np.float64).reshape(-1)
        default_is_scalar = default_arr.size == 1

        if value is None:
            return [default_arr.copy() for _ in range(num_targets)]

        if isinstance(value, list):
            if len(value) == num_targets:
                if len(value) == 0:
                    return []
                if default_is_scalar and np.isscalar(value[0]):
                    return [
                        np.asarray([value[i]], dtype=np.float64).reshape(-1)
                        for i in range(num_targets)
                    ]
                if not np.isscalar(value[0]):
                    return [np.asarray(v, dtype=np.float64).reshape(-1) for v in value]
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim == 1:
                return [arr.copy() for _ in range(num_targets)]
            if arr.ndim == 2 and arr.shape[0] == num_targets:
                return [arr[i].copy() for i in range(num_targets)]

        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim == 1:
            if default_is_scalar and arr.shape[0] == num_targets:
                return [np.asarray([arr[i]], dtype=np.float64) for i in range(num_targets)]
            return [arr.copy() for _ in range(num_targets)]
        if arr.ndim == 2 and arr.shape[0] == num_targets:
            return [arr[i].copy() for i in range(num_targets)]

        raise ValueError(
            "Cannot normalize semantic goal field with "
            f"value type={type(value)} shape={getattr(arr, 'shape', None)}"
        )


class DecoupledAdapter:
    """Adapter for decoupled_wbc lower-body gear-wbc + upper-body provider."""

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        gear_wbc_yaml: str | None = None,
        balance_onnx: str | None = None,
        walk_onnx: str | None = None,
        teleop_yaml: str | None = None,
        control_rate_hz: float = 50.0,
        init_duration_s: float = 3.0,
        upper_body_provider: UpperBodyPoseProvider | None = None,
        upper_body_source: str = "default",
        upper_body_file: str | None = None,
        upper_body_loop: bool = True,
    ) -> None:
        self.paths = FrameworkPaths()
        self.plant = plant
        self.spec = DECOUPLED_STATIC_SPEC
        self.gear_wbc_yaml = gear_wbc_yaml or self.paths.decoupled_gear_wbc_yaml
        self.balance_onnx = balance_onnx or self.paths.decoupled_balance_onnx
        self.walk_onnx = walk_onnx or self.paths.decoupled_walk_onnx
        self.teleop_yaml = teleop_yaml or self.paths.decoupled_teleop_yaml

        for path in [self.gear_wbc_yaml, self.balance_onnx, self.walk_onnx]:
            _ensure_exists(path)

        if tuple(self.plant.canonical_joint_names) != tuple(CANONICAL_29_JOINT_NAMES):
            raise ValueError("Plant canonical joints do not match frozen canonical_29.")

        self.config = self._load_gear_wbc_config(self.gear_wbc_yaml)
        self.default_q_upper = self._load_default_upper_body_q(self.teleop_yaml)
        self.default_q_lower = self.config["default_angles"].copy()
        self.default_q_canonical = np.concatenate([self.default_q_lower, self.default_q_upper], axis=0)

        self.upper_body_provider = self._build_upper_body_provider(
            upper_body_provider=upper_body_provider,
            upper_body_source=upper_body_source,
            upper_body_file=upper_body_file,
            upper_body_loop=upper_body_loop,
            default_upper_body_q=self.default_q_upper,
        )

        self.balance_session = onnxruntime.InferenceSession(
            self.balance_onnx,
            providers=["CPUExecutionProvider"],
        )
        self.walk_session = onnxruntime.InferenceSession(
            self.walk_onnx,
            providers=["CPUExecutionProvider"],
        )
        self.balance_input_name = self.balance_session.get_inputs()[0].name
        self.balance_output_name = self.balance_session.get_outputs()[0].name
        self.walk_input_name = self.walk_session.get_inputs()[0].name
        self.walk_output_name = self.walk_session.get_outputs()[0].name

        self._validate_model_io(self.balance_session, name="balance")
        self._validate_model_io(self.walk_session, name="walk")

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
        self.last_lower_action = np.zeros(self.spec.lower_action_dim, dtype=np.float64)

        self.navigate_cmd = self.config["cmd_init"].copy()
        self.base_height_command = float(self.config["height_cmd"])
        self.torso_rpy_cmd = self.config["rpy_cmd"].copy()

        self.joint_limits = self.plant.get_canonical_joint_limits()
        self.actuator_ctrlrange = self.plant.get_canonical_actuator_ctrlrange()
        self._root_qpos_adr, self._root_qvel_adr = self._find_root_addresses()

        self.obs_history = deque(maxlen=self.spec.obs_history_len)
        for _ in range(self.spec.obs_history_len):
            self.obs_history.append(np.zeros(self.spec.obs_single_dim, dtype=np.float64))

    def reset_runtime_state(self) -> None:
        """Clear short-horizon policy history after an external plant reset."""
        self.last_lower_action = np.zeros(self.spec.lower_action_dim, dtype=np.float64)
        self.obs_history.clear()
        for _ in range(self.spec.obs_history_len):
            self.obs_history.append(np.zeros(self.spec.obs_single_dim, dtype=np.float64))

    @staticmethod
    def _load_gear_wbc_config(path: str) -> dict[str, Any]:
        cfg = _load_yaml(path)
        for key in ["kps", "kds", "default_angles", "cmd_scale", "cmd_init", "rpy_cmd"]:
            cfg[key] = np.asarray(cfg[key], dtype=np.float64)

        if int(cfg["num_actions"]) != DECOUPLED_STATIC_SPEC.lower_action_dim:
            raise ValueError(
                f"Expected num_actions={DECOUPLED_STATIC_SPEC.lower_action_dim}, got {cfg['num_actions']}"
            )
        if int(cfg["num_obs"]) != DECOUPLED_STATIC_SPEC.policy_input_dim:
            raise ValueError(
                f"Expected num_obs={DECOUPLED_STATIC_SPEC.policy_input_dim}, got {cfg['num_obs']}"
            )
        if int(cfg["obs_history_len"]) != DECOUPLED_STATIC_SPEC.obs_history_len:
            raise ValueError(
                f"Expected obs_history_len={DECOUPLED_STATIC_SPEC.obs_history_len}, got {cfg['obs_history_len']}"
            )
        if cfg["default_angles"].shape != (DECOUPLED_STATIC_SPEC.lower_action_dim,):
            raise ValueError(
                f"Expected default_angles shape {(DECOUPLED_STATIC_SPEC.lower_action_dim,)}, got {cfg['default_angles'].shape}"
            )
        return cfg

    @staticmethod
    def _load_default_upper_body_q(path: str) -> np.ndarray:
        fallback = np.asarray(
            [0.0, 0.3, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        if not Path(path).exists():
            return fallback
        cfg = _load_yaml(path)
        raw = cfg.get("loco_upper_body_dof_pos")
        if raw is None:
            return fallback
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.shape == (17,):
            return arr[3:].copy()
        if arr.shape == (14,):
            return arr.copy()
        return fallback

    @staticmethod
    def _build_upper_body_provider(
        *,
        upper_body_provider: UpperBodyPoseProvider | None,
        upper_body_source: str,
        upper_body_file: str | None,
        upper_body_loop: bool,
        default_upper_body_q: np.ndarray,
    ) -> UpperBodyPoseProvider:
        if upper_body_provider is not None:
            sample = np.asarray(
                upper_body_provider.get_upper_body_q_des(step_index=0), dtype=np.float64
            ).reshape(-1)
            if sample.shape != (DECOUPLED_STATIC_SPEC.upper_body_dim,):
                raise ValueError(
                    "Provided upper-body provider must output shape "
                    f"{(DECOUPLED_STATIC_SPEC.upper_body_dim,)}, got {sample.shape}"
                )
            return upper_body_provider

        if upper_body_source == "default":
            return DefaultUpperBodyPoseProvider(default_upper_body_q)
        if upper_body_source == "file":
            if upper_body_file is None:
                raise ValueError("upper_body_file must be provided when upper_body_source='file'")
            _ensure_exists(upper_body_file)
            seq = load_upper_body_sequence_file(upper_body_file)
            return SequenceUpperBodyPoseProvider(seq, loop=upper_body_loop)
        if upper_body_source == "external":
            return MutableExternalUpperBodyPoseProvider(default_upper_body_q)
        raise ValueError(f"Unsupported upper_body_source: {upper_body_source}")

    @staticmethod
    def _validate_model_io(session: onnxruntime.InferenceSession, *, name: str) -> None:
        input_dim = int(session.get_inputs()[0].shape[-1])
        output_dim = int(session.get_outputs()[0].shape[-1])
        if input_dim != DECOUPLED_STATIC_SPEC.policy_input_dim:
            raise ValueError(
                f"{name} model input dim mismatch: expected {DECOUPLED_STATIC_SPEC.policy_input_dim}, got {input_dim}"
            )
        if output_dim != DECOUPLED_STATIC_SPEC.lower_action_dim:
            raise ValueError(
                f"{name} model output dim mismatch: expected {DECOUPLED_STATIC_SPEC.lower_action_dim}, got {output_dim}"
            )

    def set_goal(
        self,
        *,
        navigate_cmd: np.ndarray | list[float] | tuple[float, ...] | None = None,
        base_height_command: float | np.ndarray | None = None,
        torso_rpy_cmd: np.ndarray | list[float] | tuple[float, ...] | None = None,
        upper_body_q_des: np.ndarray | list[float] | tuple[float, ...] | None = None,
    ) -> None:
        if navigate_cmd is not None:
            self.navigate_cmd = _as_vector(navigate_cmd, self.spec.navigate_cmd_dim).copy()
        if base_height_command is not None:
            arr = np.asarray(base_height_command, dtype=np.float64).reshape(-1)
            if arr.size != 1:
                raise ValueError(f"Expected scalar base_height_command, got shape {arr.shape}")
            self.base_height_command = float(arr[0])
        if torso_rpy_cmd is not None:
            self.torso_rpy_cmd = _as_vector(torso_rpy_cmd, self.spec.torso_rpy_dim).copy()
        if upper_body_q_des is not None:
            if not isinstance(self.upper_body_provider, MutableExternalUpperBodyPoseProvider):
                raise TypeError(
                    "upper_body_q_des override requires upper_body_source='external' "
                    "or a mutable upper-body provider."
                )
            self.upper_body_provider.set_upper_body_q_des(
                _as_vector(upper_body_q_des, self.spec.upper_body_dim)
            )

    def set_external_upper_body_q_des(self, upper_body_q_des: np.ndarray) -> None:
        if not isinstance(self.upper_body_provider, MutableExternalUpperBodyPoseProvider):
            raise TypeError("Current upper-body provider is not mutable/external")
        self.upper_body_provider.set_upper_body_q_des(upper_body_q_des)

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

    def _build_single_obs(
        self,
        *,
        q_canonical: np.ndarray,
        dq_canonical: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_ang_vel: np.ndarray,
    ) -> np.ndarray:
        n_joints = len(self.spec.canonical_joint_names)
        padded_defaults = np.zeros(n_joints, dtype=np.float64)
        padded_defaults[: self.spec.lower_action_dim] = self.default_q_lower

        q_scaled = (q_canonical - padded_defaults) * float(self.config["dof_pos_scale"])
        dq_scaled = dq_canonical * float(self.config["dof_vel_scale"])
        gravity_orientation = _gravity_orientation_from_quat_wxyz(root_quat_wxyz)
        omega_scaled = root_ang_vel * float(self.config["ang_vel_scale"])

        single_obs = np.zeros(self.spec.obs_single_dim, dtype=np.float64)
        single_obs[0:3] = self.navigate_cmd[:3] * self.config["cmd_scale"]
        single_obs[3] = self.base_height_command
        single_obs[4:7] = self.torso_rpy_cmd
        single_obs[7:10] = omega_scaled
        single_obs[10:13] = gravity_orientation
        single_obs[13 : 13 + n_joints] = q_scaled
        single_obs[13 + n_joints : 13 + 2 * n_joints] = dq_scaled
        single_obs[13 + 2 * n_joints : 13 + 2 * n_joints + self.spec.lower_action_dim] = (
            self.last_lower_action
        )
        return single_obs

    def _build_policy_input(self, single_obs: np.ndarray) -> np.ndarray:
        self.obs_history.append(single_obs.copy())
        obs = np.zeros(self.spec.policy_input_dim, dtype=np.float64)
        for i, hist_obs in enumerate(self.obs_history):
            start = i * self.spec.obs_single_dim
            end = start + self.spec.obs_single_dim
            obs[start:end] = hist_obs
        return obs[None, :].astype(np.float32)

    def _select_policy_session(self) -> tuple[str, onnxruntime.InferenceSession, str, str]:
        if np.linalg.norm(self.navigate_cmd) < 0.05:
            return "balance", self.balance_session, self.balance_input_name, self.balance_output_name
        return "walk", self.walk_session, self.walk_input_name, self.walk_output_name

    def _run_lower_body_policy(self, policy_input: np.ndarray) -> tuple[str, np.ndarray]:
        policy_name, session, input_name, output_name = self._select_policy_session()
        out = session.run([output_name], {input_name: policy_input})[0]
        lower_action = np.asarray(out, dtype=np.float64).reshape(-1)
        if lower_action.shape != (self.spec.lower_action_dim,):
            raise ValueError(
                f"Expected lower-body action shape {(self.spec.lower_action_dim,)}, got {lower_action.shape}"
            )
        return policy_name, lower_action

    def _compose_q_des(
        self,
        *,
        lower_action: np.ndarray,
        upper_body_q_des: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        q_des_lower = lower_action * float(self.config["action_scale"]) + self.default_q_lower
        q_des = np.zeros(len(self.spec.canonical_joint_names), dtype=np.float64)
        q_des[self.spec.lower_body_indices_canonical] = q_des_lower
        q_des[self.spec.upper_body_indices_canonical] = upper_body_q_des

        q_des_clipped = np.clip(
            q_des,
            self.joint_limits["lower"],
            self.joint_limits["upper"],
        )
        num_q_clipped = int(np.count_nonzero(np.abs(q_des_clipped - q_des) > 1e-12))
        return q_des_lower, q_des_clipped, num_q_clipped

    def _compute_tau_from_q_des(
        self,
        q_des: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        kp = np.zeros(len(self.spec.canonical_joint_names), dtype=np.float64)
        kd = np.zeros(len(self.spec.canonical_joint_names), dtype=np.float64)
        kp[self.spec.lower_body_indices_canonical] = self.config["kps"]
        kd[self.spec.lower_body_indices_canonical] = self.config["kds"]
        # Use a moderate fixed upper-body hold controller for the benchmark wrapper.
        kp[self.spec.upper_body_indices_canonical] = 40.0
        kd[self.spec.upper_body_indices_canonical] = 2.0

        tau = kp * (q_des - q) + kd * (0.0 - dq)
        tau_lower = self.actuator_ctrlrange["lower"]
        tau_upper = self.actuator_ctrlrange["upper"]
        tau_clipped = np.clip(tau, tau_lower, tau_upper)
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
        progress = min(self.init_count, self.init_interp_steps) / max(self.init_interp_steps, 1)
        q_des = state.q + (self.default_q_canonical - state.q) * progress
        q_des = np.clip(q_des, self.joint_limits["lower"], self.joint_limits["upper"])
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)
        self.init_count += 1
        return q_des, tau, num_tau_clipped

    def step_once(self, *, do_step: bool = True) -> DecoupledStepResult:
        state = self.plant.get_canonical_state()
        root_quat_wxyz, root_ang_vel = self._get_root_quat_and_ang_vel()

        single_obs = self._build_single_obs(
            q_canonical=state.q,
            dq_canonical=state.dq,
            root_quat_wxyz=root_quat_wxyz,
            root_ang_vel=root_ang_vel,
        )
        policy_input = self._build_policy_input(single_obs)
        policy_name, lower_action_raw = self._run_lower_body_policy(policy_input)
        self.last_lower_action = lower_action_raw.copy()

        q_des_upper = self.upper_body_provider.get_upper_body_q_des(step_index=self.step_idx)
        q_des_upper = _as_vector(q_des_upper, self.spec.upper_body_dim)
        q_des_lower, q_des, num_q_clipped = self._compose_q_des(
            lower_action=lower_action_raw,
            upper_body_q_des=q_des_upper,
        )
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)

        result = DecoupledStepResult(
            obs_dim=self.spec.obs_single_dim,
            policy_input_dim=self.spec.policy_input_dim,
            selected_policy=policy_name,
            navigate_cmd=self.navigate_cmd.copy(),
            base_height_command=float(self.base_height_command),
            torso_rpy_cmd=self.torso_rpy_cmd.copy(),
            lower_action_raw=lower_action_raw.copy(),
            q_des_lower=q_des_lower.copy(),
            q_des_upper=q_des_upper.copy(),
            q_des=q_des.copy(),
            tau=tau.copy(),
            num_q_clipped=num_q_clipped,
            num_tau_clipped=num_tau_clipped,
            step_index=self.step_idx,
        )
        self.step_idx += 1
        return result


class DecoupledAdapterV2(DecoupledAdapter):
    """Semantic-goal version of the decoupled adapter.

    Compared with v1:
    - upper body target is expressed as a 17-dim semantic pose
      `waist(3) + arms/wrists(14)`
    - waypoint timing is explicit via `target_time`
    - `navigate_cmd` / `base_height_command` can also be scheduled as semantic signals
    - `torso_rpy_cmd` is derived from the semantic upper-body target using MuJoCo FK
    """

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        gear_wbc_yaml: str | None = None,
        balance_onnx: str | None = None,
        walk_onnx: str | None = None,
        teleop_yaml: str | None = None,
        control_rate_hz: float = 50.0,
        init_duration_s: float = 3.0,
        use_waist_for_torso_rpy: bool = True,
    ) -> None:
        super().__init__(
            plant,
            gear_wbc_yaml=gear_wbc_yaml,
            balance_onnx=balance_onnx,
            walk_onnx=walk_onnx,
            teleop_yaml=teleop_yaml,
            control_rate_hz=control_rate_hz,
            init_duration_s=init_duration_s,
            upper_body_source="default",
        )

        self.use_waist_for_torso_rpy = bool(use_waist_for_torso_rpy)
        self.default_upper_semantic_pose = self._load_default_upper_semantic_pose(self.teleop_yaml)
        self.current_upper_semantic_pose = self.default_upper_semantic_pose.copy()

        init_state = SemanticWaypointState(
            target_upper_body_pose=self.default_upper_semantic_pose.copy(),
            navigate_cmd=self.navigate_cmd.copy(),
            base_height_command=float(self.base_height_command),
        )
        self.semantic_waypoints = SemanticWaypointInterpolator(init_time=0.0, init_state=init_state)

        mujoco = _require_mujoco()
        self._fk_data = mujoco.MjData(self.plant.model)
        self._torso_body_id = self.plant.model.body("torso_link").id
        self._pelvis_body_id = self.plant.model.body("pelvis").id
        self._canonical_qpos_adrs = np.asarray(self.plant._qpos_adrs, dtype=np.int32)  # internal framework use

    @staticmethod
    def _load_default_upper_semantic_pose(path: str) -> np.ndarray:
        fallback = np.asarray(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.3,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.3,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )
        if not Path(path).exists():
            return fallback
        cfg = _load_yaml(path)
        raw = cfg.get("loco_upper_body_dof_pos")
        if raw is None:
            return fallback
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.shape == (17,):
            return arr.copy()
        if arr.shape == (14,):
            return np.concatenate([np.zeros(3, dtype=np.float64), arr], axis=0)
        return fallback

    def reset_semantic_waypoints(self) -> None:
        init_state = SemanticWaypointState(
            target_upper_body_pose=self.default_upper_semantic_pose.copy(),
            navigate_cmd=self.navigate_cmd.copy(),
            base_height_command=float(self.base_height_command),
        )
        self.semantic_waypoints = SemanticWaypointInterpolator(init_time=0.0, init_state=init_state)
        self.current_upper_semantic_pose = self.default_upper_semantic_pose.copy()
        self._sync_from_semantic_state(self.semantic_waypoints.get_action(self.step_idx * self.control_dt))

    def set_semantic_goal(
        self,
        *,
        target_upper_body_pose: np.ndarray | list[Any] | tuple[Any, ...] | None = None,
        navigate_cmd: np.ndarray | list[Any] | tuple[Any, ...] | None = None,
        base_height_command: float | np.ndarray | list[Any] | None = None,
        target_time: float | list[float],
        interpolation_garbage_collection_time: float | None = None,
    ) -> None:
        goal: dict[str, Any] = {
            "target_time": target_time,
            "interpolation_garbage_collection_time": (
                float(interpolation_garbage_collection_time)
                if interpolation_garbage_collection_time is not None
                else self.step_idx * self.control_dt
            ),
        }
        if target_upper_body_pose is not None:
            goal["target_upper_body_pose"] = target_upper_body_pose
        if navigate_cmd is not None:
            goal["navigate_cmd"] = navigate_cmd
        if base_height_command is not None:
            goal["base_height_command"] = base_height_command

        self.semantic_waypoints.schedule_goal(goal, current_time_s=self.step_idx * self.control_dt)
        self._sync_from_semantic_state(self.semantic_waypoints.get_action(self.step_idx * self.control_dt))

    def _semantic_action_at_current_time(self) -> SemanticWaypointState:
        semantic_time_s = self.step_idx * self.control_dt
        return self.semantic_waypoints.get_action(semantic_time_s)

    def _sync_from_semantic_state(self, semantic: SemanticWaypointState) -> None:
        self.current_upper_semantic_pose = semantic.target_upper_body_pose.copy()
        self.navigate_cmd = semantic.navigate_cmd.copy()
        self.base_height_command = float(semantic.base_height_command)
        self.torso_rpy_cmd = self._compute_torso_rpy_from_upper_semantic_pose(
            self.current_upper_semantic_pose
        )

    def _compute_torso_rpy_from_upper_semantic_pose(
        self,
        upper_semantic_pose: np.ndarray,
    ) -> np.ndarray:
        if not self.use_waist_for_torso_rpy:
            return self.torso_rpy_cmd.copy()

        mujoco = _require_mujoco()
        q_canonical = np.zeros(len(self.spec.canonical_joint_names), dtype=np.float64)
        q_canonical[12:29] = _normalize_upper_body_semantic_pose(upper_semantic_pose)

        self._fk_data.qpos[:] = 0.0
        self._fk_data.qvel[:] = 0.0
        self._fk_data.qpos[2] = 0.793
        self._fk_data.qpos[3:7] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._fk_data.qpos[self._canonical_qpos_adrs] = q_canonical
        mujoco.mj_forward(self.plant.model, self._fk_data)

        torso_rot = np.asarray(self._fk_data.xmat[self._torso_body_id], dtype=np.float64).reshape(3, 3)
        pelvis_rot = np.asarray(self._fk_data.xmat[self._pelvis_body_id], dtype=np.float64).reshape(3, 3)
        pelvis_yaw = np.arctan2(pelvis_rot[1, 0], pelvis_rot[0, 0])
        cy = np.cos(pelvis_yaw)
        sy = np.sin(pelvis_yaw)
        yaw_only_pelvis = np.asarray(
            [
                [cy, -sy, 0.0],
                [sy, cy, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        yaw_removed = yaw_only_pelvis.T @ torso_rot
        return _rotation_matrix_to_rpy_xyz(yaw_removed)

    def step_once(self, *, do_step: bool = True) -> DecoupledStepResult:
        semantic_time_s = self.step_idx * self.control_dt
        semantic = self._semantic_action_at_current_time()
        self._sync_from_semantic_state(semantic)

        state = self.plant.get_canonical_state()
        root_quat_wxyz, root_ang_vel = self._get_root_quat_and_ang_vel()

        single_obs = self._build_single_obs(
            q_canonical=state.q,
            dq_canonical=state.dq,
            root_quat_wxyz=root_quat_wxyz,
            root_ang_vel=root_ang_vel,
        )
        policy_input = self._build_policy_input(single_obs)
        policy_name, lower_action_raw = self._run_lower_body_policy(policy_input)
        self.last_lower_action = lower_action_raw.copy()

        q_des_upper = self.current_upper_semantic_pose[3:].copy()
        q_des_lower, q_des, num_q_clipped = self._compose_q_des(
            lower_action=lower_action_raw,
            upper_body_q_des=q_des_upper,
        )
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)

        result = DecoupledStepResult(
            obs_dim=self.spec.obs_single_dim,
            policy_input_dim=self.spec.policy_input_dim,
            selected_policy=policy_name,
            navigate_cmd=self.navigate_cmd.copy(),
            base_height_command=float(self.base_height_command),
            torso_rpy_cmd=self.torso_rpy_cmd.copy(),
            lower_action_raw=lower_action_raw.copy(),
            q_des_lower=q_des_lower.copy(),
            q_des_upper=q_des_upper.copy(),
            q_des=q_des.copy(),
            tau=tau.copy(),
            num_q_clipped=num_q_clipped,
            num_tau_clipped=num_tau_clipped,
            step_index=self.step_idx,
            adapter_version="v2",
            semantic_time_s=semantic_time_s,
            upper_body_target_full=self.current_upper_semantic_pose.copy(),
        )
        self.step_idx += 1
        return result

"""TWIST adapter built on top of the unified benchmark MuJoCo plant.

Scope in `unisim.md` C.3:
- Reproduce TWIST low-level policy observation path.
- Keep TWIST's 23-action policy output semantics.
- Compose final canonical_29 q_des from:
  - 23 joints from policy action
  - 2 wrist-roll joints from mimic side-channel
  - 4 wrist pitch/yaw joints fixed to default
- Apply fixed-PD torque inside adapter.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..baseline import CANONICAL_29_JOINT_NAMES, FrameworkPaths
from ..mujoco_plant import UnifiedMujocoPlant


def _require_torch():
    try:
        import torch  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Failed to import `torch` for TWIST adapter. "
            "Use an environment that contains PyTorch."
        ) from exc
    return torch


def _ensure_exists(path: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(path)


def _quat_to_euler_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    qw, qx, qy, qz = [float(v) for v in q]

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = np.copysign(np.pi / 2.0, sinp)
    else:
        pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.asarray([roll, pitch, yaw], dtype=np.float64)


@dataclass(frozen=True)
class TwistStaticSpec:
    canonical_joint_names: tuple[str, ...]
    policy_joint_indices_canonical: np.ndarray  # (23,)
    mimic_wrist_roll_indices_canonical: np.ndarray  # (2,)
    fixed_wrist_indices_canonical: np.ndarray  # (4,)
    mimic_wrist_indices: np.ndarray  # (2,), in 33-dim mimic obs
    mimic_policy_indices: np.ndarray  # (31,), in 33-dim mimic obs
    ankle_obs_zero_indices: np.ndarray  # (4,), in 23-dim policy joint order
    default_mimic_obs: np.ndarray  # (33,)
    default_policy_q: np.ndarray  # (23,)
    default_q_canonical: np.ndarray  # (29,)
    kp_canonical: np.ndarray  # (29,)
    kd_canonical: np.ndarray  # (29,)
    tau_limit_canonical: np.ndarray  # (29,)
    action_scale: float
    ang_vel_scale: float
    dof_vel_scale: float
    mimic_dim: int
    mimic_policy_dim: int
    proprio_dim: int
    obs_full_dim: int
    history_len: int
    policy_input_dim: int


TWIST_STATIC_SPEC = TwistStaticSpec(
    canonical_joint_names=CANONICAL_29_JOINT_NAMES,
    policy_joint_indices_canonical=np.asarray(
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
            22,
            23,
            24,
            25,
        ],
        dtype=np.int64,
    ),
    mimic_wrist_roll_indices_canonical=np.asarray([19, 26], dtype=np.int64),
    fixed_wrist_indices_canonical=np.asarray([20, 21, 27, 28], dtype=np.int64),
    mimic_wrist_indices=np.asarray([27, 32], dtype=np.int64),
    mimic_policy_indices=np.asarray([i for i in range(33) if i not in (27, 32)], dtype=np.int64),
    ankle_obs_zero_indices=np.asarray([4, 5, 10, 11], dtype=np.int64),
    default_mimic_obs=np.asarray(
        [
            0.793,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.2,
            0.0,
            0.0,
            0.4,
            -0.2,
            0.0,
            -0.2,
            0.0,
            0.0,
            0.4,
            -0.2,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.2,
            0.0,
            1.2,
            0.0,
            0.0,
            -0.2,
            0.0,
            1.2,
            0.0,
        ],
        dtype=np.float64,
    ),
    default_policy_q=np.asarray(
        [
            -0.2,
            0.0,
            0.0,
            0.4,
            -0.2,
            0.0,
            -0.2,
            0.0,
            0.0,
            0.4,
            -0.2,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.4,
            0.0,
            1.2,
            0.0,
            -0.4,
            0.0,
            1.2,
        ],
        dtype=np.float64,
    ),
    default_q_canonical=np.asarray(
        [
            -0.2,
            0.0,
            0.0,
            0.4,
            -0.2,
            0.0,
            -0.2,
            0.0,
            0.0,
            0.4,
            -0.2,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.4,
            0.0,
            1.2,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.4,
            0.0,
            1.2,
            0.0,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    ),
    kp_canonical=np.asarray(
        [
            100.0,
            100.0,
            100.0,
            150.0,
            40.0,
            40.0,
            100.0,
            100.0,
            100.0,
            150.0,
            40.0,
            40.0,
            150.0,
            150.0,
            150.0,
            40.0,
            40.0,
            40.0,
            40.0,
            20.0,
            20.0,
            20.0,
            40.0,
            40.0,
            40.0,
            40.0,
            20.0,
            20.0,
            20.0,
        ],
        dtype=np.float64,
    ),
    kd_canonical=np.asarray(
        [
            2.0,
            2.0,
            2.0,
            4.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            4.0,
            2.0,
            2.0,
            4.0,
            4.0,
            4.0,
            5.0,
            5.0,
            5.0,
            5.0,
            1.0,
            1.0,
            1.0,
            5.0,
            5.0,
            5.0,
            5.0,
            1.0,
            1.0,
            1.0,
        ],
        dtype=np.float64,
    ),
    tau_limit_canonical=np.asarray(
        [
            88.0,
            139.0,
            88.0,
            139.0,
            50.0,
            50.0,
            88.0,
            139.0,
            88.0,
            139.0,
            50.0,
            50.0,
            88.0,
            50.0,
            50.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
            25.0,
        ],
        dtype=np.float64,
    ),
    action_scale=0.5,
    ang_vel_scale=0.25,
    dof_vel_scale=0.05,
    mimic_dim=33,
    mimic_policy_dim=31,
    proprio_dim=74,
    obs_full_dim=105,
    history_len=10,
    policy_input_dim=1155,
)


class TwistMimicProvider:
    """Pluggable mimic source for TWIST high-level reference input."""

    name = "base"

    def get_mimic_obs(self, *, step_index: int) -> np.ndarray:
        raise NotImplementedError


class DefaultMimicProvider(TwistMimicProvider):
    name = "default"

    def __init__(self, mimic_obs: np.ndarray | None = None) -> None:
        obs = TWIST_STATIC_SPEC.default_mimic_obs if mimic_obs is None else mimic_obs
        self._mimic_obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        if self._mimic_obs.shape != (TWIST_STATIC_SPEC.mimic_dim,):
            raise ValueError(
                f"Expected default mimic shape {(TWIST_STATIC_SPEC.mimic_dim,)}, got {self._mimic_obs.shape}"
            )

    def get_mimic_obs(self, *, step_index: int) -> np.ndarray:
        del step_index
        return self._mimic_obs.copy()


class SequenceMimicProvider(TwistMimicProvider):
    name = "file"

    def __init__(self, mimic_sequence: np.ndarray, *, loop: bool = True) -> None:
        seq = np.asarray(mimic_sequence, dtype=np.float64)
        if seq.ndim != 2 or seq.shape[1] != TWIST_STATIC_SPEC.mimic_dim:
            raise ValueError(
                "Expected mimic sequence shape [T, 33], "
                f"got {seq.shape}"
            )
        self._seq = seq.copy()
        self._loop = bool(loop)

    def get_mimic_obs(self, *, step_index: int) -> np.ndarray:
        if self._loop:
            idx = int(step_index) % int(self._seq.shape[0])
        else:
            idx = min(int(step_index), int(self._seq.shape[0]) - 1)
        return self._seq[idx].copy()


class MutableExternalMimicProvider(TwistMimicProvider):
    name = "external"

    def __init__(self, mimic_obs: np.ndarray | None = None) -> None:
        if mimic_obs is None:
            self._mimic_obs = TWIST_STATIC_SPEC.default_mimic_obs.copy()
        else:
            obs = np.asarray(mimic_obs, dtype=np.float64).reshape(-1)
            if obs.shape != (TWIST_STATIC_SPEC.mimic_dim,):
                raise ValueError(
                    f"Expected mimic shape {(TWIST_STATIC_SPEC.mimic_dim,)}, got {obs.shape}"
                )
            self._mimic_obs = obs.copy()

    def set_mimic_obs(self, mimic_obs: np.ndarray) -> None:
        obs = np.asarray(mimic_obs, dtype=np.float64).reshape(-1)
        if obs.shape != (TWIST_STATIC_SPEC.mimic_dim,):
            raise ValueError(
                f"Expected mimic shape {(TWIST_STATIC_SPEC.mimic_dim,)}, got {obs.shape}"
            )
        self._mimic_obs = obs.copy()

    def get_mimic_obs(self, *, step_index: int) -> np.ndarray:
        del step_index
        return self._mimic_obs.copy()


def load_mimic_sequence_file(path: str) -> np.ndarray:
    """Load a mimic sequence file as [T, 33]."""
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
    if out.ndim != 2 or out.shape[1] != TWIST_STATIC_SPEC.mimic_dim:
        raise ValueError(f"Expected mimic file array shape [T, 33], got {out.shape}")
    return out


@dataclass
class TwistStepResult:
    """Structured debug output for one TWIST control step."""

    obs_dim: int
    policy_input_dim: int
    action_raw: np.ndarray
    action_scaled: np.ndarray
    mimic_wrist_roll: np.ndarray
    q_des: np.ndarray
    tau: np.ndarray
    num_q_clipped: int
    num_tau_clipped: int
    step_index: int


class TwistAdapter:
    """Drive `UnifiedMujocoPlant` with TWIST low-level tracker policy."""

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        policy_jit_path: str | None = None,
        control_rate_hz: float = 50.0,
        init_duration_s: float = 3.0,
        device: str = "cpu",
        mimic_provider: TwistMimicProvider | None = None,
        mimic_source: str = "default",
        mimic_file: str | None = None,
        mimic_loop: bool = True,
    ) -> None:
        self.paths = FrameworkPaths()
        self.plant = plant
        self.spec = TWIST_STATIC_SPEC
        self.policy_jit_path = policy_jit_path or self.paths.twist_tracker_policy_jit
        self.device_str = str(device)

        _ensure_exists(self.policy_jit_path)
        if tuple(self.plant.canonical_joint_names) != tuple(CANONICAL_29_JOINT_NAMES):
            raise ValueError("Plant canonical joints do not match frozen canonical_29.")

        self.mimic_provider = self._build_mimic_provider(
            mimic_provider=mimic_provider,
            mimic_source=mimic_source,
            mimic_file=mimic_file,
            mimic_loop=mimic_loop,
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
        self.last_action = np.zeros(23, dtype=np.float64)

        self.joint_limits = self.plant.get_canonical_joint_limits()
        self.actuator_ctrlrange = self.plant.get_canonical_actuator_ctrlrange()
        self._root_qpos_adr, self._root_qvel_adr = self._find_root_addresses()

        self.obs_history = deque(maxlen=self.spec.history_len)
        for _ in range(self.spec.history_len):
            self.obs_history.append(np.zeros(self.spec.obs_full_dim, dtype=np.float64))

        torch = _require_torch()
        if self.device_str.startswith("cuda") and not torch.cuda.is_available():
            self.device_str = "cpu"
        self._torch_device = torch.device(self.device_str)
        self.policy = torch.jit.load(self.policy_jit_path, map_location=self._torch_device)
        self.policy.eval()

        # Validate model I/O dimensions once at init.
        dummy_obs = torch.zeros(
            1, self.spec.policy_input_dim, dtype=torch.float32, device=self._torch_device
        )
        with torch.no_grad():
            dummy_out = self.policy(dummy_obs)
        out_shape = tuple(int(v) for v in dummy_out.shape)
        if out_shape != (1, 23):
            raise ValueError(f"Expected TWIST policy output shape (1, 23), got {out_shape}")

    def reset_runtime_state(self) -> None:
        """Clear short-horizon policy history after an external plant reset."""
        self.last_action = np.zeros(23, dtype=np.float64)
        self.obs_history.clear()
        for _ in range(self.spec.history_len):
            self.obs_history.append(np.zeros(self.spec.obs_full_dim, dtype=np.float64))

    @staticmethod
    def _build_mimic_provider(
        *,
        mimic_provider: TwistMimicProvider | None,
        mimic_source: str,
        mimic_file: str | None,
        mimic_loop: bool,
    ) -> TwistMimicProvider:
        if mimic_provider is not None:
            sample = np.asarray(mimic_provider.get_mimic_obs(step_index=0), dtype=np.float64).reshape(-1)
            if sample.shape != (TWIST_STATIC_SPEC.mimic_dim,):
                raise ValueError(
                    f"Provided mimic provider must output shape {(TWIST_STATIC_SPEC.mimic_dim,)}, got {sample.shape}"
                )
            return mimic_provider

        if mimic_source == "default":
            return DefaultMimicProvider()
        if mimic_source == "file":
            if mimic_file is None:
                raise ValueError("mimic_file must be provided when mimic_source='file'")
            _ensure_exists(mimic_file)
            seq = load_mimic_sequence_file(mimic_file)
            return SequenceMimicProvider(seq, loop=mimic_loop)
        if mimic_source == "external":
            return MutableExternalMimicProvider()

        raise ValueError(f"Unsupported mimic_source: {mimic_source}")

    def set_external_mimic_obs(self, mimic_obs: np.ndarray) -> None:
        if not isinstance(self.mimic_provider, MutableExternalMimicProvider):
            raise TypeError("Current mimic provider is not mutable/external")
        self.mimic_provider.set_mimic_obs(mimic_obs)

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

    def _extract_mimic_obs_to_policy_and_wrist(self, mimic_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mimic = np.asarray(mimic_obs, dtype=np.float64).reshape(-1)
        if mimic.shape != (self.spec.mimic_dim,):
            raise ValueError(f"Expected mimic_obs shape {(self.spec.mimic_dim,)}, got {mimic.shape}")
        policy_mimic = mimic[self.spec.mimic_policy_indices]
        wrist_roll = mimic[self.spec.mimic_wrist_indices]
        return policy_mimic, wrist_roll

    def _build_obs_proprio(
        self,
        *,
        q_canonical: np.ndarray,
        dq_canonical: np.ndarray,
        root_quat_wxyz: np.ndarray,
        root_ang_vel: np.ndarray,
    ) -> np.ndarray:
        body_q = q_canonical[self.spec.policy_joint_indices_canonical]
        body_dq = dq_canonical[self.spec.policy_joint_indices_canonical]
        obs_body_dq = body_dq.copy()
        obs_body_dq[self.spec.ankle_obs_zero_indices] = 0.0

        rpy = _quat_to_euler_wxyz(root_quat_wxyz)
        obs_proprio = np.concatenate(
            [
                root_ang_vel * self.spec.ang_vel_scale,
                rpy[:2],
                body_q - self.spec.default_policy_q,
                obs_body_dq * self.spec.dof_vel_scale,
                self.last_action,
            ],
            axis=0,
        )
        if obs_proprio.shape != (self.spec.proprio_dim,):
            raise ValueError(
                f"Expected proprio shape {(self.spec.proprio_dim,)}, got {obs_proprio.shape}"
            )
        return obs_proprio

    def _build_policy_input(self, *, policy_mimic_obs: np.ndarray, proprio_obs: np.ndarray) -> np.ndarray:
        obs_full = np.concatenate([policy_mimic_obs, proprio_obs], axis=0)
        if obs_full.shape != (self.spec.obs_full_dim,):
            raise ValueError(
                f"Expected obs_full shape {(self.spec.obs_full_dim,)}, got {obs_full.shape}"
            )

        obs_hist = np.asarray(self.obs_history, dtype=np.float64).reshape(-1)
        policy_input = np.concatenate([obs_full, obs_hist], axis=0)
        if policy_input.shape != (self.spec.policy_input_dim,):
            raise ValueError(
                f"Expected policy_input shape {(self.spec.policy_input_dim,)}, got {policy_input.shape}"
            )

        self.obs_history.append(obs_full.copy())
        return policy_input

    def _run_policy(self, policy_input: np.ndarray) -> np.ndarray:
        torch = _require_torch()
        obs_tensor = torch.from_numpy(policy_input.astype(np.float32)).unsqueeze(0).to(
            self._torch_device
        )
        with torch.no_grad():
            raw_action = self.policy(obs_tensor)
        return np.asarray(raw_action.detach().cpu().numpy(), dtype=np.float64).reshape(-1)

    def _compose_q_des(
        self,
        *,
        action_scaled: np.ndarray,
        mimic_wrist_roll: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        q_action = action_scaled + self.spec.default_policy_q

        q_des = self.spec.default_q_canonical.copy()
        q_des[self.spec.policy_joint_indices_canonical] = q_action
        q_des[self.spec.mimic_wrist_roll_indices_canonical] = np.asarray(
            mimic_wrist_roll, dtype=np.float64
        ).reshape(2)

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
        progress = min(self.init_count, self.init_interp_steps) / max(self.init_interp_steps, 1)
        q_des = state.q + (self.spec.default_q_canonical - state.q) * progress
        q_des = np.clip(q_des, self.joint_limits["lower"], self.joint_limits["upper"])
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)
        self.init_count += 1
        return q_des, tau, num_tau_clipped

    def step_once(self, *, do_step: bool = True) -> TwistStepResult:
        state = self.plant.get_canonical_state()
        root_quat_wxyz, root_ang_vel = self._get_root_quat_and_ang_vel()

        mimic_obs = self.mimic_provider.get_mimic_obs(step_index=self.step_idx)
        policy_mimic, mimic_wrist_roll = self._extract_mimic_obs_to_policy_and_wrist(mimic_obs)
        proprio_obs = self._build_obs_proprio(
            q_canonical=state.q,
            dq_canonical=state.dq,
            root_quat_wxyz=root_quat_wxyz,
            root_ang_vel=root_ang_vel,
        )
        policy_input = self._build_policy_input(
            policy_mimic_obs=policy_mimic,
            proprio_obs=proprio_obs,
        )

        action_raw = self._run_policy(policy_input)
        if action_raw.shape != (23,):
            raise ValueError(f"Expected TWIST action shape (23,), got {action_raw.shape}")
        self.last_action = action_raw.copy()

        action_clipped = np.clip(action_raw, -10.0, 10.0)
        action_scaled = action_clipped * self.spec.action_scale
        q_des, num_q_clipped = self._compose_q_des(
            action_scaled=action_scaled,
            mimic_wrist_roll=mimic_wrist_roll,
        )
        tau, num_tau_clipped = self._apply_q_des_via_substep_pd(q_des, do_step=do_step)

        result = TwistStepResult(
            obs_dim=self.spec.obs_full_dim,
            policy_input_dim=self.spec.policy_input_dim,
            action_raw=action_raw.copy(),
            action_scaled=action_scaled.copy(),
            mimic_wrist_roll=np.asarray(mimic_wrist_roll, dtype=np.float64).copy(),
            q_des=q_des.copy(),
            tau=tau.copy(),
            num_q_clipped=num_q_clipped,
            num_tau_clipped=num_tau_clipped,
            step_index=self.step_idx,
        )
        self.step_idx += 1
        return result

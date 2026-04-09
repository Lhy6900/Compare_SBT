"""Compile BFM tracking ctx.pkl from UnifiedTrajectory."""

from __future__ import annotations

import json
import importlib
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml

from .baseline import CANONICAL_29_JOINT_NAMES, FrameworkPaths
from .unified_trajectory import UnifiedTrajectory


def _ensure_bfm_zero_import_path(paths: FrameworkPaths) -> None:
    root = str(Path(paths.bfm_zero_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)


def _load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict YAML at {path}, got {type(data)}")
    return data


def _load_default_dof_pos(paths: FrameworkPaths) -> np.ndarray:
    cfg = _load_yaml(paths.bfm_zero_g1_29dof_yaml)
    robot_cfg = cfg["robot"]
    init_state = robot_cfg["init_state"]
    raw = init_state["default_joint_angles"]
    out = np.zeros(len(CANONICAL_29_JOINT_NAMES), dtype=np.float32)
    for i, name in enumerate(CANONICAL_29_JOINT_NAMES):
        out[i] = float(raw.get(name, 0.0))
    return out


def _normalize_quat_wxyz_np(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64)
    if qq.ndim == 1:
        qq = qq[None, :]
    norm = np.linalg.norm(qq, axis=-1, keepdims=True)
    norm = np.clip(norm, 1e-12, None)
    return qq / norm


def _quat_conjugate_wxyz_np(q: np.ndarray) -> np.ndarray:
    qq = np.asarray(q, dtype=np.float64)
    out = qq.copy()
    out[..., 1:] *= -1.0
    return out


def _quat_mul_wxyz_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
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


def _quat_rotate_wxyz_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qq = _normalize_quat_wxyz_np(q)
    vv = np.asarray(v, dtype=np.float64)
    if vv.ndim == 1:
        vv = vv[None, :]
    qw = qq[..., 0]
    q_vec = qq[..., 1:]
    a = vv * (2.0 * qw * qw - 1.0)[..., None]
    b = np.cross(q_vec, vv) * (2.0 * qw)[..., None]
    dot = np.sum(q_vec * vv, axis=-1, keepdims=True)
    c = q_vec * (2.0 * dot)
    return a + b + c


def _quat_to_exp_map_wxyz_np(q: np.ndarray) -> np.ndarray:
    qq = _normalize_quat_wxyz_np(q)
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


def _finite_difference_np(arr: np.ndarray, dt: float) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    out = np.zeros_like(x)
    if x.shape[0] <= 1:
        return out
    out[:-1] = (x[1:] - x[:-1]) / float(dt)
    out[-1] = out[-2]
    return out


def _angular_velocity_from_quat_sequence_wxyz_np(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    q = _normalize_quat_wxyz_np(quat_wxyz)
    out = np.zeros((q.shape[0], 3), dtype=np.float64)
    if q.shape[0] <= 1:
        return out
    dq = _quat_mul_wxyz_np(q[1:], _quat_conjugate_wxyz_np(q[:-1]))
    out[:-1] = _quat_to_exp_map_wxyz_np(dq) / float(dt)
    out[-1] = out[-2]
    return out


def _load_bfm_body_layout(paths: FrameworkPaths) -> tuple[list[str], dict[str, dict[str, object]]]:
    cfg = _load_yaml(paths.bfm_zero_g1_29dof_yaml)
    robot_cfg = cfg["robot"]
    raw = robot_cfg["body_names"]
    if not isinstance(raw, list):
        raise TypeError(f"Expected robot.body_names list, got {type(raw)}")
    body_names = [str(x) for x in raw]

    extend_cfg_raw = robot_cfg.get("motion", {}).get("extend_config")
    if extend_cfg_raw is None:
        extend_cfg_raw = robot_cfg.get("extend_config", [])
    extend_map: dict[str, dict[str, object]] = {}
    if not isinstance(extend_cfg_raw, list):
        raise TypeError(f"Expected extend_config list, got {type(extend_cfg_raw)}")
    for item in extend_cfg_raw:
        joint_name = str(item["joint_name"])
        body_names.append(joint_name)
        extend_map[joint_name] = {
            "parent_name": str(item["parent_name"]),
            "pos": np.asarray(item["pos"], dtype=np.float64),
            "rot_wxyz": np.asarray(item["rot"], dtype=np.float64),
        }
    return body_names, extend_map


def _load_bfm_zero_model_from_checkpoint_dir(checkpoint_dir: str | Path, *, device: str = "cpu"):
    """Load the BFM-Zero model without importing the full agent registry.

    `humanoidverse.agents.load_utils` eagerly imports several agent modules.
    For compare_SBT benchmarking we only need the model class, so we load the
    model directly from `checkpoint/model/config.json` to avoid unrelated
    dependencies from the broader training stack.
    """
    checkpoint_dir = Path(checkpoint_dir)
    model_dir = checkpoint_dir / "model"
    with (model_dir / "config.json").open("r", encoding="utf-8") as f:
        model_cfg = json.load(f)

    model_name = str(model_cfg["name"])
    model_import_map = {
        "FBModel": ("humanoidverse.agents.fb.model", "FBModel"),
        "FBcprModel": ("humanoidverse.agents.fb_cpr.model", "FBcprModel"),
        "FBcprAuxModel": ("humanoidverse.agents.fb_cpr_aux.model", "FBcprAuxModel"),
        "FBcprAuxActLoRAModel": (
            "humanoidverse.agents.fb_cpr_aux_actlora.model",
            "FBcprAuxActLoRAModel",
        ),
    }
    if model_name not in model_import_map:
        raise ValueError(
            f"Unknown BFM-Zero model name '{model_name}'. "
            f"Available: {sorted(model_import_map)}"
        )

    module_name, class_name = model_import_map[model_name]
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    return model_class.load(str(model_dir), device=device)


def _build_backward_observation(
    motion_state: dict[str, torch.Tensor],
    *,
    default_dof_pos: torch.Tensor,
    root_height_obs: bool,
) -> dict[str, torch.Tensor]:
    from humanoidverse.envs.legged_robot_motions.legged_robot_motions import (
        compute_humanoid_observations_max,
    )
    from humanoidverse.utils.torch_utils import quat_rotate_inverse

    ref_body_pos = motion_state["rg_pos_t"]
    ref_body_rots = motion_state["rg_rot_t"]
    ref_body_vels = motion_state["body_vel_t"]
    ref_body_angular_vels = motion_state["body_ang_vel_t"]
    ref_dof_pos = motion_state["dof_pos"] - default_dof_pos.unsqueeze(0)
    ref_dof_vel = motion_state["dof_vel"]

    obs_dict = compute_humanoid_observations_max(
        ref_body_pos,
        ref_body_rots,
        ref_body_vels,
        ref_body_angular_vels,
        local_root_obs=True,
        root_height_obs=root_height_obs,
    )
    privileged_state = torch.cat([v for v in obs_dict.values()], dim=-1)

    base_quat = ref_body_rots[:, 0]
    ref_ang_vel = ref_body_angular_vels[:, 0]
    gravity_vec = torch.tensor(
        [0.0, 0.0, -1.0],
        dtype=ref_body_pos.dtype,
        device=ref_body_pos.device,
    ).repeat(ref_body_pos.shape[0], 1)
    projected_gravity = quat_rotate_inverse(base_quat, gravity_vec, w_last=True)
    state = torch.cat(
        [
            ref_dof_pos,
            ref_dof_vel,
            projected_gravity,
            ref_ang_vel,
        ],
        dim=-1,
    )
    return {
        "state": state,
        "privileged_state": privileged_state,
    }


class UnifiedTrajectoryMotionLib:
    """Minimal motion-lib shim that exposes one UnifiedTrajectory clip."""

    def __init__(
        self,
        trajectory: UnifiedTrajectory,
        *,
        device: str,
        expected_body_names: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.trajectory = trajectory
        self.device = torch.device(device)
        dt = 1.0 / float(trajectory.fps)

        source_body_names = list(trajectory.body_names)
        pos_map = {
            name: np.asarray(trajectory.body_pos_w[:, idx], dtype=np.float64)
            for idx, name in enumerate(source_body_names)
        }
        quat_map = {
            name: np.asarray(trajectory.body_quat_wxyz[:, idx], dtype=np.float64)
            for idx, name in enumerate(source_body_names)
        }
        lin_vel_map = {
            name: np.asarray(trajectory.body_lin_vel_w[:, idx], dtype=np.float64)
            for idx, name in enumerate(source_body_names)
        }
        ang_vel_map = {
            name: np.asarray(trajectory.body_ang_vel_w[:, idx], dtype=np.float64)
            for idx, name in enumerate(source_body_names)
        }

        if expected_body_names is not None:
            paths = FrameworkPaths()
            _, extend_map = _load_bfm_body_layout(paths)
            for name in expected_body_names:
                if name in pos_map:
                    continue
                if name not in extend_map:
                    raise ValueError(
                        "UnifiedTrajectory is missing body names required by BFM env: "
                        f"{name}"
                    )
                cfg = extend_map[name]
                parent_name = str(cfg["parent_name"])
                if parent_name not in pos_map:
                    raise ValueError(
                        f"Cannot synthesize extend body '{name}' because parent '{parent_name}' is missing"
                    )
                offset_pos = np.asarray(cfg["pos"], dtype=np.float64)
                offset_rot_wxyz = np.asarray(cfg["rot_wxyz"], dtype=np.float64)

                parent_pos = pos_map[parent_name]
                parent_quat = quat_map[parent_name]
                child_pos = parent_pos + _quat_rotate_wxyz_np(
                    parent_quat,
                    np.broadcast_to(offset_pos, parent_pos.shape),
                )
                child_quat = _quat_mul_wxyz_np(parent_quat, offset_rot_wxyz[None, :])
                child_lin_vel = _finite_difference_np(child_pos, dt)
                child_ang_vel = _angular_velocity_from_quat_sequence_wxyz_np(child_quat, dt)

                pos_map[name] = child_pos
                quat_map[name] = child_quat
                lin_vel_map[name] = child_lin_vel
                ang_vel_map[name] = child_ang_vel

        ordered_body_names = list(expected_body_names or source_body_names)

        self._motion_lengths = torch.tensor(
            [(trajectory.num_frames - 1) / float(trajectory.fps)],
            device=self.device,
            dtype=torch.float32,
        )
        self._motion_num_frames = torch.tensor(
            [trajectory.num_frames],
            device=self.device,
            dtype=torch.long,
        )
        self._motion_dt = torch.tensor(
            [1.0 / float(trajectory.fps)],
            device=self.device,
            dtype=torch.float32,
        )

        self._body_pos = torch.as_tensor(
            np.stack([pos_map[name] for name in ordered_body_names], axis=1).astype(np.float32),
            device=self.device,
        )
        self._body_quat_xyzw = torch.as_tensor(
            np.stack([quat_map[name] for name in ordered_body_names], axis=1)[:, :, [1, 2, 3, 0]].astype(np.float32),
            device=self.device,
        )
        self._body_lin_vel = torch.as_tensor(
            np.stack([lin_vel_map[name] for name in ordered_body_names], axis=1).astype(np.float32),
            device=self.device,
        )
        self._body_ang_vel = torch.as_tensor(
            np.stack([ang_vel_map[name] for name in ordered_body_names], axis=1).astype(np.float32),
            device=self.device,
        )
        self._joint_pos = torch.as_tensor(
            np.asarray(trajectory.joint_pos_canonical, dtype=np.float32),
            device=self.device,
        )
        self._joint_vel = torch.as_tensor(
            np.asarray(trajectory.joint_vel_canonical, dtype=np.float32),
            device=self.device,
        )

    def get_motion_state(
        self,
        motion_ids: torch.Tensor | int,
        motion_times: torch.Tensor,
        offset: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del motion_ids
        from humanoidverse.utils.torch_utils import slerp

        time = torch.as_tensor(motion_times, device=self.device, dtype=torch.float32).reshape(-1)
        motion_len = self._motion_lengths[0]
        num_frames = self._motion_num_frames[0]
        dt = self._motion_dt[0]

        phase = torch.clip(time / motion_len, 0.0, 1.0)
        time = time.clone()
        time[time < 0] = 0.0

        frame_idx0 = (phase * (num_frames - 1)).long()
        frame_idx1 = torch.minimum(frame_idx0 + 1, num_frames - 1)
        blend = torch.clip((time - frame_idx0 * dt) / dt, 0.0, 1.0)
        blend_exp = blend[:, None, None]

        pos0 = self._body_pos[frame_idx0]
        pos1 = self._body_pos[frame_idx1]
        quat0 = self._body_quat_xyzw[frame_idx0]
        quat1 = self._body_quat_xyzw[frame_idx1]
        lin_vel0 = self._body_lin_vel[frame_idx0]
        lin_vel1 = self._body_lin_vel[frame_idx1]
        ang_vel0 = self._body_ang_vel[frame_idx0]
        ang_vel1 = self._body_ang_vel[frame_idx1]
        joint_pos0 = self._joint_pos[frame_idx0]
        joint_pos1 = self._joint_pos[frame_idx1]
        joint_vel0 = self._joint_vel[frame_idx0]
        joint_vel1 = self._joint_vel[frame_idx1]

        rg_pos_t = (1.0 - blend_exp) * pos0 + blend_exp * pos1
        if offset is not None:
            rg_pos_t = rg_pos_t + torch.as_tensor(offset, device=self.device, dtype=torch.float32)[:, None, :]

        rg_rot_t = slerp(quat0, quat1, blend_exp)
        body_vel_t = (1.0 - blend_exp) * lin_vel0 + blend_exp * lin_vel1
        body_ang_vel_t = (1.0 - blend_exp) * ang_vel0 + blend_exp * ang_vel1
        dof_pos = (1.0 - blend[:, None]) * joint_pos0 + blend[:, None] * joint_pos1
        dof_vel = (1.0 - blend[:, None]) * joint_vel0 + blend[:, None] * joint_vel1

        return {
            "dof_pos": dof_pos.clone(),
            "dof_vel": dof_vel.clone(),
            "rg_pos_t": rg_pos_t.clone(),
            "rg_rot_t": rg_rot_t.clone(),
            "body_vel_t": body_vel_t.clone(),
            "body_ang_vel_t": body_ang_vel_t.clone(),
        }


def compile_bfm_tracking_ctx_from_unified_trajectory(
    trajectory: UnifiedTrajectory,
    *,
    model_folder: str | Path,
    device: str = "cpu",
) -> np.ndarray:
    """Compile `[T, 256]` tracking ctx from one UnifiedTrajectory clip."""
    trajectory.validate()
    paths = FrameworkPaths()
    _ensure_bfm_zero_import_path(paths)

    model_root = Path(model_folder)
    with (model_root / "config.json").open("r", encoding="utf-8") as f:
        train_config = json.load(f)

    expected_body_names, _ = _load_bfm_body_layout(paths)
    motion_lib = UnifiedTrajectoryMotionLib(
        trajectory,
        device=device,
        expected_body_names=expected_body_names,
    )
    default_dof_pos = torch.as_tensor(_load_default_dof_pos(paths), device=device, dtype=torch.float32)
    sample_dt = 1.0 / 50.0
    motion_times = torch.arange(
        int(np.ceil(float(motion_lib._motion_lengths[0].item()) / sample_dt)),
        device=device,
        dtype=torch.float32,
    ) * sample_dt
    motion_state = motion_lib.get_motion_state(0, motion_times)

    model = _load_bfm_zero_model_from_checkpoint_dir(model_root / "checkpoint", device=device)
    model.to(device)
    model.eval()

    obs = _build_backward_observation(
        motion_state,
        default_dof_pos=default_dof_pos,
        root_height_obs=bool(train_config["env"].get("root_height_obs", False)),
    )
    obs = {key: value[1:] for key, value in obs.items()}

    num_steps = next(iter(obs.values())).shape[0]
    if int(num_steps) <= 0:
        raise ValueError(
            "UnifiedTrajectory is too short to compile tracking ctx after dropping the first frame"
        )

    with torch.no_grad():
        z = model.backward_map(obs)
        for step in range(z.shape[0]):
            end_idx = min(step + 1, z.shape[0])
            z[step] = z[step:end_idx].mean(dim=0)
        ctx = model.project_z(z)

    return np.asarray(ctx.detach().cpu().numpy(), dtype=np.float32)


def save_bfm_tracking_ctx_from_unified_trajectory(
    trajectory: UnifiedTrajectory,
    output_path: str | Path,
    *,
    model_folder: str | Path,
    device: str = "cpu",
) -> np.ndarray:
    ctx = compile_bfm_tracking_ctx_from_unified_trajectory(
        trajectory,
        model_folder=model_folder,
        device=device,
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(ctx, out_path)
    return ctx

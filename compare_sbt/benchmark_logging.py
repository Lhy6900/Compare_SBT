"""Step logging utilities for the unified tracking benchmark."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from .mujoco_plant import UnifiedMujocoPlant


TRACKING_BENCHMARK_LOG_SCHEMA_VERSION = "tracking_benchmark_log.v3"
TRACKING_BENCHMARK_LOG_SCHEMA_VERSIONS = {
    "tracking_benchmark_log.v1",
    "tracking_benchmark_log.v2",
    TRACKING_BENCHMARK_LOG_SCHEMA_VERSION,
}


def _as_float_array(x: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def _as_int_array(x: np.ndarray | list[int]) -> np.ndarray:
    return np.asarray(x, dtype=np.int64)


def _as_bool_array(x: np.ndarray | list[bool]) -> np.ndarray:
    return np.asarray(x, dtype=bool)


def _as_str_tuple(x: tuple[str, ...] | list[str] | np.ndarray) -> tuple[str, ...]:
    arr = np.asarray(x, dtype=np.str_)
    if arr.ndim != 1:
        raise ValueError(f"Expected rank-1 string array, got shape {arr.shape}")
    return tuple(str(v) for v in arr.tolist())


@dataclass(frozen=True)
class TrackingBenchmarkLog:
    policy_name: str
    motion_name: str
    xml_source: str
    passive_source: str
    unified_trajectory_file: str
    control_dt: float
    sim_dt: float
    init_steps: int
    step_index: np.ndarray
    time_s: np.ndarray
    q_meas_canonical: np.ndarray
    q_des_canonical: np.ndarray
    body_names: tuple[str, ...]
    body_pos_w: np.ndarray
    body_lin_vel_w: np.ndarray
    foot_body_names: tuple[str, ...]
    foot_contact_flags: np.ndarray
    schema_version: str = TRACKING_BENCHMARK_LOG_SCHEMA_VERSION
    tau: np.ndarray | None = None
    num_q_clipped: np.ndarray | None = None
    num_tau_clipped: np.ndarray | None = None
    root_lin_vel_w: np.ndarray | None = None
    root_ang_vel_w: np.ndarray | None = None
    reset_on_failure: bool = False
    failure_root_z_threshold_m: float | None = None
    failure_streak_steps: int | None = None
    failure_event_step_index: np.ndarray | None = None
    failure_event_time_s: np.ndarray | None = None
    failure_event_root_z_gap_m: np.ndarray | None = None

    @property
    def num_steps(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def num_bodies(self) -> int:
        return int(len(self.body_names))

    @property
    def num_feet(self) -> int:
        return int(len(self.foot_body_names))

    @property
    def num_failure_events(self) -> int:
        if self.failure_event_time_s is None:
            return 0
        return int(np.asarray(self.failure_event_time_s).shape[0])

    def validate(self) -> None:
        if self.schema_version not in TRACKING_BENCHMARK_LOG_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported schema_version '{self.schema_version}', "
                f"expected one of {sorted(TRACKING_BENCHMARK_LOG_SCHEMA_VERSIONS)}"
            )

        n = self.num_steps
        b = self.num_bodies
        f = self.num_feet

        _check_shape(_as_int_array(self.step_index), (n,), "step_index")
        _check_shape(_as_float_array(self.time_s), (n,), "time_s")
        _check_shape(_as_float_array(self.q_meas_canonical), (n, 29), "q_meas_canonical")
        _check_shape(_as_float_array(self.q_des_canonical), (n, 29), "q_des_canonical")
        _check_shape(_as_float_array(self.body_pos_w), (n, b, 3), "body_pos_w")
        _check_shape(_as_float_array(self.body_lin_vel_w), (n, b, 3), "body_lin_vel_w")
        _check_shape(_as_bool_array(self.foot_contact_flags), (n, f), "foot_contact_flags")

        if self.tau is not None:
            _check_shape(_as_float_array(self.tau), (n, 29), "tau")
        if self.num_q_clipped is not None:
            _check_shape(_as_int_array(self.num_q_clipped), (n,), "num_q_clipped")
        if self.num_tau_clipped is not None:
            _check_shape(_as_int_array(self.num_tau_clipped), (n,), "num_tau_clipped")
        if self.root_lin_vel_w is not None:
            _check_shape(_as_float_array(self.root_lin_vel_w), (n, 3), "root_lin_vel_w")
        if self.root_ang_vel_w is not None:
            _check_shape(_as_float_array(self.root_ang_vel_w), (n, 3), "root_ang_vel_w")
        if self.failure_event_step_index is not None:
            _check_shape(
                _as_int_array(self.failure_event_step_index),
                (self.num_failure_events,),
                "failure_event_step_index",
            )
        if self.failure_event_time_s is not None:
            _check_shape(
                _as_float_array(self.failure_event_time_s),
                (self.num_failure_events,),
                "failure_event_time_s",
            )
        if self.failure_event_root_z_gap_m is not None:
            _check_shape(
                _as_float_array(self.failure_event_root_z_gap_m),
                (self.num_failure_events,),
                "failure_event_root_z_gap_m",
            )

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        self.validate()

        metadata = {
            "schema_version": self.schema_version,
            "policy_name": self.policy_name,
            "motion_name": self.motion_name,
            "xml_source": self.xml_source,
            "passive_source": self.passive_source,
            "unified_trajectory_file": self.unified_trajectory_file,
            "control_dt": float(self.control_dt),
            "sim_dt": float(self.sim_dt),
            "init_steps": int(self.init_steps),
            "reset_on_failure": bool(self.reset_on_failure),
            "failure_root_z_threshold_m": (
                None
                if self.failure_root_z_threshold_m is None
                else float(self.failure_root_z_threshold_m)
            ),
            "failure_streak_steps": (
                None if self.failure_streak_steps is None else int(self.failure_streak_steps)
            ),
        }

        out: dict[str, np.ndarray] = {
            "metadata_json": np.asarray(json.dumps(metadata), dtype=np.str_),
            "step_index": _as_int_array(self.step_index),
            "time_s": _as_float_array(self.time_s),
            "q_meas_canonical": _as_float_array(self.q_meas_canonical),
            "q_des_canonical": _as_float_array(self.q_des_canonical),
            "body_names": np.asarray(self.body_names, dtype=np.str_),
            "body_pos_w": _as_float_array(self.body_pos_w),
            "body_lin_vel_w": _as_float_array(self.body_lin_vel_w),
            "foot_body_names": np.asarray(self.foot_body_names, dtype=np.str_),
            "foot_contact_flags": _as_bool_array(self.foot_contact_flags),
        }

        if self.tau is not None:
            out["tau"] = _as_float_array(self.tau)
        if self.num_q_clipped is not None:
            out["num_q_clipped"] = _as_int_array(self.num_q_clipped)
        if self.num_tau_clipped is not None:
            out["num_tau_clipped"] = _as_int_array(self.num_tau_clipped)
        if self.root_lin_vel_w is not None:
            out["root_lin_vel_w"] = _as_float_array(self.root_lin_vel_w)
        if self.root_ang_vel_w is not None:
            out["root_ang_vel_w"] = _as_float_array(self.root_ang_vel_w)
        if self.failure_event_step_index is not None:
            out["failure_event_step_index"] = _as_int_array(self.failure_event_step_index)
        if self.failure_event_time_s is not None:
            out["failure_event_time_s"] = _as_float_array(self.failure_event_time_s)
        if self.failure_event_root_z_gap_m is not None:
            out["failure_event_root_z_gap_m"] = _as_float_array(self.failure_event_root_z_gap_m)

        return out

    def save_npz(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **self.to_npz_dict())

    @classmethod
    def load_npz(cls, path: str | Path) -> "TrackingBenchmarkLog":
        with np.load(Path(path), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            return cls(
                schema_version=str(metadata["schema_version"]),
                policy_name=str(metadata["policy_name"]),
                motion_name=str(metadata["motion_name"]),
                xml_source=str(metadata["xml_source"]),
                passive_source=str(metadata["passive_source"]),
                unified_trajectory_file=str(metadata["unified_trajectory_file"]),
                control_dt=float(metadata["control_dt"]),
                sim_dt=float(metadata["sim_dt"]),
                init_steps=int(metadata["init_steps"]),
                step_index=np.asarray(data["step_index"], dtype=np.int64),
                time_s=np.asarray(data["time_s"], dtype=np.float64),
                q_meas_canonical=np.asarray(data["q_meas_canonical"], dtype=np.float64),
                q_des_canonical=np.asarray(data["q_des_canonical"], dtype=np.float64),
                body_names=_as_str_tuple(data["body_names"]),
                body_pos_w=np.asarray(data["body_pos_w"], dtype=np.float64),
                body_lin_vel_w=np.asarray(data["body_lin_vel_w"], dtype=np.float64),
                foot_body_names=_as_str_tuple(data["foot_body_names"]),
                foot_contact_flags=np.asarray(data["foot_contact_flags"], dtype=bool),
                tau=np.asarray(data["tau"], dtype=np.float64) if "tau" in data else None,
                num_q_clipped=(
                    np.asarray(data["num_q_clipped"], dtype=np.int64)
                    if "num_q_clipped" in data
                    else None
                ),
                num_tau_clipped=(
                    np.asarray(data["num_tau_clipped"], dtype=np.int64)
                    if "num_tau_clipped" in data
                    else None
                ),
                root_lin_vel_w=(
                    np.asarray(data["root_lin_vel_w"], dtype=np.float64)
                    if "root_lin_vel_w" in data
                    else None
                ),
                root_ang_vel_w=(
                    np.asarray(data["root_ang_vel_w"], dtype=np.float64)
                    if "root_ang_vel_w" in data
                    else None
                ),
                reset_on_failure=bool(metadata.get("reset_on_failure", False)),
                failure_root_z_threshold_m=(
                    float(metadata["failure_root_z_threshold_m"])
                    if metadata.get("failure_root_z_threshold_m") is not None
                    else None
                ),
                failure_streak_steps=(
                    int(metadata["failure_streak_steps"])
                    if metadata.get("failure_streak_steps") is not None
                    else None
                ),
                failure_event_step_index=(
                    np.asarray(data["failure_event_step_index"], dtype=np.int64)
                    if "failure_event_step_index" in data
                    else None
                ),
                failure_event_time_s=(
                    np.asarray(data["failure_event_time_s"], dtype=np.float64)
                    if "failure_event_time_s" in data
                    else None
                ),
                failure_event_root_z_gap_m=(
                    np.asarray(data["failure_event_root_z_gap_m"], dtype=np.float64)
                    if "failure_event_root_z_gap_m" in data
                    else None
                ),
            )


class TrackingBenchmarkRecorder:
    """Collect per-step benchmark data and build a serializable log."""

    def __init__(
        self,
        plant: UnifiedMujocoPlant,
        *,
        body_names: tuple[str, ...] | list[str],
        foot_body_names: tuple[str, ...] | list[str],
    ) -> None:
        self.plant = plant
        self.body_names = tuple(str(name) for name in body_names)
        self.foot_body_names = tuple(str(name) for name in foot_body_names)
        self._root_qvel_adr = _find_root_qvel_adr(self.plant)

        self._step_index: list[int] = []
        self._time_s: list[float] = []
        self._q_meas: list[np.ndarray] = []
        self._q_des: list[np.ndarray] = []
        self._body_pos: list[np.ndarray] = []
        self._body_lin_vel: list[np.ndarray] = []
        self._root_lin_vel: list[np.ndarray] = []
        self._root_ang_vel: list[np.ndarray] = []
        self._foot_contact_flags: list[np.ndarray] = []
        self._tau: list[np.ndarray] = []
        self._num_q_clipped: list[int] = []
        self._num_tau_clipped: list[int] = []
        self._failure_event_step_index: list[int] = []
        self._failure_event_time_s: list[float] = []
        self._failure_event_root_z_gap_m: list[float] = []

    def append(self, *, time_s: float, step_result: Any) -> None:
        state = self.plant.get_canonical_state()
        body_pos_w = self.plant.get_body_world_positions(self.body_names)
        body_lin_vel_w = self.plant.get_body_world_linear_velocities(self.body_names)
        qvel = self.plant.data.qvel
        root_lin_vel_w = np.asarray(
            qvel[self._root_qvel_adr : self._root_qvel_adr + 3],
            dtype=np.float64,
        )
        root_ang_vel_w = np.asarray(
            qvel[self._root_qvel_adr + 3 : self._root_qvel_adr + 6],
            dtype=np.float64,
        )
        foot_contact_flags = self.plant.get_body_ground_contact_flags(self.foot_body_names)

        self._step_index.append(int(step_result.step_index))
        self._time_s.append(float(time_s))
        self._q_meas.append(np.asarray(state.q, dtype=np.float64).copy())
        self._q_des.append(np.asarray(step_result.q_des, dtype=np.float64).copy())
        self._body_pos.append(body_pos_w.copy())
        self._body_lin_vel.append(body_lin_vel_w.copy())
        self._root_lin_vel.append(root_lin_vel_w.copy())
        self._root_ang_vel.append(root_ang_vel_w.copy())
        self._foot_contact_flags.append(np.asarray(foot_contact_flags, dtype=bool).copy())
        self._tau.append(np.asarray(step_result.tau, dtype=np.float64).copy())
        self._num_q_clipped.append(int(step_result.num_q_clipped))
        self._num_tau_clipped.append(int(step_result.num_tau_clipped))

    def record_failure_event(
        self,
        *,
        step_index: int,
        time_s: float,
        root_z_gap_m: float,
    ) -> None:
        self._failure_event_step_index.append(int(step_index))
        self._failure_event_time_s.append(float(time_s))
        self._failure_event_root_z_gap_m.append(float(root_z_gap_m))

    def build_log(
        self,
        *,
        policy_name: str,
        motion_name: str,
        xml_source: str,
        passive_source: str,
        unified_trajectory_file: str,
        control_dt: float,
        sim_dt: float,
        init_steps: int,
        reset_on_failure: bool = False,
        failure_root_z_threshold_m: float | None = None,
        failure_streak_steps: int | None = None,
    ) -> TrackingBenchmarkLog:
        if len(self._time_s) == 0:
            raise ValueError("No benchmark steps were recorded.")

        return TrackingBenchmarkLog(
            policy_name=str(policy_name),
            motion_name=str(motion_name),
            xml_source=str(xml_source),
            passive_source=str(passive_source),
            unified_trajectory_file=str(unified_trajectory_file),
            control_dt=float(control_dt),
            sim_dt=float(sim_dt),
            init_steps=int(init_steps),
            step_index=np.asarray(self._step_index, dtype=np.int64),
            time_s=np.asarray(self._time_s, dtype=np.float64),
            q_meas_canonical=np.stack(self._q_meas, axis=0).astype(np.float64),
            q_des_canonical=np.stack(self._q_des, axis=0).astype(np.float64),
            body_names=self.body_names,
            body_pos_w=np.stack(self._body_pos, axis=0).astype(np.float64),
            body_lin_vel_w=np.stack(self._body_lin_vel, axis=0).astype(np.float64),
            root_lin_vel_w=np.stack(self._root_lin_vel, axis=0).astype(np.float64),
            root_ang_vel_w=np.stack(self._root_ang_vel, axis=0).astype(np.float64),
            foot_body_names=self.foot_body_names,
            foot_contact_flags=np.stack(self._foot_contact_flags, axis=0).astype(bool),
            tau=np.stack(self._tau, axis=0).astype(np.float64),
            num_q_clipped=np.asarray(self._num_q_clipped, dtype=np.int64),
            num_tau_clipped=np.asarray(self._num_tau_clipped, dtype=np.int64),
            reset_on_failure=bool(reset_on_failure),
            failure_root_z_threshold_m=(
                None
                if failure_root_z_threshold_m is None
                else float(failure_root_z_threshold_m)
            ),
            failure_streak_steps=(
                None if failure_streak_steps is None else int(failure_streak_steps)
            ),
            failure_event_step_index=np.asarray(self._failure_event_step_index, dtype=np.int64),
            failure_event_time_s=np.asarray(self._failure_event_time_s, dtype=np.float64),
            failure_event_root_z_gap_m=np.asarray(
                self._failure_event_root_z_gap_m,
                dtype=np.float64,
            ),
        )


def _check_shape(arr: np.ndarray, expected: tuple[int, ...], name: str) -> None:
    got = tuple(np.asarray(arr).shape)
    if got != expected:
        raise ValueError(f"{name} shape mismatch: expected {expected}, got {got}")


def _find_root_qvel_adr(plant: UnifiedMujocoPlant) -> int:
    joint_names = [plant.model.joint(i).name for i in range(plant.model.njnt)]
    for candidate in ("floating_base_joint", "pelvis_root"):
        if candidate in joint_names:
            j_id = joint_names.index(candidate)
            return int(plant.model.jnt_dofadr[j_id])
    return 0

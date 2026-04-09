"""Unified MuJoCo plant for the benchmark.

Design goals:
- Expose state in the frozen `canonical_29` joint DoF order.
- Accept torque commands by joint name (canonical order) and apply them to the
  MuJoCo actuators by name.
- Provide a helper for PD-wrapped q_des (command schema: q_des only).

Notes:
- We do *not* assume "actuator order == joint DoF order" even if it happens to
  be true for the current `g1_29dof.xml`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline import BENCHMARK_SIM_DT, CANONICAL_29_JOINT_NAMES, FrameworkPaths


def _require_mujoco():
    try:
        import mujoco  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Failed to import `mujoco`. In this workspace, use the venv that has it:\n"
            "  /home/ubuntu/unitracker/bfm/BFM-Zero/.venv/bin/python ...\n"
        ) from exc
    return mujoco


@dataclass
class CanonicalState:
    # Root pose/vel are optional; for now we focus on joints.
    q: np.ndarray  # (29,)
    dq: np.ndarray  # (29,)


class UnifiedMujocoPlant:
    """Loads the benchmark XML and exposes canonical joint state + torque control."""

    def __init__(
        self,
        xml_path: str | None = None,
        *,
        canonical_joint_names: tuple[str, ...] = CANONICAL_29_JOINT_NAMES,
        sim_timestep: float = BENCHMARK_SIM_DT,
    ) -> None:
        mujoco = _require_mujoco()

        self._paths = FrameworkPaths()
        self._xml_path = xml_path or self._paths.sonic_g1_29dof_xml
        self._canonical_joint_names = tuple(canonical_joint_names)
        self._sim_timestep = float(sim_timestep)

        self.model = mujoco.MjModel.from_xml_path(self._xml_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = self._sim_timestep

        self._build_index()
        self._assert_canonical_matches_model()

    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def canonical_joint_names(self) -> tuple[str, ...]:
        return self._canonical_joint_names

    @property
    def sim_timestep(self) -> float:
        return self._sim_timestep

    def _build_index(self) -> None:
        mujoco = _require_mujoco()

        # joint name -> joint id
        self._joint_name_to_id: dict[str, int] = {}
        for j_id in range(self.model.njnt):
            name = self.model.joint(j_id).name
            if name:
                self._joint_name_to_id[name] = j_id

        # actuator name -> actuator id
        self._act_name_to_id: dict[str, int] = {}
        # joint name -> actuator ids that directly actuate that joint
        self._joint_name_to_act_ids: dict[str, list[int]] = {}
        for a_id in range(self.model.nu):
            name = self.model.actuator(a_id).name
            if name:
                self._act_name_to_id[name] = a_id

            # Robust mapping: identify which joint this actuator drives via actuator_trnid.
            joint_id = int(self.model.actuator_trnid[a_id, 0])
            if 0 <= joint_id < self.model.njnt:
                joint_name = self.model.joint(joint_id).name
                if joint_name:
                    self._joint_name_to_act_ids.setdefault(joint_name, []).append(a_id)

        # body name -> body id
        self._body_name_to_id: dict[str, int] = {}
        for b_id in range(self.model.nbody):
            name = self.model.body(b_id).name
            if name:
                self._body_name_to_id[name] = b_id

        # Canonical -> qpos address / dof address / actuator id
        qpos_adrs: list[int] = []
        dof_adrs: list[int] = []
        act_ids: list[int] = []
        for jname in self._canonical_joint_names:
            if jname not in self._joint_name_to_id:
                raise KeyError(f"Joint '{jname}' not found in model joints.")
            j_id = self._joint_name_to_id[jname]

            jtype = self.model.jnt_type[j_id]
            if jtype != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(
                    f"Joint '{jname}' is not a hinge joint (type={int(jtype)})."
                )

            qpos_adrs.append(int(self.model.jnt_qposadr[j_id]))
            dof_adrs.append(int(self.model.jnt_dofadr[j_id]))

            # Map the joint to its actuator by actuator->joint binding, not by name.
            # This supports both:
            # - SONIC XML: actuator name == joint name
            # - BFM XML: actuator name is e.g. `left_hip_pitch` while joint is `left_hip_pitch_joint`
            if jname not in self._joint_name_to_act_ids:
                raise KeyError(f"No actuator found that drives joint '{jname}'.")
            joint_act_ids = self._joint_name_to_act_ids[jname]
            if len(joint_act_ids) != 1:
                raise ValueError(
                    f"Expected exactly 1 actuator for joint '{jname}', got {joint_act_ids}"
                )
            act_ids.append(int(joint_act_ids[0]))

        self._qpos_adrs = np.asarray(qpos_adrs, dtype=np.int32)
        self._dof_adrs = np.asarray(dof_adrs, dtype=np.int32)
        self._act_ids = np.asarray(act_ids, dtype=np.int32)

    def _assert_canonical_matches_model(self) -> None:
        """Ensure our frozen canonical list equals joint DoF order in the model."""
        mujoco = _require_mujoco()

        # Collect hinge joints (exclude free root), sort by qpos address.
        hinge = []
        for j_id in range(self.model.njnt):
            name = self.model.joint(j_id).name
            if not name or name == "floating_base_joint":
                continue
            if self.model.jnt_type[j_id] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            hinge.append((int(self.model.jnt_qposadr[j_id]), name))
        hinge_sorted = tuple(name for _, name in sorted(hinge))

        if hinge_sorted != self._canonical_joint_names:
            # Keep the error actionable: show first mismatch.
            mismatch: tuple[int, str, str] | None = None
            for i, (a, b) in enumerate(zip(hinge_sorted, self._canonical_joint_names)):
                if a != b:
                    mismatch = (i, a, b)
                    break
            msg = (
                "canonical_29 mismatch with model joint DoF order.\n"
                f"XML: {self._xml_path}\n"
                f"Model joints: {len(hinge_sorted)} hinge joints\n"
                f"Canonical  : {len(self._canonical_joint_names)} joints\n"
            )
            if mismatch is not None:
                msg += (
                    f"First mismatch: idx={mismatch[0]} "
                    f"model='{mismatch[1]}' canonical='{mismatch[2]}'\n"
                )
            else:
                msg += "First mismatch: (lists share a common prefix but differ in length)\n"
            msg += "Fix by updating CANONICAL_29_JOINT_NAMES (baseline) *and* the docs."
            raise ValueError(msg)

    def reset(self) -> None:
        mujoco = _require_mujoco()
        mujoco.mj_resetData(self.model, self.data)

    def step(self, n_substeps: int = 1) -> None:
        mujoco = _require_mujoco()
        for _ in range(int(n_substeps)):
            mujoco.mj_step(self.model, self.data)

    def get_canonical_state(self) -> CanonicalState:
        q = self.data.qpos[self._qpos_adrs].copy()
        dq = self.data.qvel[self._dof_adrs].copy()
        return CanonicalState(q=q, dq=dq)

    def get_body_ids(self, body_names: tuple[str, ...] | list[str]) -> np.ndarray:
        body_ids: list[int] = []
        for name in body_names:
            if name not in self._body_name_to_id:
                raise KeyError(f"Body '{name}' not found in model bodies.")
            body_ids.append(int(self._body_name_to_id[name]))
        return np.asarray(body_ids, dtype=np.int32)

    def get_body_world_positions(self, body_names: tuple[str, ...] | list[str]) -> np.ndarray:
        body_ids = self.get_body_ids(body_names)
        return np.asarray(self.data.xpos[body_ids], dtype=np.float64).copy()

    def get_body_world_linear_velocities(
        self,
        body_names: tuple[str, ...] | list[str],
    ) -> np.ndarray:
        mujoco = _require_mujoco()
        body_ids = self.get_body_ids(body_names)
        out = np.zeros((len(body_ids), 3), dtype=np.float64)
        spatial = np.zeros(6, dtype=np.float64)
        for i, body_id in enumerate(body_ids):
            mujoco.mj_objectVelocity(
                self.model,
                self.data,
                mujoco.mjtObj.mjOBJ_BODY,
                int(body_id),
                spatial,
                0,
            )
            out[i] = spatial[3:6]
        return out

    def get_body_ground_contact_flags(
        self,
        body_names: tuple[str, ...] | list[str],
    ) -> np.ndarray:
        target_body_ids = self.get_body_ids(body_names)
        world_body_id = 0
        flags = np.zeros(len(target_body_ids), dtype=bool)
        body_id_to_flag_idx = {int(body_id): i for i, body_id in enumerate(target_body_ids.tolist())}

        for contact_idx in range(int(self.data.ncon)):
            contact = self.data.contact[contact_idx]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            body1 = int(self.model.geom_bodyid[geom1])
            body2 = int(self.model.geom_bodyid[geom2])

            if body1 == world_body_id and body2 in body_id_to_flag_idx:
                flags[body_id_to_flag_idx[body2]] = True
            elif body2 == world_body_id and body1 in body_id_to_flag_idx:
                flags[body_id_to_flag_idx[body1]] = True

            if bool(np.all(flags)):
                break
        return flags

    def set_torque(self, tau_canonical: np.ndarray) -> None:
        """Set actuator control torques by canonical joint order."""
        tau = np.asarray(tau_canonical, dtype=np.float64)
        if tau.shape != (len(self._canonical_joint_names),):
            raise ValueError(f"Expected tau shape {(len(self._canonical_joint_names),)}, got {tau.shape}")

        # Zero everything first.
        # This matters especially for BFM XML, which includes 6 extra free-base actuators
        # (`fx/fy/fz/tx/ty/tz`) that we never intend to drive here.
        self.data.ctrl[:] = 0.0
        self.data.ctrl[self._act_ids] = tau

    def copy_canonical_passive_from_xml(self, reference_xml_path: str) -> None:
        """Copy passive DoF params for canonical joints from another XML.

        This is intended for ablations such as:
        - run SONIC kinematics/actuators
        - but overwrite `armature` / `damping` / `frictionloss`
          with the values from the BFM MuJoCo XML
        """
        mujoco = _require_mujoco()

        ref_model = mujoco.MjModel.from_xml_path(reference_xml_path)

        ref_joint_name_to_id: dict[str, int] = {}
        for j_id in range(ref_model.njnt):
            name = ref_model.joint(j_id).name
            if name:
                ref_joint_name_to_id[name] = j_id

        for jname in self._canonical_joint_names:
            if jname not in ref_joint_name_to_id:
                raise KeyError(f"Joint '{jname}' not found in reference XML: {reference_xml_path}")

            src_j_id = ref_joint_name_to_id[jname]
            dst_j_id = self._joint_name_to_id[jname]

            src_jtype = ref_model.jnt_type[src_j_id]
            dst_jtype = self.model.jnt_type[dst_j_id]
            if src_jtype != mujoco.mjtJoint.mjJNT_HINGE or dst_jtype != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(
                    f"Joint '{jname}' must be hinge in both models; "
                    f"got src={int(src_jtype)} dst={int(dst_jtype)}"
                )

            src_dof_adr = int(ref_model.jnt_dofadr[src_j_id])
            dst_dof_adr = int(self.model.jnt_dofadr[dst_j_id])

            self.model.dof_armature[dst_dof_adr] = ref_model.dof_armature[src_dof_adr]
            self.model.dof_damping[dst_dof_adr] = ref_model.dof_damping[src_dof_adr]
            self.model.dof_frictionloss[dst_dof_adr] = ref_model.dof_frictionloss[src_dof_adr]

    def get_canonical_passive_params(self) -> dict[str, np.ndarray]:
        """Return canonical-order passive DoF params for logging/debugging."""
        return {
            "armature": self.model.dof_armature[self._dof_adrs].copy(),
            "damping": self.model.dof_damping[self._dof_adrs].copy(),
            "frictionloss": self.model.dof_frictionloss[self._dof_adrs].copy(),
        }

    def get_canonical_joint_limits(self) -> dict[str, np.ndarray]:
        """Return canonical-order joint limits.

        Unlimited joints are reported as +/- inf so callers can safely use
        `np.clip` without having to branch on MuJoCo's `jnt_limited` flag.
        """
        lower = np.full(len(self._canonical_joint_names), -np.inf, dtype=np.float64)
        upper = np.full(len(self._canonical_joint_names), np.inf, dtype=np.float64)

        for i, jname in enumerate(self._canonical_joint_names):
            j_id = self._joint_name_to_id[jname]
            if int(self.model.jnt_limited[j_id]) != 0:
                lower[i] = float(self.model.jnt_range[j_id, 0])
                upper[i] = float(self.model.jnt_range[j_id, 1])

        return {"lower": lower, "upper": upper}

    def get_canonical_actuator_ctrlrange(self) -> dict[str, np.ndarray]:
        """Return canonical-order actuator control ranges.

        Unlimited actuators are reported as +/- inf.
        """
        lower = np.full(len(self._canonical_joint_names), -np.inf, dtype=np.float64)
        upper = np.full(len(self._canonical_joint_names), np.inf, dtype=np.float64)

        for i, act_id in enumerate(self._act_ids):
            if int(self.model.actuator_ctrllimited[act_id]) != 0:
                lower[i] = float(self.model.actuator_ctrlrange[act_id, 0])
                upper[i] = float(self.model.actuator_ctrlrange[act_id, 1])

        return {"lower": lower, "upper": upper}

    def set_pd_q_des(
        self,
        q_des_canonical: np.ndarray,
        *,
        kp: np.ndarray,
        kd: np.ndarray,
    ) -> np.ndarray:
        """Compute PD torque from q_des and set `data.ctrl`.

        Returns the computed tau for logging/tests.
        """
        q_des = np.asarray(q_des_canonical, dtype=np.float64)
        if q_des.shape != (len(self._canonical_joint_names),):
            raise ValueError(
                f"Expected q_des shape {(len(self._canonical_joint_names),)}, got {q_des.shape}"
            )

        kp = np.asarray(kp, dtype=np.float64)
        kd = np.asarray(kd, dtype=np.float64)
        if kp.shape != q_des.shape or kd.shape != q_des.shape:
            raise ValueError("kp/kd must be shape (29,) matching q_des.")

        st = self.get_canonical_state()
        # dq_des is fixed to 0 per canonical command schema.
        tau = kp * (q_des - st.q) + kd * (0.0 - st.dq)
        self.set_torque(tau)
        return tau

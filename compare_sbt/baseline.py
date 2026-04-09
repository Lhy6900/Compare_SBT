"""Frozen baseline constants for the unified benchmark.

These constants correspond to `unisim.md` "A. 先冻结基线".

Important: per user requirement, any path referencing external frameworks is an
absolute path and intentionally "written dead" (not configurable at runtime).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameworkPaths:
    """Absolute paths to the three framework repos inside this workspace."""

    # Root workspace
    unitracker_root: str = "/home/ubuntu/unitracker"

    # Framework roots
    bfm_deploy_root: str = "/home/ubuntu/unitracker/bfm/bfm-deploy"
    bfm_zero_root: str = "/home/ubuntu/unitracker/bfm/BFM-Zero"
    sonic_root: str = "/home/ubuntu/unitracker/GR00T-WholeBodyControl"
    twist_root: str = "/home/ubuntu/unitracker/TWIST"

    # BFM policy config (contains `isaac_joint_names`, kp/kd, defaults, etc.)
    bfm_policy_yaml: str = (
        "/home/ubuntu/unitracker/bfm/bfm-deploy/config/policy/motivo_newG1.yaml"
    )
    bfm_robot_yaml: str = "/home/ubuntu/unitracker/bfm/bfm-deploy/config/robot/g1.yaml"
    bfm_tracking_yaml: str = (
        "/home/ubuntu/unitracker/bfm/bfm-deploy/config/exp/tracking/walking.yaml"
    )
    bfm_goal_yaml: str = (
        "/home/ubuntu/unitracker/bfm/bfm-deploy/config/exp/goal/goal.yaml"
    )
    bfm_onnx_model: str = (
        "/home/ubuntu/unitracker/bfm/bfm-deploy/model/exported/FBcprAuxModel.onnx"
    )
    bfm_zero_model_folder: str = "/home/ubuntu/unitracker/bfm/BFM-Zero/results/bfmzero-isaac"
    bfm_scene_xml: str = (
        "/home/ubuntu/unitracker/bfm/bfm-deploy/data/robots/g1/scene_29dof_freebase.xml"
    )
    bfm_zero_lafan_29dof_pkl: str = (
        "/home/ubuntu/unitracker/bfm/BFM-Zero/humanoidverse/data/lafan_29dof.pkl"
    )
    bfm_zero_g1_29dof_yaml: str = (
        "/home/ubuntu/unitracker/bfm/BFM-Zero/humanoidverse/config/robot/g1/g1_29dof.yaml"
    )

    # SONIC benchmark asset (MuJoCo XML)
    sonic_g1_29dof_xml: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/g1/g1_29dof.xml"
    )
    sonic_decoder_onnx: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/"
        "model_decoder.onnx"
    )
    sonic_encoder_onnx: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/"
        "model_encoder.onnx"
    )
    sonic_observation_yaml: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/"
        "observation_config.yaml"
    )
    sonic_reference_motion_dir: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/reference/example/"
        "walking_quip_360_R_002__A428"
    )

    # SONIC mapping arrays (IsaacLab <-> MuJoCo order) exist in multiple places.
    # We keep one canonical source path for reference.
    sonic_policy_parameters_hpp: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/"
        "g1_deploy_onnx_ref/include/policy_parameters.hpp"
    )

    # TWIST low-level tracker policy (TorchScript).
    twist_tracker_policy_jit: str = "/home/ubuntu/unitracker/TWIST/assets/twist_general_motion_tracker.pt"

    # decoupled_wbc lower-body gear-wbc config + models.
    decoupled_gear_wbc_yaml: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/decoupled_wbc/"
        "sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml"
    )
    decoupled_balance_onnx: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/decoupled_wbc/"
        "sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Balance.onnx"
    )
    decoupled_walk_onnx: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/decoupled_wbc/"
        "sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Walk.onnx"
    )
    decoupled_teleop_yaml: str = (
        "/home/ubuntu/unitracker/GR00T-WholeBodyControl/decoupled_wbc/"
        "control/main/teleop/configs/g1_29dof_gear_wbc.yaml"
    )


# Canonical 29 joint order
# Definition: benchmark plant joint DoF order (MuJoCo qpos[7:] / qvel[6:]).
# In practice this matches BFM `unitree_joint_names`.
CANONICAL_29_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


# Unified benchmark timestep.
# We currently align this with the original BFM sim loop (`SIMULATE_DT = 0.005`)
# so that BFMAdapter runs at 50 Hz over 4 physics substeps.
BENCHMARK_SIM_DT: float = 0.005


# Canonical command schema:
# - Only `q_des` is produced by policies (29-dim, canonical order)
# - `dq_des` is always 0
# - `tau_ff` is always 0
#
# If applying to a torque-controlled MuJoCo model, adapters are responsible for
# converting (q_des, q, dq) -> tau using a fixed PD law and fixed kp/kd:
#   tau = kp*(q_des - q) + kd*(0 - dq)

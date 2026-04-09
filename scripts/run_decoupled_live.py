from __future__ import annotations

import argparse
import json
import sched
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import mujoco.viewer
import numpy as np

from compare_sbt import UnifiedTrajectory
from compare_sbt.adapters import DecoupledAdapter, DecoupledAdapterV2
from compare_sbt.baseline import FrameworkPaths
from compare_sbt.mujoco_plant import UnifiedMujocoPlant
from compare_sbt.reference_motion import build_decoupled_v2_sequence_from_unified_trajectory
from compare_sbt.runtime_config import (
    DECOUPLED_ADAPTER_VERSION_CHOICES,
    DECOUPLED_UPPER_BODY_SOURCE_CHOICES,
    DEFAULT_DECOUPLED_LIVE_ADAPTER_VERSION,
    DEFAULT_DECOUPLED_V2_DEMO_BASE_HEIGHTS,
    DEFAULT_DECOUPLED_V2_DEMO_NAVIGATE_CMDS,
    DEFAULT_DECOUPLED_V2_DEMO_UPPER_BODY_OFFSETS,
    DEFAULT_DECOUPLED_V2_DEMO_WAYPOINT_TIMES_S,
    DEFAULT_DECOUPLED_V2_ENABLE_WAIST_TO_TORSO_RPY,
    DEFAULT_DECOUPLED_V2_USE_INTERNAL_WAYPOINT_DEMO,
    DEFAULT_PASSIVE_SOURCE,
    DEFAULT_XML_SOURCE,
    PASSIVE_SOURCE_CHOICES,
    XML_SOURCE_CHOICES,
    resolve_passive_reference_xml,
    resolve_xml_path,
)

"""
所以问题变成：

上层给我们的是 17 维 joint target，其中前 3 维是腰部关节目标
但 lower-body ONNX 要的是“躯干姿态命令 roll/pitch/yaw”
中间就要做一次“腰部关节目标 -> 躯干姿态”的换算
这就是我说的“用 MuJoCo FK 推出 torso_rpy_cmd”。

更直白一点：

先把这组上层目标关节角临时放进一个机器人姿态里
做一次前向运动学 FK
读出 torso_link 的朝向
再把这个朝向转成 roll/pitch/yaw
把这个 rpy 当成 lower-body ONNX 的姿态命令
为什么要这样做？

因为 lower-body ONNX 的训练接口本来就是吃 torso_rpy_cmd
它并不知道“腰部 3 个关节目标”这回事
我们要尽量保留原版语义，就得把上层的腰部 joint target 翻译成 lower-body 能懂的 torso 姿态命令
再补一句关键点：

严格说，影响 torso_rpy_cmd 的主要就是这 17 维里的前 3 个 waist joints
后面的 arm/wrist joints 基本不会改变 torso 本体朝向
但用 FK 统一算最稳，不需要我们手推腰部到 torso 的解析映射，也更贴当前 MuJoCo plant
"""
# 运行版本选择：
# - "v1"：使用 compare_SBT 里最早的 decoupled 适配方式。
# - "v2"：在 v1 基础上增加语义层（waypoint + waist->torso_rpy）。
LIVE_ADAPTER_VERSION = DEFAULT_DECOUPLED_LIVE_ADAPTER_VERSION
V2_ENABLE_WAIST_TO_TORSO_RPY = DEFAULT_DECOUPLED_V2_ENABLE_WAIST_TO_TORSO_RPY
V2_USE_INTERNAL_WAYPOINT_DEMO = DEFAULT_DECOUPLED_V2_USE_INTERNAL_WAYPOINT_DEMO
V2_DEMO_WAYPOINT_TIMES_S = DEFAULT_DECOUPLED_V2_DEMO_WAYPOINT_TIMES_S
V2_DEMO_NAVIGATE_CMDS = DEFAULT_DECOUPLED_V2_DEMO_NAVIGATE_CMDS
V2_DEMO_BASE_HEIGHTS = DEFAULT_DECOUPLED_V2_DEMO_BASE_HEIGHTS
V2_DEMO_UPPER_BODY_OFFSETS = DEFAULT_DECOUPLED_V2_DEMO_UPPER_BODY_OFFSETS


def _parse_vec(text: str, dim: int) -> np.ndarray:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    arr = np.asarray([float(p) for p in parts], dtype=np.float64)
    if arr.shape != (dim,):
        raise ValueError(f"Expected {dim} comma-separated values, got '{text}'")
    return arr


def _load_v2_semantic_upper_body_sequence_file(path: str) -> np.ndarray:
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
        raise ValueError(f"Expected rank-2 upper-body sequence, got {out.shape}")

    if out.shape[1] == 17:
        return out
    if out.shape[1] == 14:
        zeros = np.zeros((out.shape[0], 3), dtype=np.float64)
        return np.concatenate([zeros, out], axis=1)
    if out.shape[1] == 29:
        return out[:, 12:29].copy()
    raise ValueError(
        "v2 upper-body semantic sequence must have 14, 17, or 29 columns; "
        f"got {out.shape[1]}"
    )


def _schedule_v2_demo_waypoints(
    adapter: DecoupledAdapterV2,
    *,
    cli_navigate_cmd: np.ndarray,
    cli_base_height_command: float,
) -> None:
    base_pose = adapter.default_upper_semantic_pose.copy()
    target_poses = []
    for offset in V2_DEMO_UPPER_BODY_OFFSETS:
        target_poses.append(base_pose + np.asarray(offset, dtype=np.float64))

    target_times = [float(t) for t in V2_DEMO_WAYPOINT_TIMES_S]
    navigate_cmds = np.asarray(V2_DEMO_NAVIGATE_CMDS, dtype=np.float64)
    base_heights = np.asarray(V2_DEMO_BASE_HEIGHTS, dtype=np.float64)

    if len(target_poses) != len(target_times):
        raise ValueError("V2_DEMO_UPPER_BODY_OFFSETS length must match V2_DEMO_WAYPOINT_TIMES_S")
    if navigate_cmds.shape != (len(target_times), 3):
        raise ValueError("V2_DEMO_NAVIGATE_CMDS must be shaped [T, 3]")
    if base_heights.shape != (len(target_times),):
        raise ValueError("V2_DEMO_BASE_HEIGHTS length must match V2_DEMO_WAYPOINT_TIMES_S")

    # 第一个 waypoint 用外部命令覆盖，方便脚本默认参数和内置演示可以共存。
    target_poses[0] = base_pose.copy()
    navigate_cmds[0] = cli_navigate_cmd.copy()
    base_heights[0] = float(cli_base_height_command)

    adapter.set_semantic_goal(
        target_upper_body_pose=target_poses,
        navigate_cmd=navigate_cmds,
        base_height_command=base_heights,
        target_time=target_times,
        interpolation_garbage_collection_time=0.0,
    )


def _schedule_v2_sequence_file(
    adapter: DecoupledAdapterV2,
    *,
    path: str,
    navigate_cmd: np.ndarray,
    base_height_command: float,
) -> None:
    seq = _load_v2_semantic_upper_body_sequence_file(path)
    target_times = (np.arange(seq.shape[0], dtype=np.float64) * adapter.control_dt).tolist()
    navigate_cmds = np.tile(navigate_cmd.reshape(1, 3), (seq.shape[0], 1))
    base_heights = np.full(seq.shape[0], float(base_height_command), dtype=np.float64)
    adapter.set_semantic_goal(
        target_upper_body_pose=seq,
        navigate_cmd=navigate_cmds,
        base_height_command=base_heights,
        target_time=target_times,
        interpolation_garbage_collection_time=0.0,
    )


def _schedule_v2_unified_trajectory(
    adapter: DecoupledAdapterV2,
    *,
    unified_trajectory_file: str,
) -> UnifiedTrajectory:
    trajectory = UnifiedTrajectory.load_npz(unified_trajectory_file)
    semantic_sequence = build_decoupled_v2_sequence_from_unified_trajectory(trajectory)
    adapter.set_semantic_goal(
        target_upper_body_pose=semantic_sequence.target_upper_body_pose,
        navigate_cmd=semantic_sequence.navigate_cmd,
        base_height_command=semantic_sequence.base_height_command,
        target_time=semantic_sequence.time_s.tolist(),
        interpolation_garbage_collection_time=0.0,
    )
    return trajectory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-version", choices=DECOUPLED_ADAPTER_VERSION_CHOICES)
    parser.add_argument(
        "--xml-source",
        choices=XML_SOURCE_CHOICES,
        default=DEFAULT_XML_SOURCE,
    )
    parser.add_argument(
        "--passive-source",
        choices=PASSIVE_SOURCE_CHOICES,
        default=DEFAULT_PASSIVE_SOURCE,
    )
    parser.add_argument(
        "--upper-body-source",
        choices=DECOUPLED_UPPER_BODY_SOURCE_CHOICES,
        default=DECOUPLED_UPPER_BODY_SOURCE_CHOICES[0],
    )
    parser.add_argument("--upper-body-file")
    parser.add_argument(
        "--unified-trajectory-file",
        help="Use UnifiedTrajectory NPZ as the semantic source for decoupled v2.",
    )
    parser.add_argument(
        "--upper-body-loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Loop upper-body sequence when using --upper-body-source file in v1.",
    )
    parser.add_argument("--navigate-cmd", default="0,0,0")
    parser.add_argument("--base-height-command", type=float)
    parser.add_argument("--torso-rpy-cmd", default="0,0,0")
    parser.add_argument("--init-steps", type=int)
    args = parser.parse_args()

    adapter_version = args.adapter_version or LIVE_ADAPTER_VERSION
    if args.unified_trajectory_file is not None:
        if adapter_version != "v2":
            raise ValueError("--unified-trajectory-file currently requires --adapter-version v2")
        if args.upper_body_file is not None:
            raise ValueError(
                "--unified-trajectory-file cannot be combined with --upper-body-file"
            )
        if args.upper_body_source == "file":
            raise ValueError(
                "--unified-trajectory-file cannot be combined with --upper-body-source file"
            )
    if args.upper_body_source == "file" and not args.upper_body_file:
        raise ValueError("--upper-body-file is required when --upper-body-source file")

    navigate_cmd = _parse_vec(args.navigate_cmd, 3)
    torso_rpy_cmd = _parse_vec(args.torso_rpy_cmd, 3)

    paths = FrameworkPaths()
    plant = UnifiedMujocoPlant(xml_path=resolve_xml_path(paths, args.xml_source))
    passive_reference_xml = resolve_passive_reference_xml(paths, args.passive_source)
    if passive_reference_xml is not None:
        plant.copy_canonical_passive_from_xml(passive_reference_xml)

    unified_trajectory: UnifiedTrajectory | None = None
    if adapter_version == "v1":
        adapter = DecoupledAdapter(
            plant,
            upper_body_source=args.upper_body_source,
            upper_body_file=args.upper_body_file,
            upper_body_loop=args.upper_body_loop,
        )
        adapter.set_goal(
            navigate_cmd=navigate_cmd,
            torso_rpy_cmd=torso_rpy_cmd,
            base_height_command=args.base_height_command
            if args.base_height_command is not None
            else adapter.base_height_command,
        )
    else:
        adapter = DecoupledAdapterV2(
            plant,
            use_waist_for_torso_rpy=V2_ENABLE_WAIST_TO_TORSO_RPY,
        )
        init_height = (
            float(args.base_height_command)
            if args.base_height_command is not None
            else adapter.base_height_command
        )
        if args.unified_trajectory_file is not None:
            unified_trajectory = _schedule_v2_unified_trajectory(
                adapter,
                unified_trajectory_file=args.unified_trajectory_file,
            )
        elif args.upper_body_file is not None:
            _schedule_v2_sequence_file(
                adapter,
                path=args.upper_body_file,
                navigate_cmd=navigate_cmd,
                base_height_command=init_height,
            )
        elif V2_USE_INTERNAL_WAYPOINT_DEMO:
            _schedule_v2_demo_waypoints(
                adapter,
                cli_navigate_cmd=navigate_cmd,
                cli_base_height_command=init_height,
            )
        else:
            adapter.set_semantic_goal(
                target_upper_body_pose=adapter.default_upper_semantic_pose,
                navigate_cmd=navigate_cmd,
                base_height_command=init_height,
                target_time=0.0,
                interpolation_garbage_collection_time=0.0,
            )

    passive_params = plant.get_canonical_passive_params()

    print("Loaded plant:", plant.xml_path)
    print("Adapter version:", adapter_version)
    print("Passive source:", args.passive_source)
    if passive_reference_xml is not None:
        print("Passive reference XML:", passive_reference_xml)
    print("Balance model:", adapter.balance_onnx)
    print("Walk model:", adapter.walk_onnx)
    if adapter_version == "v1":
        print("Upper body source:", adapter.upper_body_provider.name)
    else:
        if unified_trajectory is not None:
            print("Upper body source:", "unified_trajectory")
            print("UnifiedTrajectory:", args.unified_trajectory_file)
            print("Unified motion:", unified_trajectory.motion_name)
            print("Unified frames:", unified_trajectory.num_frames)
            print("Unified duration_s:", round(float(unified_trajectory.time_s[-1] - unified_trajectory.time_s[0]), 4))
            print("Command source:", "root-derived heading-frame vx/vy/wz + root z")
        else:
            print("Upper body source:", "semantic_waypoints")
        print("V2 waist->torso_rpy:", V2_ENABLE_WAIST_TO_TORSO_RPY)
        print(
            "V2 built-in waypoint demo:",
            V2_USE_INTERNAL_WAYPOINT_DEMO
            and args.upper_body_file is None
            and args.unified_trajectory_file is None,
        )
    if args.upper_body_file is not None:
        print("Upper body file:", args.upper_body_file)
    print("navigate cmd:", np.round(adapter.navigate_cmd, 4))
    print("base height command:", round(adapter.base_height_command, 4))
    print("torso rpy cmd:", np.round(adapter.torso_rpy_cmd, 4))
    print("sim_dt:", plant.sim_timestep)
    print("control_substeps:", adapter.control_substeps)
    print("policy input dim:", adapter.spec.policy_input_dim)
    print("armature[:6]:", np.round(passive_params["armature"][:6], 6))
    print("damping[:6]:", np.round(passive_params["damping"][:6], 6))
    print("frictionloss[:6]:", np.round(passive_params["frictionloss"][:6], 6))
    print("Running DecoupledAdapter directly on compare_SBT UnifiedMujocoPlant.")

    viewer = mujoco.viewer.launch_passive(
        plant.model,
        plant.data,
        show_left_ui=False,
        show_right_ui=False,
    )
    pelvis_id = plant.model.body("pelvis").id
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = pelvis_id

    scheduler = sched.scheduler(time.perf_counter, time.sleep)
    next_run_time = time.perf_counter()

    init_steps = args.init_steps if args.init_steps is not None else adapter.init_interp_steps
    step_count = 0
    start_wall = time.time()

    try:
        while viewer.is_running():

            def _tick() -> None:
                nonlocal step_count
                if step_count < init_steps:
                    adapter.step_init_once(do_step=True)
                else:
                    out = adapter.step_once(do_step=True)
                    if step_count % 100 == 0:
                        line = (
                            f"step={step_count} "
                            f"version={out.adapter_version} "
                            f"policy={out.selected_policy} "
                            f"lower_action_max={float(np.max(np.abs(out.lower_action_raw))):.3f} "
                            f"q_norm={float(np.linalg.norm(out.q_des)):.4f} "
                            f"tau_max={float(np.max(np.abs(out.tau))):.3f} "
                            f"q_clip={out.num_q_clipped} "
                            f"tau_clip={out.num_tau_clipped}"
                        )
                        if out.semantic_time_s is not None:
                            line += f" semantic_t={out.semantic_time_s:.2f}"
                        print(line)
                step_count += 1

            scheduler.enterabs(next_run_time, 1, _tick)
            scheduler.run()
            next_run_time += adapter.control_dt

            if step_count % 2 == 0:
                viewer.sync()

            if step_count % 100 == 0:
                now = time.time()
                print(f"loop_fps={100 / max(now - start_wall, 1e-6):.2f}")
                start_wall = now
    finally:
        viewer.close()


if __name__ == "__main__":
    main()

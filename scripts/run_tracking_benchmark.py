from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from compare_sbt import UnifiedTrajectory, save_bfm_tracking_ctx_from_unified_trajectory
from compare_sbt.adapters import (
    BFMTrackingAdapter,
    DecoupledAdapterV2,
    SequenceMimicProvider,
    SonicAdapter,
    TwistAdapter,
)
from compare_sbt.baseline import FrameworkPaths
from compare_sbt.benchmark_metrics import evaluate_tracking_benchmark_log
from compare_sbt.benchmark_runner import FailureResetConfig, run_tracking_benchmark
from compare_sbt.benchmark_video import (
    TrackingBenchmarkVideoRecorder,
    combine_side_by_side_mp4,
    configure_headless_video_rendering,
)
from compare_sbt.mujoco_plant import UnifiedMujocoPlant
from compare_sbt.reference_motion import (
    build_decoupled_v2_sequence_from_unified_trajectory,
    build_twist_mimic_sequence_from_unified_trajectory,
)
from compare_sbt.runtime_config import (
    DEFAULT_PASSIVE_SOURCE,
    DEFAULT_SONIC_ENCODER_MODE_ID,
    DEFAULT_TRACKING_BENCHMARK_FAILURE_ROOT_Z_THRESHOLD_M,
    DEFAULT_TRACKING_BENCHMARK_FAILURE_STREAK_STEPS,
    DEFAULT_TRACKING_BENCHMARK_INIT_STEPS,
    DEFAULT_TRACKING_BENCHMARK_VIDEO_HEIGHT,
    DEFAULT_TRACKING_BENCHMARK_VIDEO_WIDTH,
    DEFAULT_TWIST_DEVICE,
    DEFAULT_XML_SOURCE,
    PASSIVE_SOURCE_CHOICES,
    POLICY_CHOICES,
    XML_SOURCE_CHOICES,
    default_tracking_benchmark_output_dir,
    resolve_passive_reference_xml,
    resolve_xml_path,
)


def _resolve_video_path(output_dir: Path, video_path: str | None) -> Path:
    resolved = Path(video_path) if video_path is not None else output_dir / "tracking.mp4"
    if resolved.suffix.lower() != ".mp4":
        resolved = resolved.with_suffix(".mp4")
    return resolved


def _resolve_reference_video_path(output_dir: Path, reference_video_path: str | None) -> Path:
    resolved = (
        Path(reference_video_path) if reference_video_path is not None else output_dir / "reference.mp4"
    )
    if resolved.suffix.lower() != ".mp4":
        resolved = resolved.with_suffix(".mp4")
    return resolved


def _resolve_compare_video_path(output_dir: Path, compare_video_path: str | None) -> Path:
    resolved = Path(compare_video_path) if compare_video_path is not None else output_dir / "compare.mp4"
    if resolved.suffix.lower() != ".mp4":
        resolved = resolved.with_suffix(".mp4")
    return resolved


def _find_root_qpos_adr(plant: UnifiedMujocoPlant) -> int:
    for candidate in ("floating_base_joint", "pelvis_root"):
        try:
            joint = plant.model.joint(candidate)
            if hasattr(joint.qposadr, "__len__"):
                return int(joint.qposadr[0])
            return int(joint.qposadr)
        except Exception:
            continue
    return 0


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        out = a + float(alpha) * (b - a)
        norm = float(np.linalg.norm(out))
        return out / max(norm, 1e-12)
    theta_0 = float(np.arccos(dot))
    theta = theta_0 * float(alpha)
    s0 = float(np.sin(theta_0 - theta) / np.sin(theta_0))
    s1 = float(np.sin(theta) / np.sin(theta_0))
    out = s0 * a + s1 * b
    norm = float(np.linalg.norm(out))
    return out / max(norm, 1e-12)


def _sample_reference_state_at_time(
    trajectory: UnifiedTrajectory,
    query_t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = np.asarray(trajectory.time_s, dtype=np.float64)
    t = float(np.clip(query_t, float(times[0]), float(times[-1])))
    idx1 = int(np.searchsorted(times, t, side="right"))
    if idx1 <= 0:
        i0 = i1 = 0
        alpha = 0.0
    elif idx1 >= len(times):
        i0 = i1 = len(times) - 1
        alpha = 0.0
    else:
        i0 = idx1 - 1
        i1 = idx1
        dt = float(times[i1] - times[i0])
        alpha = 0.0 if dt <= 1e-12 else float((t - times[i0]) / dt)

    root_pos = (1.0 - alpha) * trajectory.root_pos_xyz[i0] + alpha * trajectory.root_pos_xyz[i1]
    root_quat = _quat_slerp_wxyz(trajectory.root_quat_wxyz[i0], trajectory.root_quat_wxyz[i1], alpha)
    joint_pos = (
        (1.0 - alpha) * trajectory.joint_pos_canonical[i0] + alpha * trajectory.joint_pos_canonical[i1]
    )
    return (
        np.asarray(root_pos, dtype=np.float64),
        np.asarray(root_quat, dtype=np.float64),
        np.asarray(joint_pos, dtype=np.float64),
    )


def _build_eval_times_for_video(
    trajectory: UnifiedTrajectory,
    *,
    control_dt: float,
    max_steps: int | None,
) -> np.ndarray:
    start_time = float(trajectory.time_s[0])
    end_time = float(trajectory.time_s[-1])
    times: list[float] = []
    step_count = 0
    while True:
        query_t = start_time + (step_count + 1) * float(control_dt)
        if query_t > end_time + 1e-9:
            break
        times.append(query_t)
        step_count += 1
        if max_steps is not None and step_count >= int(max_steps):
            break
    return np.asarray(times, dtype=np.float64)


def _record_reference_video(
    *,
    plant: UnifiedMujocoPlant,
    trajectory: UnifiedTrajectory,
    control_dt: float,
    max_steps: int | None,
    video_recorder: TrackingBenchmarkVideoRecorder,
) -> int:
    mujoco = __import__("mujoco")
    eval_times = _build_eval_times_for_video(
        trajectory,
        control_dt=control_dt,
        max_steps=max_steps,
    )
    if eval_times.shape[0] == 0:
        raise ValueError("Reference clip is too short: no frame fits the benchmark control_dt.")

    root_qpos_adr = _find_root_qpos_adr(plant)
    joint_qpos_adrs = np.asarray(plant._qpos_adrs, dtype=np.int32)  # internal benchmark index
    qpos_backup = plant.data.qpos.copy()
    qvel_backup = plant.data.qvel.copy()
    ctrl_backup = plant.data.ctrl.copy() if hasattr(plant.data, "ctrl") else None

    try:
        video_recorder.set_expected_total_frames(1 + int(eval_times.shape[0]))

        root_pos0, root_quat0, joint_pos0 = _sample_reference_state_at_time(
            trajectory,
            float(trajectory.time_s[0]),
        )
        plant.data.qpos[:] = 0.0
        plant.data.qvel[:] = 0.0
        plant.data.qpos[root_qpos_adr : root_qpos_adr + 3] = root_pos0
        plant.data.qpos[root_qpos_adr + 3 : root_qpos_adr + 7] = root_quat0
        plant.data.qpos[joint_qpos_adrs] = joint_pos0
        mujoco.mj_forward(plant.model, plant.data)
        video_recorder.capture_frame()

        for time_s in eval_times:
            root_pos, root_quat, joint_pos = _sample_reference_state_at_time(
                trajectory,
                float(time_s),
            )
            plant.data.qpos[:] = 0.0
            plant.data.qvel[:] = 0.0
            plant.data.qpos[root_qpos_adr : root_qpos_adr + 3] = root_pos
            plant.data.qpos[root_qpos_adr + 3 : root_qpos_adr + 7] = root_quat
            plant.data.qpos[joint_qpos_adrs] = joint_pos
            mujoco.mj_forward(plant.model, plant.data)
            video_recorder.capture_frame()

        return int(eval_times.shape[0])
    finally:
        plant.data.qpos[:] = qpos_backup
        plant.data.qvel[:] = qvel_backup
        if ctrl_backup is not None:
            plant.data.ctrl[:] = ctrl_backup
        mujoco.mj_forward(plant.model, plant.data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        choices=POLICY_CHOICES,
        required=True,
    )
    parser.add_argument("--unified-trajectory-file", required=True)
    parser.add_argument(
        "--ctx-file",
        help="Optional precompiled BFM tracking ctx.pkl. Only used when --policy bfm_tracking.",
    )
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
    parser.add_argument("--output-dir")
    parser.add_argument("--init-steps", type=int, default=DEFAULT_TRACKING_BENCHMARK_INIT_STEPS)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--encoder-mode-id", type=int, default=DEFAULT_SONIC_ENCODER_MODE_ID)
    parser.add_argument("--twist-device", default=DEFAULT_TWIST_DEVICE)
    parser.add_argument(
        "--reset-on-failure",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When failure is detected, reset the robot to the current reference state and continue.",
    )
    parser.add_argument(
        "--failure-root-z-threshold-m",
        type=float,
        default=DEFAULT_TRACKING_BENCHMARK_FAILURE_ROOT_Z_THRESHOLD_M,
        help="Trigger failure when sim root z is lower than reference root z by more than this amount.",
    )
    parser.add_argument(
        "--failure-streak-steps",
        type=int,
        default=DEFAULT_TRACKING_BENCHMARK_FAILURE_STREAK_STEPS,
        help="Number of consecutive control steps required before a failure is confirmed.",
    )
    parser.add_argument("--record-mp4", action="store_true")
    parser.add_argument("--video-path")
    parser.add_argument(
        "--record-reference-mp4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When --record-mp4 is enabled, also render reference rollout to reference.mp4.",
    )
    parser.add_argument("--reference-video-path")
    parser.add_argument(
        "--record-compare-mp4",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When both reference.mp4 and tracking.mp4 are available, also emit compare.mp4.",
    )
    parser.add_argument("--compare-video-path")
    parser.add_argument("--video-width", type=int, default=DEFAULT_TRACKING_BENCHMARK_VIDEO_WIDTH)
    parser.add_argument("--video-height", type=int, default=DEFAULT_TRACKING_BENCHMARK_VIDEO_HEIGHT)
    parser.add_argument(
        "--video-fps",
        type=int,
        help="Optional MP4 FPS. Defaults to the adapter control frequency.",
    )
    args = parser.parse_args()

    if args.ctx_file is not None and args.policy != "bfm_tracking":
        raise ValueError("--ctx-file is only supported when --policy bfm_tracking")

    if args.record_mp4:
        configure_headless_video_rendering()

    paths = FrameworkPaths()
    trajectory = UnifiedTrajectory.load_npz(args.unified_trajectory_file)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else default_tracking_benchmark_output_dir(args.policy, trajectory.motion_name)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    plant = UnifiedMujocoPlant(xml_path=_resolve_xml_path(paths, args.xml_source))
    passive_reference_xml = _resolve_passive_reference_xml(paths, args.passive_source)
    if passive_reference_xml is not None:
        plant.copy_canonical_passive_from_xml(passive_reference_xml)

    adapter, extra_outputs = _build_adapter(
        policy_name=args.policy,
        paths=paths,
        plant=plant,
        trajectory=trajectory,
        unified_trajectory_file=args.unified_trajectory_file,
        output_dir=output_dir,
        ctx_file=args.ctx_file,
        encoder_mode_id=args.encoder_mode_id,
        twist_device=args.twist_device,
    )
    resolved_init_steps_for_compare = int(
        args.init_steps if args.init_steps is not None else getattr(adapter, "init_interp_steps", 0)
    )

    print("policy:", args.policy)
    print("Loaded plant:", plant.xml_path)
    print("Passive source:", args.passive_source)
    if passive_reference_xml is not None:
        print("Passive reference XML:", passive_reference_xml)
    print("UnifiedTrajectory:", args.unified_trajectory_file)
    print("Motion:", trajectory.motion_name)
    print("sim_dt:", plant.sim_timestep)
    print("control_dt:", adapter.control_dt)
    print("reset_on_failure:", args.reset_on_failure)
    print("failure_root_z_threshold_m:", args.failure_root_z_threshold_m)
    print("failure_streak_steps:", args.failure_streak_steps)
    if args.init_steps is not None:
        print("init_steps override:", args.init_steps)
    if args.max_steps is not None:
        print("max_steps:", args.max_steps)
    for key, value in extra_outputs.items():
        print(f"{key}:", value)

    video_path: Path | None = None
    video_fps: int | None = None
    reference_video_path: Path | None = None
    compare_video_path: Path | None = None
    video_recorder: TrackingBenchmarkVideoRecorder | None = None
    if args.record_mp4:
        video_fps = args.video_fps if args.video_fps is not None else max(
            1,
            int(round(1.0 / adapter.control_dt)),
        )
        if args.record_reference_mp4:
            reference_video_path = _resolve_reference_video_path(output_dir, args.reference_video_path)
            reference_video_recorder = TrackingBenchmarkVideoRecorder(
                plant,
                output_path=reference_video_path,
                fps=video_fps,
                width=args.video_width,
                height=args.video_height,
            )
            print("reference_video_mp4:", reference_video_path)
            try:
                reference_num_steps = _record_reference_video(
                    plant=plant,
                    trajectory=trajectory,
                    control_dt=adapter.control_dt,
                    max_steps=args.max_steps,
                    video_recorder=reference_video_recorder,
                )
                print("reference_video_steps:", reference_num_steps)
                print("reference_video_frames:", reference_video_recorder.frame_count)
            finally:
                reference_video_recorder.close()

        video_path = _resolve_video_path(output_dir, args.video_path)
        video_recorder = TrackingBenchmarkVideoRecorder(
            plant,
            output_path=video_path,
            fps=video_fps,
            width=args.video_width,
            height=args.video_height,
        )
        print("video_mp4:", video_path)
        print("video_resolution:", f"{video_recorder.width}x{video_recorder.height}")
        print("video_fps:", video_recorder.fps)

    try:
        log = run_tracking_benchmark(
            adapter,
            plant,
            trajectory,
            policy_name=args.policy,
            xml_source=args.xml_source,
            passive_source=args.passive_source,
            unified_trajectory_file=args.unified_trajectory_file,
            init_steps=args.init_steps,
            max_steps=args.max_steps,
            video_recorder=video_recorder,
            failure_reset_config=FailureResetConfig(
                reset_on_failure=args.reset_on_failure,
                root_z_drop_threshold_m=args.failure_root_z_threshold_m,
                consecutive_steps=args.failure_streak_steps,
            ),
        )
    finally:
        if video_recorder is not None:
            video_recorder.close()

    step_log_path = output_dir / "step_log.npz"
    summary_json_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary.csv"

    log.save_npz(step_log_path)
    summary = evaluate_tracking_benchmark_log(log, trajectory)
    summary.save_json(summary_json_path)
    summary.save_csv(summary_csv_path)

    print("step_log:", step_log_path)
    print("summary_json:", summary_json_path)
    print("summary_csv:", summary_csv_path)
    if video_path is not None and video_recorder is not None:
        print("video_frames:", video_recorder.frame_count)
        print("video_mp4:", video_path)
    if reference_video_path is not None:
        print("reference_video_mp4:", reference_video_path)
    if (
        args.record_mp4
        and args.record_compare_mp4
        and reference_video_path is not None
        and video_path is not None
    ):
        compare_video_path = _resolve_compare_video_path(output_dir, args.compare_video_path)
        compare_frames = combine_side_by_side_mp4(
            left_video_path=reference_video_path,
            right_video_path=video_path,
            output_path=compare_video_path,
            fps=int(video_fps if video_fps is not None else max(1, int(round(1.0 / adapter.control_dt)))),
            left_pad_start_frames=resolved_init_steps_for_compare,
            right_pad_start_frames=0,
        )
        print("compare_video_frames:", compare_frames)
        print("compare_video_mp4:", compare_video_path)
    print("num_steps:", summary.num_steps)
    print("duration_s:", round(summary.duration_s, 6))
    print("JointErrorMean:", round(summary.joint_error_mean, 6))
    print("LinkPosErrorAllMean:", round(summary.link_pos_error_all_mean, 6))
    print("LinkPosErrorUpperMean:", round(summary.link_pos_error_upper_mean, 6))
    print("LinkPosErrorLowerMean:", round(summary.link_pos_error_lower_mean, 6))
    print("SlipTimeRatio:", round(summary.slip_time_ratio, 6))
    print("ActionRateMean:", round(summary.action_rate_mean, 6))
    print("ArmJointErrorMean:", round(summary.arm_joint_error_mean, 6))
    print("HandEEPosErrorMean:", round(summary.hand_ee_pos_error_mean, 6))
    print("JointErrorFullMean:", round(summary.joint_error_full_mean, 6))
    print("RootVelXYMSE:", round(summary.root_vel_xy_mse, 6))
    print("RootVxMSE:", round(summary.root_vx_mse, 6))
    print("RootVyMSE:", round(summary.root_vy_mse, 6))
    print("RootYawRateErrorMean:", round(summary.root_yaw_rate_error_mean, 6))
    print("FailureEventCount:", summary.failure_event_count)
    print("FailureEventTimesS:", list(summary.failure_event_times_s))


def _build_adapter(
    *,
    policy_name: str,
    paths: FrameworkPaths,
    plant: UnifiedMujocoPlant,
    trajectory: UnifiedTrajectory,
    unified_trajectory_file: str,
    output_dir: Path,
    ctx_file: str | None,
    encoder_mode_id: int,
    twist_device: str,
) -> tuple[object, dict[str, str | int | float]]:
    if policy_name == "twist":
        mimic_sequence = build_twist_mimic_sequence_from_unified_trajectory(
            trajectory,
            target_dt=1.0 / 50.0,
        )
        adapter = TwistAdapter(
            plant,
            mimic_provider=SequenceMimicProvider(mimic_sequence, loop=False),
            device=twist_device,
        )
        return adapter, {
            "mimic_source": "UnifiedTrajectory",
            "twist_device": adapter.device_str,
        }

    if policy_name == "sonic":
        adapter = SonicAdapter(
            plant,
            token_source="encoder",
            unified_trajectory=trajectory,
            encoder_mode_id=encoder_mode_id,
        )
        return adapter, {
            "token_source": adapter.token_provider.name,
            "encoder_mode_id": adapter.encoder_mode_id,
        }

    if policy_name == "bfm_tracking":
        if ctx_file is not None:
            ctx_path = Path(ctx_file)
            if not ctx_path.exists():
                raise FileNotFoundError(ctx_path)
            print("Using precompiled tracking ctx:", ctx_path)
        else:
            ctx_path = output_dir / "tracking_ctx.pkl"
            print("Compiling tracking ctx from UnifiedTrajectory:", trajectory.motion_name)
            try:
                ctx = save_bfm_tracking_ctx_from_unified_trajectory(
                    trajectory,
                    ctx_path,
                    model_folder=paths.bfm_zero_model_folder,
                    device="cpu",
                )
                print("Compiled tracking ctx:", ctx_path)
                print("Compiled tracking ctx shape:", ctx.shape)
                extra_outputs: dict[str, str | int | float] = {
                    "tracking_ctx": str(ctx_path),
                    "tracking_ctx_shape": str(tuple(ctx.shape)),
                    "tracking_ctx_compiler": "current_python",
                }
            except ImportError as exc:
                missing_name = getattr(exc, "name", None) or "unknown module"
                print(
                    "Current Python is missing a BFM-Zero dependency while compiling ctx "
                    f"('{missing_name}'). Falling back to BFM-Zero .venv ..."
                )
                _compile_bfm_tracking_ctx_in_bfm_venv(
                    paths,
                    unified_trajectory_file=unified_trajectory_file,
                    output_path=ctx_path,
                )
                print("Compiled tracking ctx via BFM-Zero .venv:", ctx_path)
                extra_outputs = {
                    "tracking_ctx": str(ctx_path),
                    "tracking_ctx_compiler": "bfm_zero_venv",
                }
        adapter = BFMTrackingAdapter(
            plant,
            ctx_file=str(ctx_path),
        )
        if ctx_file is not None:
            extra_outputs = {
                "tracking_ctx": str(ctx_path),
                "tracking_ctx_compiler": "precompiled",
            }
        return adapter, extra_outputs

    if policy_name == "decoupled":
        semantic_sequence = build_decoupled_v2_sequence_from_unified_trajectory(trajectory)
        adapter = DecoupledAdapterV2(
            plant,
            use_waist_for_torso_rpy=True,
        )
        adapter.set_semantic_goal(
            target_upper_body_pose=semantic_sequence.target_upper_body_pose,
            navigate_cmd=semantic_sequence.navigate_cmd,
            base_height_command=semantic_sequence.base_height_command,
            target_time=semantic_sequence.time_s.tolist(),
            interpolation_garbage_collection_time=0.0,
        )
        return adapter, {
            "adapter_version": "v2",
            "semantic_source": "UnifiedTrajectory",
            "command_source": "root-derived heading-frame vx/vy/wz + root z",
            "semantic_frames": semantic_sequence.num_frames,
        }

    raise ValueError(f"Unsupported policy: {policy_name}")


def _compile_bfm_tracking_ctx_in_bfm_venv(
    paths: FrameworkPaths,
    *,
    unified_trajectory_file: str,
    output_path: Path,
) -> None:
    venv_python = Path(paths.bfm_zero_root) / ".venv" / "bin" / "python"
    if not venv_python.exists():
        raise FileNotFoundError(
            f"BFM-Zero venv python not found: {venv_python}"
        )

    compile_script = PROJECT_ROOT / "scripts" / "compile_bfm_tracking_ctx_from_unified_trajectory.py"
    cmd = [
        str(venv_python),
        str(compile_script),
        "--unified-trajectory-file",
        str(unified_trajectory_file),
        "--model-folder",
        str(paths.bfm_zero_model_folder),
        "--device",
        "cpu",
        "--output",
        str(output_path),
    ]
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        details = []
        if result.stdout.strip():
            details.append("stdout:\n" + result.stdout.strip())
        if result.stderr.strip():
            details.append("stderr:\n" + result.stderr.strip())
        joined = "\n\n".join(details) if details else "(no subprocess output)"
        raise RuntimeError(
            "Failed to compile BFM tracking ctx via BFM-Zero .venv.\n" + joined
        )


if __name__ == "__main__":
    main()

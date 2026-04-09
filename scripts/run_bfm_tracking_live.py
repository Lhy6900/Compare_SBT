from __future__ import annotations

import argparse
import sched
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import mujoco.viewer
import numpy as np

from compare_sbt import (
    UnifiedTrajectory,
    save_bfm_tracking_ctx_from_unified_trajectory,
)
from compare_sbt.adapters import BFMTrackingAdapter
from compare_sbt.baseline import FrameworkPaths
from compare_sbt.mujoco_plant import UnifiedMujocoPlant
from compare_sbt.runtime_config import (
    DEFAULT_BFM_TRACKING_LIVE_INIT_STEPS,
    DEFAULT_PASSIVE_SOURCE,
    DEFAULT_XML_SOURCE,
    PASSIVE_SOURCE_CHOICES,
    XML_SOURCE_CHOICES,
    resolve_passive_reference_xml,
    resolve_xml_path,
)


def _resolve_tracking_ctx_file(
    paths: FrameworkPaths,
    *,
    ctx_file: str | None,
    unified_trajectory_file: str | None,
) -> str | None:
    if ctx_file is not None and unified_trajectory_file is not None:
        raise ValueError("--ctx-file cannot be combined with --unified-trajectory-file")
    if unified_trajectory_file is None:
        return ctx_file

    trajectory = UnifiedTrajectory.load_npz(unified_trajectory_file)
    output_path = Path("/tmp") / f"{trajectory.motion_name}_ctx.pkl"
    print("Compiling tracking ctx from UnifiedTrajectory:", unified_trajectory_file)
    ctx = save_bfm_tracking_ctx_from_unified_trajectory(
        trajectory,
        output_path,
        model_folder=paths.bfm_zero_model_folder,
        device="cpu",
    )
    print("Compiled tracking ctx:", output_path)
    print("Compiled tracking ctx shape:", ctx.shape)
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--ctx-file", help="Override tracking ctx.pkl path.")
    parser.add_argument(
        "--unified-trajectory-file",
        help="Compile tracking ctx from UnifiedTrajectory NPZ, then run BFM tracking with it.",
    )
    parser.add_argument(
        "--bfm-latent-window",
        type=int,
        help="Override BFM tracking latent window_size (default from tracking task YAML).",
    )
    parser.add_argument(
        "--bfm-latent-gamma",
        type=float,
        help="Override BFM tracking latent gamma (default from tracking task YAML).",
    )
    parser.add_argument(
        "--init-steps",
        type=int,
        default=DEFAULT_BFM_TRACKING_LIVE_INIT_STEPS,
        help="Initialization interpolation steps before policy step_once.",
    )
    args = parser.parse_args()
    if args.init_steps < 0:
        raise ValueError("--init-steps must be non-negative")

    paths = FrameworkPaths()
    ctx_file = _resolve_tracking_ctx_file(
        paths,
        ctx_file=args.ctx_file,
        unified_trajectory_file=args.unified_trajectory_file,
    )
    plant = UnifiedMujocoPlant(xml_path=resolve_xml_path(paths, args.xml_source))
    passive_reference_xml = resolve_passive_reference_xml(paths, args.passive_source)
    if passive_reference_xml is not None:
        plant.copy_canonical_passive_from_xml(passive_reference_xml)
    adapter = BFMTrackingAdapter(
        plant,
        ctx_file=ctx_file,
        tracking_window_size_override=args.bfm_latent_window,
        tracking_gamma_override=args.bfm_latent_gamma,
    )
    passive_params = plant.get_canonical_passive_params()

    print("Loaded plant:", plant.xml_path)
    print("Passive source:", args.passive_source)
    if passive_reference_xml is not None:
        print("Passive reference XML:", passive_reference_xml)
    print("sim_dt:", plant.sim_timestep)
    print("control_substeps:", adapter.control_substeps)
    print("tracking ctx shape:", adapter.ctx.shape)
    print("tracking latent window_size:", adapter.window_size)
    print("tracking latent gamma:", round(adapter.gamma, 6))
    print("init_steps:", args.init_steps)
    if ctx_file is not None:
        print("tracking ctx file:", ctx_file)
    if args.unified_trajectory_file is not None:
        print("UnifiedTrajectory:", args.unified_trajectory_file)
    print("armature[:6]:", np.round(passive_params["armature"][:6], 6))
    print("damping[:6]:", np.round(passive_params["damping"][:6], 6))
    print("frictionloss[:6]:", np.round(passive_params["frictionloss"][:6], 6))
    print("Running BFMAdapter directly on compare_SBT UnifiedMujocoPlant.")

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

    step_count = 0
    start_wall = time.time()

    try:
        while viewer.is_running():
            def _tick() -> None:
                nonlocal step_count
                if step_count < args.init_steps:
                    # pass
                    adapter.step_init_once(do_step=True)
                else:
                    out = adapter.step_once(do_step=True)
                    if step_count % 100 == 0:
                        print(
                            f"step={step_count} "
                            f"q_norm={float(np.linalg.norm(out.q_des)):.4f} "
                            f"tau_max={float(np.max(np.abs(out.tau))):.3f} "
                            f"q_clip={out.num_q_clipped} "
                            f"tau_clip={out.num_tau_clipped}"
                        )
                step_count += 1

            scheduler.enterabs(next_run_time, 1, _tick)
            scheduler.run()
            next_run_time += adapter.control_dt

            # Match BFM viewer cadence (roughly 50 Hz control, 4*0.005 physics substeps).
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

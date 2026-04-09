from __future__ import annotations

import argparse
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
from compare_sbt.adapters import SequenceMimicProvider, TwistAdapter
from compare_sbt.baseline import FrameworkPaths
from compare_sbt.mujoco_plant import UnifiedMujocoPlant
from compare_sbt.reference_motion import build_twist_mimic_sequence_from_unified_trajectory
from compare_sbt.runtime_config import (
    DEFAULT_PASSIVE_SOURCE,
    DEFAULT_TWIST_DEVICE,
    DEFAULT_XML_SOURCE,
    PASSIVE_SOURCE_CHOICES,
    TWIST_MIMIC_SOURCE_CHOICES,
    XML_SOURCE_CHOICES,
    resolve_passive_reference_xml,
    resolve_xml_path,
)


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
    parser.add_argument(
        "--mimic-source",
        choices=TWIST_MIMIC_SOURCE_CHOICES,
        default=TWIST_MIMIC_SOURCE_CHOICES[0],
    )
    parser.add_argument("--mimic-file")
    parser.add_argument(
        "--unified-trajectory-file",
        help="Use UnifiedTrajectory NPZ as the source for TWIST mimic_obs.",
    )
    parser.add_argument(
        "--mimic-loop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Loop mimic sequence when using --mimic-source file.",
    )
    parser.add_argument("--device", default=DEFAULT_TWIST_DEVICE)
    parser.add_argument("--init-steps", type=int)
    args = parser.parse_args()

    if args.unified_trajectory_file is not None and (
        args.mimic_source == "file" or args.mimic_file is not None
    ):
        raise ValueError(
            "--unified-trajectory-file cannot be combined with --mimic-source file/--mimic-file"
        )
    if args.mimic_source == "file" and not args.mimic_file:
        raise ValueError("--mimic-file is required when --mimic-source file")

    paths = FrameworkPaths()
    plant = UnifiedMujocoPlant(xml_path=resolve_xml_path(paths, args.xml_source))
    passive_reference_xml = resolve_passive_reference_xml(paths, args.passive_source)
    if passive_reference_xml is not None:
        plant.copy_canonical_passive_from_xml(passive_reference_xml)

    if args.unified_trajectory_file is not None:
        trajectory = UnifiedTrajectory.load_npz(args.unified_trajectory_file)
        mimic_sequence = build_twist_mimic_sequence_from_unified_trajectory(
            trajectory,
            target_dt=1.0 / 50.0,
        )
        adapter = TwistAdapter(
            plant,
            mimic_provider=SequenceMimicProvider(mimic_sequence, loop=args.mimic_loop),
            device=args.device,
        )
        mimic_source_name = "unified_trajectory"
    else:
        adapter = TwistAdapter(
            plant,
            mimic_source=args.mimic_source,
            mimic_file=args.mimic_file,
            mimic_loop=args.mimic_loop,
            device=args.device,
        )
        mimic_source_name = adapter.mimic_provider.name
    passive_params = plant.get_canonical_passive_params()

    print("Loaded plant:", plant.xml_path)
    print("Passive source:", args.passive_source)
    if passive_reference_xml is not None:
        print("Passive reference XML:", passive_reference_xml)
    print("TWIST policy:", adapter.policy_jit_path)
    print("Mimic source:", mimic_source_name)
    if args.mimic_file is not None:
        print("Mimic file:", args.mimic_file)
    if args.unified_trajectory_file is not None:
        print("UnifiedTrajectory:", args.unified_trajectory_file)
    print("sim_dt:", plant.sim_timestep)
    print("control_substeps:", adapter.control_substeps)
    print("policy input dim:", adapter.spec.policy_input_dim)
    print("armature[:6]:", np.round(passive_params["armature"][:6], 6))
    print("damping[:6]:", np.round(passive_params["damping"][:6], 6))
    print("frictionloss[:6]:", np.round(passive_params["frictionloss"][:6], 6))
    print("Running TwistAdapter directly on compare_SBT UnifiedMujocoPlant.")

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
                        print(
                            f"step={step_count} "
                            f"action_max={float(np.max(np.abs(out.action_scaled))):.3f} "
                            f"q_norm={float(np.linalg.norm(out.q_des)):.4f} "
                            f"tau_max={float(np.max(np.abs(out.tau))):.3f} "
                            f"q_clip={out.num_q_clipped} "
                            f"tau_clip={out.num_tau_clipped}"
                        )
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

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

from compare_sbt import UnifiedTrajectory
from compare_sbt.adapters import SonicAdapter
from compare_sbt.baseline import FrameworkPaths
from compare_sbt.mujoco_plant import UnifiedMujocoPlant
from compare_sbt.runtime_config import (
    DEFAULT_PASSIVE_SOURCE,
    DEFAULT_SONIC_ENCODER_MODE_ID,
    DEFAULT_SONIC_TOKEN_SOURCE,
    DEFAULT_XML_SOURCE,
    PASSIVE_SOURCE_CHOICES,
    SONIC_TOKEN_SOURCE_CHOICES,
    XML_SOURCE_CHOICES,
    resolve_passive_reference_xml,
    resolve_xml_path,
)


def _load_token_file(path: str) -> np.ndarray:
    token_path = Path(path)
    if token_path.suffix == ".npy":
        arr = np.load(token_path)
        return np.asarray(arr, dtype=np.float64).reshape(-1)
    if token_path.suffix == ".npz":
        data = np.load(token_path)
        first_key = next(iter(data.files))
        return np.asarray(data[first_key], dtype=np.float64).reshape(-1)
    return np.asarray(np.loadtxt(token_path), dtype=np.float64).reshape(-1)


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
        "--token-source",
        choices=SONIC_TOKEN_SOURCE_CHOICES,
        default=DEFAULT_SONIC_TOKEN_SOURCE,
    )
    parser.add_argument("--token-file")
    parser.add_argument("--reference-motion-dir")
    parser.add_argument(
        "--unified-trajectory-file",
        help="Use UnifiedTrajectory NPZ as the encoder reference source for SONIC.",
    )
    parser.add_argument("--encoder-mode-id", type=int, default=DEFAULT_SONIC_ENCODER_MODE_ID)
    parser.add_argument("--init-steps", type=int)
    args = parser.parse_args()

    if args.unified_trajectory_file is not None and args.reference_motion_dir is not None:
        raise ValueError(
            "--unified-trajectory-file cannot be combined with --reference-motion-dir"
        )

    fixed_token = _load_token_file(args.token_file) if args.token_file else None
    trajectory = (
        UnifiedTrajectory.load_npz(args.unified_trajectory_file)
        if args.unified_trajectory_file is not None
        else None
    )

    paths = FrameworkPaths()
    plant = UnifiedMujocoPlant(xml_path=resolve_xml_path(paths, args.xml_source))
    passive_reference_xml = resolve_passive_reference_xml(paths, args.passive_source)
    if passive_reference_xml is not None:
        plant.copy_canonical_passive_from_xml(passive_reference_xml)
    adapter = SonicAdapter(
        plant,
        token_source=args.token_source,
        fixed_token=fixed_token,
        reference_motion_dir=args.reference_motion_dir,
        unified_trajectory=trajectory,
        encoder_mode_id=args.encoder_mode_id,
    )
    passive_params = plant.get_canonical_passive_params()

    print("Loaded plant:", plant.xml_path)
    print("Passive source:", args.passive_source)
    if passive_reference_xml is not None:
        print("Passive reference XML:", passive_reference_xml)
    print("Token source:", adapter.token_provider.name)
    if adapter.encoder_enabled:
        print("Encoder model:", adapter.encoder_onnx)
        if args.unified_trajectory_file is not None:
            print("UnifiedTrajectory:", args.unified_trajectory_file)
        else:
            print("Reference motion:", adapter.reference_motion_dir)
        print("Encoder mode:", adapter.encoder_mode_id)
    print("sim_dt:", plant.sim_timestep)
    print("control_substeps:", adapter.control_substeps)
    print("decoder input dim:", adapter.model_input_dim)
    print("armature[:6]:", np.round(passive_params["armature"][:6], 6))
    print("damping[:6]:", np.round(passive_params["damping"][:6], 6))
    print("frictionloss[:6]:", np.round(passive_params["frictionloss"][:6], 6))
    print("Running SONICAdapter directly on compare_SBT UnifiedMujocoPlant.")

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
                            f"token_norm={out.token_norm:.4f} "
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

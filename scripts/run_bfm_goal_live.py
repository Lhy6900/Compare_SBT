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

from compare_sbt.adapters import BFMGoalAdapter
from compare_sbt.baseline import FrameworkPaths
from compare_sbt.mujoco_plant import UnifiedMujocoPlant
from compare_sbt.runtime_config import (
    DEFAULT_BFM_GOAL_LIVE_INIT_STEPS,
    DEFAULT_PASSIVE_SOURCE,
    DEFAULT_XML_SOURCE,
    PASSIVE_SOURCE_CHOICES,
    XML_SOURCE_CHOICES,
    resolve_passive_reference_xml,
    resolve_xml_path,
)


def _select_goal(adapter: BFMGoalAdapter, *, goal_name: str | None, goal_index: int | None) -> None:
    if goal_name is not None and goal_index is not None:
        raise ValueError("Use either --goal-name or --goal-index, not both")
    if goal_name is not None:
        adapter.set_goal_name(goal_name)
    elif goal_index is not None:
        adapter.set_goal_index(goal_index)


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
    parser.add_argument("--goal-name")
    parser.add_argument("--goal-index", type=int)
    parser.add_argument("--list-goals", action="store_true")
    parser.add_argument("--cycle-goals-every", type=int)
    parser.add_argument("--init-steps", type=int, default=DEFAULT_BFM_GOAL_LIVE_INIT_STEPS)
    args = parser.parse_args()

    if args.cycle_goals_every is not None and args.cycle_goals_every <= 0:
        raise ValueError("--cycle-goals-every must be positive")
    if args.init_steps < 0:
        raise ValueError("--init-steps must be non-negative")

    paths = FrameworkPaths()
    plant = UnifiedMujocoPlant(xml_path=resolve_xml_path(paths, args.xml_source))
    passive_reference_xml = resolve_passive_reference_xml(paths, args.passive_source)
    if passive_reference_xml is not None:
        plant.copy_canonical_passive_from_xml(passive_reference_xml)
    adapter = BFMGoalAdapter(plant)
    passive_params = plant.get_canonical_passive_params()

    if args.list_goals:
        for idx, name in enumerate(adapter.get_goal_names()):
            print(f"{idx:02d}: {name}")
        return

    _select_goal(adapter, goal_name=args.goal_name, goal_index=args.goal_index)

    print("Loaded plant:", plant.xml_path)
    print("Passive source:", args.passive_source)
    if passive_reference_xml is not None:
        print("Passive reference XML:", passive_reference_xml)
    print("sim_dt:", plant.sim_timestep)
    print("control_substeps:", adapter.control_substeps)
    print("num_goals:", len(adapter.get_goal_names()))
    print("current_goal:", adapter.get_current_goal_name())
    print("model input dim:", adapter.model_input_dim)
    print("armature[:6]:", np.round(passive_params["armature"][:6], 6))
    print("damping[:6]:", np.round(passive_params["damping"][:6], 6))
    print("frictionloss[:6]:", np.round(passive_params["frictionloss"][:6], 6))
    print("Running BFMGoalAdapter directly on compare_SBT UnifiedMujocoPlant.")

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
                    adapter.step_init_once(do_step=True)
                else:
                    policy_step = step_count - args.init_steps
                    if (
                        args.cycle_goals_every is not None
                        and policy_step > 0
                        and policy_step % args.cycle_goals_every == 0
                    ):
                        new_goal = adapter.next_goal()
                        print(f"switch_goal step={step_count} goal={new_goal}")

                    out = adapter.step_once(do_step=True)
                    if step_count % 100 == 0:
                        print(
                            f"step={step_count} "
                            f"goal_idx={out.goal_index:02d} "
                            f"goal={out.goal_name} "
                            f"z_norm={out.goal_latent_norm:.4f} "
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

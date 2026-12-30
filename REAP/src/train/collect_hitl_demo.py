"""
Human Demo Collection for HITL Autonomous Parking.

Standalone program to collect human driving demonstrations before HITL RL
training begins.  Collected transitions are stored via ReplayMemory.push()
into the same disk format as RL rollout data (human_buffer_path/human/),
so Human Buffer and RL Buffer share identical data organization for
equal sampling during training.

Workflow
--------
  1.  Human drives the car via keyboard.
  2.  On each successful parking (Status.ARRIVED), the episode's transitions
      are pushed to human_memory (ReplayMemory format on disk).
  3.  On failure (collision / timeout / out-of-bound), the episode is
      discarded and the same scene is retried (or a new random scene).
  4.  Collection ends after *num_success* successful demos.

Usage
-----
    cd /path/to/ParkingWorld/REAP
    python -m src.train.collect_hitl_demo [--num_success N]

Keyboard controls:
    w  – Forward        s  – Backward
    a  – Steer left     d  – Steer right
"""

import sys
import os
import argparse
import random
import time

sys.path.append("../..")
sys.path.append("..")
sys.path.append(".")

import numpy as np

from src.agent.rl_agent.sac_agent import SACAgent
from src.train.scheduler import E2EModelManager
from src.train.hitl_scheduler import (
    SmoothKeyboardController,
    keyboard_to_raw_action,
    trajectory_to_action,
)
from src.interface.data_interface import DataInterface
from src.env.env import Environment
from src.config.configs_hitl import HitlTrainConfig
from src.reap_utils.vehicle_utils import Status
from src.train.hitl_visualizer import HitlVisualizer


def main():
    parser = argparse.ArgumentParser(
        description="Collect human demonstrations for HITL parking",
    )
    parser.add_argument(
        "--num_success", type=int, default=None,
        help="Number of successful demos to collect (default: config demo_episodes)",
    )
    parser.add_argument(
        "--save_failed", action="store_true",
        help="Also save transitions from failed episodes",
    )
    args = parser.parse_args()

    cfg = HitlTrainConfig()
    hitl_cfg = cfg.agent.hitl

    num_target = args.num_success or hitl_cfg.demo_episodes
    human_buffer_path = hitl_cfg.human_buffer_path or "."
    os.makedirs(human_buffer_path, exist_ok=True)

    print("=" * 60)
    print("  Human Demo Collection for HITL Parking")
    print("=" * 60)
    print(f"  Target successful demos : {num_target}")
    print(f"  Human buffer path       : {human_buffer_path}")
    print(f"  Save failed episodes    : {args.save_failed}")
    print(f"  Controls: W=forward  S=backward  A=left  D=right")
    print("=" * 60 + "\n")

    # ------ Setup ------
    rl_agent = SACAgent(cfg.agent, use_dropout=False)

    e2e_model_obj = E2EModelManager(
        train_param_cfg=cfg.param,
        rl_agent=rl_agent,
        rs_planner=None,
        checkpoint_path=cfg.agent.agent_ckpt,
    )

    data_interface_obj = DataInterface(
        agent_cfg=cfg.agent,
        val_save_video=cfg.agent.visualization.val_save_video,
        val_show_cv_image=cfg.agent.visualization.val_show_cv_image,
    )

    env_obj = Environment(
        env_cfg=cfg.env,
        bev_cfg=cfg.agent.bev,
        data_interface_obj=data_interface_obj,
        process_index=0,
    )

    wheel_base = cfg.env.simulator.vehicle.wheel_base
    step_length = cfg.env.action.step_length
    num_step = cfg.env.action.num_step

    max_steps = int(cfg.env.episode_finish.tolerant_time)
    viz = HitlVisualizer(max_steps=max_steps, window_name=HitlVisualizer.WINDOW_NAME)

    # 平滑键盘控制器（与 HITL 训练一致）
    smooth_controller = (
        SmoothKeyboardController(
            max_speed=hitl_cfg.human_speed_value,
            max_steer=hitl_cfg.human_steer_value,
            accel_speed=hitl_cfg.accel_speed,
            accel_steer=hitl_cfg.accel_steer,
            decay_release=hitl_cfg.decay_release,
            decay_opposite_factor=hitl_cfg.decay_opposite_factor,
        )
        if hitl_cfg.use_smooth_keyboard
        else None
    )

    # ------ Collection loop ------
    total_transitions_pushed = 0
    success_count = 0
    total_episodes = 0
    kb = None

    while success_count < num_target:
        total_episodes += 1
        scene_id = random.randint(0, cfg.env.simulator.scene_num - 1)
        obs = env_obj.reset(scene_id, total_episodes, use_rs_planner=False)
        e2e_model_obj.reset(total_episodes)

        viz.reset(
            env_obj.sim_toolkit_obj,
            episode_num=total_episodes,
            scene_id=int(scene_id),
        )

        if smooth_controller is not None:
            smooth_controller.reset()

        # Ensure human intervention is active on the current scene's keyboard
        cur_kb = env_obj.sim_toolkit_obj.keyboard_thread_obj
        cur_kb.set_human_intervention(True)
        kb = cur_kb

        done = False
        step_cnt = 0
        ep_reward = 0.0
        ep_transitions: list[tuple] = []

        print(
            f"\n  [Ep {total_episodes}] Scene {scene_id}  "
            f"({success_count}/{num_target} done) – start driving!"
        )

        while not done:
            kb.capture_keyboard()

            if smooth_controller is not None:
                raw_action = smooth_controller.get_action(kb)
            else:
                raw_action = keyboard_to_raw_action(
                    kb, hitl_cfg.human_steer_value, hitl_cfg.human_speed_value,
                )

            # Step only when human provides input (non-zero action)
            if np.allclose(raw_action, 0.0):
                viz.refresh(steer=0.0, speed=0.0)
                time.sleep(0.02)
                continue

            step_cnt += 1

            # Perception forward pass (needed for model, not for our viz)
            _, _, _, perception_info = (
                e2e_model_obj.parking_agent.get_parking_action(
                    obs, use_rs=False, use_random_action=False,
                    use_mean_action=True,
                )
            )

            next_obs, reward, done, info = env_obj.step(
                raw_action, target_predict_from_action=None, use_rs=False,
            )

            viz.update(step_type="human", steer=raw_action[0], speed=raw_action[1])

            state_list = info["state_list"]
            derived_action = trajectory_to_action(
                state_list[0], state_list[-1],
                wheel_base, step_length, num_step,
            )

            transition = (obs, derived_action, reward, done, next_obs, False)
            ep_transitions.append(transition)
            ep_reward += reward
            obs = next_obs

        # ------ Episode finished ------
        status = info.get("status", None)
        is_success = (status == Status.ARRIVED)

        if is_success:
            success_count += 1
            # Push to human_memory (ReplayMemory disk format, same as RL buffer)
            for t in ep_transitions:
                e2e_model_obj.parking_agent.push_human_memory(t)
            total_transitions_pushed += len(ep_transitions)

            print(
                f"  [Ep {total_episodes}] SUCCEEDED  "
                f"reward={ep_reward:.2f}  steps={step_cnt}  "
                f"progress={success_count}/{num_target}  "
                f"total_transitions={total_transitions_pushed}"
            )
        else:
            status_name = status.name if status else "unknown"
            if args.save_failed:
                for t in ep_transitions:
                    e2e_model_obj.parking_agent.push_human_memory(t)
                total_transitions_pushed += len(ep_transitions)
            print(
                f"  [Ep {total_episodes}] FAILED ({status_name})  "
                f"reward={ep_reward:.2f}  steps={step_cnt}"
            )

    viz.close()

    human_mem = e2e_model_obj.parking_agent.agent.human_memory
    final_count = len(human_mem) if human_mem else total_transitions_pushed

    print(f"\n{'=' * 60}")
    print(f"  Demo collection complete!")
    print(f"  Successful demos   : {success_count}")
    print(f"  Total episodes     : {total_episodes}")
    print(f"  Total transitions  : {final_count}")
    print(f"  Stored in          : {human_buffer_path}/human/ (ReplayMemory format)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()

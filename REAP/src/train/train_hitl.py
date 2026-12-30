"""
Human-in-the-Loop (HITL) RL Training Entry Point.

Training flow:
  1. Load pre-trained SAC model (SAC_11699_disturb.pt)
  2. Freeze perception networks, only train RL networks
  3. Human Buffer: loads from human_buffer_path/human/ (ReplayMemory disk format,
     same as RL buffer). Optionally migrate old human_demos.pkl via --demo_file.
  4. HITL training loop:
     - RL agent controls by default
     - Double-press 'p' (within 1.5s) to toggle human intervention (WASD to control vehicle)
     - Human transitions -> Human Buffer only
     - RL transitions -> RL Buffer only
     - RLPD-style sampling: 50% from each buffer per gradient update
     - On successful parking during human intervention, auto-advances
       to the next episode
Demo collection is handled by the separate script ``collect_hitl_demo.py``.

Usage:
    cd /path/to/ParkingWorld/REAP

    # Collect demos first (stored to human_buffer_path/human/ in ReplayMemory format)
    python -m src.train.collect_hitl_demo --num_success 5

    # Then train (Human Buffer auto-loads from human_buffer_path/human/)
    python -m src.train.train_hitl
    # 默认先打开 http://127.0.0.1:8765 在 BEV 上选择可训练车位，按 ESC 确认后再开始训练
    # python -m src.train.train_hitl --skip_slot_picker  # 跳过网页选位，改用 --selected_slot_num 随机抽样

    # Optional: migrate old human_demos.pkl into Human Buffer
    python -m src.train.train_hitl --demo_file /path/to/human_demos.pkl

Keyboard controls during training:
    p p - Double-press P (within ~1.5s) to toggle human intervention mode
    w   - Forward
    s   - Backward
    a   - Steer left
    d   - Steer right
    Bottom strip on "HITL Parking": Spe Lim / Ste Lim show numbers only on the right; drag only in HUMAN mode.
"""

import sys
import os
import argparse
import pickle
import random
import json
import time

sys.path.append("../..")
sys.path.append("..")
sys.path.append(".")

from src.agent.rl_agent.sac_agent import SACAgent
from src.train.scheduler import E2EModelManager, LogManager
from src.train.hitl_scheduler import HitlEpisodeManager
from src.interface.data_interface import DataInterface
from src.env.env import Environment
from src.config.configs_hitl import HitlTrainConfig


def load_demo_transitions(demo_path: str, e2e_model_obj: E2EModelManager) -> int:
    """Load demo transitions from pickle into the Human Buffer only."""

    if not os.path.exists(demo_path):
        print(f"[HITL] Demo file not found: {demo_path}")
        return 0

    with open(demo_path, "rb") as f:
        transitions = pickle.load(f)

    count = 0
    for t in transitions:
        e2e_model_obj.parking_agent.push_human_memory(t)
        count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description="HITL RL Training for Autonomous Parking")
    parser.add_argument(
        "--demo_file", type=str, default=None,
        help="Path to human_demos.pkl from collect_hitl_demo.py",
    )
    parser.add_argument(
        "--selected_slot_num", type=int, default=None,
        help="选定的车位数（初步验证用）：从多场景所有车位中随机选该数量，后续 episode 仅围绕这些车位",
    )
    parser.add_argument(
        "--skip_slot_picker", action="store_true",
        help="跳过网页车位选择（改用 --selected_slot_num 随机抽样；二者皆无时为全场景随机目标）",
    )
    args = parser.parse_args()

    cfg = HitlTrainConfig()

    print("=" * 60)
    print("  HITL Autonomous Parking RL Training")
    print("=" * 60)
    print(f"  Checkpoint            : {cfg.agent.agent_ckpt}")
    print(f"  HITL enabled          : {cfg.agent.hitl.enabled}")
    print(f"  RL buffer max         : {cfg.agent.replay_buffer.memory_size}")
    print(f"  Human buffer max      : {cfg.agent.hitl.human_buffer_size}")
    print(f"  Human sample ratio    : {cfg.agent.hitl.human_sample_ratio}")
    print(f"  RS guidance           : {cfg.agent.reed_sheeps.use_rs}")
    print(f"  Freeze perception     : {cfg.agent.off_policy_config.freeze_perception}")
    off = cfg.agent.off_policy_config
    print(
        f"  Freeze actor BEV/target/bev_enc : "
        f"{getattr(off, 'freeze_actor_bev_head', False)}/"
        f"{getattr(off, 'freeze_actor_target_selector', False)}/"
        f"{getattr(off, 'freeze_actor_bev_feature_encoder', False)}"
    )
    print(
        f"  Actor encoder-only fwd : "
        f"{getattr(cfg.agent.actor_nn, 'actor_perception_encoder_only_forward', False)}"
    )
    print(f"  SAC save every        : {cfg.param.model_save_item_times} episodes")
    print(f"  Scenes                : {cfg.env.simulator.scene_name_list}")
    _sel = getattr(cfg.agent.hitl, "selected_slot_num", None) or args.selected_slot_num
    if _sel is not None:
        print(f"  Selected slot num     : {_sel} (初步验证模式：仅使用选定车位)")
    print("=" * 60)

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

    # ====== Human Buffer: auto-loads from human_buffer_path/human/ (ReplayMemory format) ======
    human_mem = e2e_model_obj.parking_agent.agent.human_memory
    if human_mem:
        print(f"\n[HITL] Human buffer: {len(human_mem)} transitions (from {cfg.agent.hitl.human_buffer_path or cfg.agent.replay_buffer.replay_memory_path}/human/)")
    else:
        print("\n[HITL] Human buffer: empty (run collect_hitl_demo first)")

    # Optional: migrate old human_demos.pkl into Human Buffer (backward compatibility)
    demo_path = args.demo_file
    if demo_path and os.path.exists(demo_path):
        n = load_demo_transitions(demo_path, e2e_model_obj)
        print(f"[HITL] Migrated {n} transitions from {demo_path}")
        if human_mem:
            print(f"[HITL] Human buffer now: {len(human_mem)} transitions")

    print(f"[HITL] RL buffer   : {len(e2e_model_obj.parking_agent.agent.standard_memory)} transitions")

    # 车位列表：默认在网页 BEV 同区域点选（按 Enter 确认）；--skip_slot_picker 时用随机抽样
    selected_slots = None
    hitl_log_for_picker = None
    if not args.skip_slot_picker:
        from src.train.hitl_dashboard.state_hub import hub as hitl_hub
        from src.train.hitl_slot_picker import build_slot_selection_payload_from_env

        # 与训练共用同一 log/exp/sac_xxx，便于车选确认时写入合成 BEV 图
        hitl_log_for_picker = LogManager(cfg)
        hitl_hub.set_slot_picker_save_dir(hitl_log_for_picker.save_path)

        picker_payload = build_slot_selection_payload_from_env(env_obj)
        hitl_hub.begin_slot_picker(picker_payload)
        try:
            from src.train.hitl_dashboard import start_dashboard
            start_dashboard(port=8765)
        except Exception as _e:
            print(f"[HITL Dashboard] 启动失败: {_e}")
            sys.exit(1)
        time.sleep(0.45)
        print("\n[HITL] 请在浏览器打开 http://127.0.0.1:8765 ，在 BEV 区域完成车位选择，按 Enter 确认后开始训练。\n")
        selected_slots = hitl_hub.wait_slot_picker_result()
        if not selected_slots:
            print("[HITL] 错误：未收到有效车位选择（浏览器需完成确认）。")
            sys.exit(1)
        print(f"[HITL] 已确认 {len(selected_slots)} 个可训练目标车位。")
        for sid, sim_tk in enumerate(env_obj.sim_toolkit_obj_list):
            chosen = [idx for (s, idx) in selected_slots if s == sid]
            if chosen:
                print(f"[HITL] scene {sid}: 训练用 slot_index={chosen}")
    else:
        selected_slot_num = (
            args.selected_slot_num
            if args.selected_slot_num is not None
            else getattr(cfg.agent.hitl, "selected_slot_num", None)
        )
        if selected_slot_num is not None and selected_slot_num > 0:
            all_slots = env_obj.collect_all_slots()
            total_slots = len(all_slots)
            num_select = min(selected_slot_num, total_slots)
            random.seed(int(time.time() * 1000) + os.getpid())
            selected_slots = random.sample(all_slots, num_select)
            for sid, sim_tk in enumerate(env_obj.sim_toolkit_obj_list):
                valid = sim_tk.bev_obj.get_valid_slot_indices()
                chosen = [idx for (s, idx) in selected_slots if s == sid]
                print(f"[HITL] scene {sid}: 有效 slot_index={valid}, 随机选中={chosen}")

    if selected_slots:
        from src.train.hitl_dashboard.state_hub import hub as hitl_hub
        from src.train.hitl_slot_picker import build_slot_selection_payload_from_env

        if not args.skip_slot_picker:
            hitl_hub.set_training_slot_map(picker_payload, selected_slots)
        else:
            hitl_hub.set_training_slot_map(
                build_slot_selection_payload_from_env(env_obj), selected_slots
            )

    episode_manager = HitlEpisodeManager(
        cfg=cfg, e2e_model_obj=e2e_model_obj,
        data_interface_obj=data_interface_obj, env_obj=env_obj,
        step_num_init=cfg.agent.step_num_init, use_log=True,
        selected_slots=selected_slots,
        log_obj=hitl_log_for_picker,
    )

    if getattr(cfg.agent.hitl, "use_human_limit_trackbars", True):
        print(
            "  [HITL] Spe Lim / Ste Lim：右侧仅数值、转角为角度制刻度，仅 HUMAN 模式可拖；"
            "与 action_space 物理上限一致"
        )
        if not getattr(cfg.agent.hitl, "show_opencv_window", False):
            print(
                "  [HITL] 未启用 OpenCV 窗口；BEV 与上限条在网页仪表盘（默认 http://127.0.0.1:8765）"
            )

    log_dir = episode_manager.log_obj.save_path if episode_manager.log_obj else None
    if log_dir:
        print(f"\n[HITL] 日志目录: {log_dir}\n")

    # 若选定了车位，将 selected_slots_for_test.json 保存到 sac 目录供测试使用
    if selected_slots is not None and log_dir is not None:
        scene_path_list = cfg.env.simulator.scene_name_list
        slots_for_test = [
            {
                "scene_id": scene_id,
                "slot_index": slot_idx,
                "scene_path": scene_path_list[scene_id] if scene_id < len(scene_path_list) else "",
                "slot_name": env_obj.sim_toolkit_obj_list[scene_id].bev_obj.index2name.get(slot_idx, "?"),
            }
            for scene_id, slot_idx in selected_slots
        ]
        slots_json_path = os.path.join(log_dir, "selected_slots_for_test.json")
        with open(slots_json_path, "w", encoding="utf-8") as f:
            json.dump(slots_for_test, f, indent=2, ensure_ascii=False)
        print(f"[HITL] 选定 {len(selected_slots)} 个车位，已保存到 {slots_json_path}")

    # 网页仪表盘：车位选择阶段已启动；若跳过车选则在此启动
    if args.skip_slot_picker:
        try:
            from src.train.hitl_dashboard import start_dashboard
            start_dashboard(port=8765)
        except Exception as _e:
            print(f"[HITL Dashboard] 启动失败: {_e}（训练继续）")

    try:
        for episode in range(cfg.agent.start_epoch, cfg.param.train_episode):
            print("==============================================================")
            print(f"episode {episode}")
            episode_manager.reset(episode, use_rs_planner=False)
            episode_manager.run()

            if (episode + 1) % 100 == 0:
                print(f"\n--- Episode {episode + 1} Summary ---")
                human_mem = e2e_model_obj.parking_agent.agent.human_memory
                if human_mem:
                    print(f"  Human buffer size        : {len(human_mem)}")
                print(f"  RL buffer size           : {len(e2e_model_obj.parking_agent.agent.standard_memory)}")
                print("---\n")
    finally:
        episode_manager.close_ui()

    print("\n[HITL] Training finished!")


if __name__ == "__main__":
    main()

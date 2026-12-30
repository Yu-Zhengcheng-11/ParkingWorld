"""
模型性能评估脚本
支持数值评估和可视化两种模式

支持在 HITL 训练选定的相同车位上评估：通过 --slots_json 指定 selected_slots_for_test.json 路径，
测试脚本将按该文件中的 (scene_id, slot_index) 依次/循环在这些车位上评估。

支持 --other_slots_only：传入 slots_json 时，仅在相同场景的「非训练车位」上评估，用于测试模型泛化。

支持 ``--save_q_priv_snapshot_dir``：评估时若在 1.5s 内连按两次 **T**（与 HITL 暂停相同），进程暂停并保存当前 critic 用的特权 BEV（``occ_2d`` / ``psd_2d`` / ``target_gt``）到该目录及 ``*_meta.json``，同时保存第三视角 ``*_third_pers.png``；再次双按 **T** 恢复。

支持 ``--save_third_person_video_dir``：每个 episode 将第三视角观测顺序写入 ``episode_XXXXX.mp4``（默认帧率与仿真 ``render_frame_rate`` 一致，可用 ``--third_person_video_fps`` 覆盖）。

评估脚本会默认打开第三视角（``third_pers_flag`` + 关闭 ``minimal_training_observation``），并在**仅第三视角渲染**路径使用自车 3DGS PLY（``eval_third_person_ego_gs_ply``）；``eval_third_person_slot_follow_ego`` 为 True 时在 reset 设第三相机起始位，运行中用 **W/S/A/D/E/F** 平移与升降，**每帧朝向目标车位**，第三图不叠 CAM 标注；不改变环视 CAM；训练入口不使用本文件，行为不变。
"""
import sys
import os
import json
import random
import numpy as np
import torch
sys.path.append("../..")
sys.path.append("..")
sys.path.append(".")

from src.agent.rl_agent.ppo_agent import PPOAgent
from src.agent.rl_agent.sac_agent import SACAgent
from src.agent.rs_planner.rs_planner import RsPlanner

from src.train.scheduler import E2EModelManager, EpisodeManagerSingleThread
from src.interface.data_interface import DataInterface
from src.env.env import Environment
from src.config.configs import TrainConfig
from src.reap_utils.planning_utils import EgoPlanningTask
import argparse


def load_selected_slots_from_json(path: str):
    """
    从 selected_slots_for_test.json 加载选定车位列表。
    返回 [(scene_id, slot_index), ...] 或 None（文件不存在或为空时）。
    """
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"[eval] 无法解析 slots JSON: {e}")
        return None
    if not isinstance(data, list) or len(data) == 0:
        return None
    result = []
    for item in data:
        if isinstance(item, dict) and "scene_id" in item and "slot_index" in item:
            result.append((int(item["scene_id"]), int(item["slot_index"])))
    return result if result else None


def compute_other_slots(env_obj, training_slots):
    """
    根据训练车位列表，计算同场景下的「非训练车位」列表。
    用于 --other_slots_only 模式：在相同场景中随机选取其他车位评估，不评估训练车位。
    返回 [(scene_id, slot_index), ...]，若无其他车位则返回空列表。
    """
    if not training_slots:
        return []
    training_set = set(training_slots)
    unique_scene_ids = sorted(set(s for s, _ in training_slots))
    env_obj.ensure_sim_toolkits_loaded()
    other_slots = []
    for scene_id in unique_scene_ids:
        if scene_id >= len(env_obj.sim_toolkit_obj_list):
            continue
        valid = env_obj.sim_toolkit_obj_list[scene_id].bev_obj.get_valid_slot_indices()
        training_indices = {idx for (s, idx) in training_slots if s == scene_id}
        for si in valid:
            if si not in training_indices:
                other_slots.append((scene_id, si))
    return other_slots


def _enable_third_person_for_eval_rviz(env_obj):
    """仅 ``evaluate_model`` 使用：打开第三视角开关，使仿真循环发布 ``/third_pers``（不改 Interface 类默认值，训练不受影响）。"""
    if getattr(env_obj, "sim_toolkit_obj_list", None):
        for st in env_obj.sim_toolkit_obj_list:
            if st is not None and getattr(st, "sim_toolkit_interface_obj", None) is not None:
                st.sim_toolkit_interface_obj.third_pers_flag = True
    if env_obj.sim_toolkit_obj is not None and getattr(
        env_obj.sim_toolkit_obj, "sim_toolkit_interface_obj", None
    ) is not None:
        env_obj.sim_toolkit_obj.sim_toolkit_interface_obj.third_pers_flag = True


class FixedSlotsEpisodeManager(EpisodeManagerSingleThread):
    """评估用：在指定的 (scene_id, slot_index) 车位上 reset。
    slot_sampling: "round_robin" 按 episode 轮询；"random" 每次随机选取。"""

    def __init__(self, cfg, e2e_model_obj, data_interface_obj, env_obj, step_num_init=0, use_log=False,
                 selected_slots=None, slot_sampling="round_robin"):
        super().__init__(cfg, e2e_model_obj, data_interface_obj, env_obj, step_num_init, use_log)
        self._selected_slots = selected_slots
        self._slot_sampling = slot_sampling

    def reset(self, episode_num, use_rs_planner=False, reset_mode="random"):
        if self._selected_slots is not None and len(self._selected_slots) > 0:
            if self._slot_sampling == "random":
                idx = random.randint(0, len(self._selected_slots) - 1)
            else:
                idx = episode_num % len(self._selected_slots)
            scene_id, target_index = self._selected_slots[idx]
            self.episode_num = episode_num
            self.scene_id = int(scene_id)
            self.obs = self.env_obj.reset(
                self.scene_id, episode_num,
                use_rs_planner=use_rs_planner, reset_mode=reset_mode,
                target_index=int(target_index),
            )
            self.e2e_model_obj.reset(episode_num)
            if self.log_obj is not None:
                self.log_obj.reset(episode_num, step_num=self.step_num)
            self.rs_obj.reset()
            self.done = False
            self.info = None
            self.episode_rewards = 0
            self.episode_reward_li = []
            self.rs_obj.use_rs_adjust(episode_num)
            self.success_flag = 0
            self.collision_flag = 0
            self.timeout_flag = 0
            self.boundary_crossing = 0
            self.rs_drop_rate = self.rs_obj.get_drop_rate(episode_num)
            self.target_input_predict_obj = EgoPlanningTask(
                action_cfg=self.cfg.env.action, vehicle_cfg=self.cfg.env.simulator.vehicle
            )
            if self.cfg.agent.replay_buffer.use_success_memory or self.cfg.agent.replay_buffer.use_success_wo_collision_memory:
                self.memory_buffer = []
        else:
            super().reset(episode_num, use_rs_planner=use_rs_planner, reset_mode=reset_mode)


def evaluate_model(
    checkpoint_path: str,
    num_episodes: int = 16,
    use_rs: bool = False,
    visualize: bool = True,
    save_video: bool = False,
    save_parking_trajectory: bool = False,
    trajectory_save_dir: str = None,
    save_perception: bool = False,
    save_perception_dir: str = None,
    slots_json: str = None,
    other_slots_only: bool = False,
    seed: int = None,
    save_q_priv_snapshot_dir: str = None,
    save_third_person_video_dir: str = None,
    third_person_video_fps: float = None,
):
    """
    评估模型性能
    
    注意：测试时默认禁用RS规划器，因为RS使用了仿真器中的特权信息（privileged information），
    这些信息在真实环境中是不可用的。如果启用use_rs，仅用于对比实验。
    
    Args:
        checkpoint_path: 模型权重文件路径
        num_episodes: 评估的episode数量
        use_rs: 是否使用RS规划器辅助（默认False，因为RS使用特权信息）
        visualize: 是否开启可视化（OpenCV窗口）
        save_video: 是否保存视频
        save_parking_trajectory: 是否保存泊车过程轨迹数据
        trajectory_save_dir: 轨迹数据保存目录
        save_perception: 是否在每个episode开始时保存组合感知预测图和IPM图
        save_perception_dir: 感知图保存根目录（每个episode一个子文件夹）
        slots_json: HITL 选定车位 JSON 路径，在相同车位上评估（与 train_hitl --selected_slot_num 保存的文件一致）
        other_slots_only: 与 slots_json 同用；在相同场景的「非训练车位」上评估，不测量训练车位（测试泛化）
        seed: 基种子；每个 episode 在 reset 前对 random/np 使用 seed+episode_num，保证各 episode 起始位姿在多次运行、多模型对比时一致
        save_q_priv_snapshot_dir: 若指定目录，评估中双按 T 暂停时保存 s_priv（npz）与第三视角 PNG；详见模块文档
        save_third_person_video_dir: 若指定目录，每个 episode 保存第三视角 MP4（``episode_{idx:05d}.mp4``）
        third_person_video_fps: 第三视角视频帧率；默认 None 时使用仿真 ``render_frame_rate``

    说明：本入口会打开第三视角 ROS 发布（/third_pers），仅影响通过本脚本启动的评估进程。
    """
    # PyTorch：仅开头设一次（权重加载与推理）。不在此设 random/np，避免初始化消耗 random 与每 episode 独立 seed 混用。
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"随机种子: {seed}（每 episode reset 前对 random/np 设 seed+episode，保证各步起始位姿一致）")

    print("=" * 60)
    print("模型性能评估")
    print("=" * 60)
    print(f"模型路径: {checkpoint_path}")
    print(f"评估Episodes: {num_episodes}")
    print(f"使用RS规划器: {use_rs}")
    if use_rs:
        print("⚠️  警告: RS规划器使用特权信息，测试结果不能代表真实环境性能")
    else:
        print("✓  RS规划器已禁用（符合真实环境条件）")
    print(f"可视化: {visualize}")
    print(f"保存视频: {save_video}")
    print(f"保存泊车轨迹: {save_parking_trajectory}")
    if save_parking_trajectory:
        if trajectory_save_dir is None:
            trajectory_save_dir = os.path.join(os.path.dirname(checkpoint_path), "parking_trajectories")
        print(f"轨迹保存目录: {trajectory_save_dir}")
    print(f"保存感知快照: {save_perception}")
    if save_perception:
        if save_perception_dir is None:
            save_perception_dir = os.path.join(os.path.dirname(checkpoint_path), "eval_perception_snapshots")
        os.makedirs(save_perception_dir, exist_ok=True)
        print(f"感知快照保存目录: {save_perception_dir}")
    if slots_json:
        if other_slots_only:
            print(f"指定车位列表: {slots_json}（仅评估同场景的非训练车位，不测量训练车位）")
        else:
            print(f"指定车位列表: {slots_json}（将在 HITL 选定的训练车位上评估）")
    elif other_slots_only:
        print("[eval] 警告：--other_slots_only 需配合 --slots_json 使用，已忽略")
        other_slots_only = False
    if save_q_priv_snapshot_dir:
        os.makedirs(save_q_priv_snapshot_dir, exist_ok=True)
        print(f"Q 特权快照目录: {save_q_priv_snapshot_dir}（评估中双按 T 暂停时写入 npz + meta + 第三视角图）")
    if save_third_person_video_dir:
        os.makedirs(save_third_person_video_dir, exist_ok=True)
        fps_note = (
            f"{third_person_video_fps} fps"
            if third_person_video_fps is not None
            else "与仿真 render_frame_rate 一致"
        )
        print(f"第三视角视频目录: {save_third_person_video_dir}（每 episode 一个 mp4，帧率: {fps_note}）")
    print("=" * 60)
    
    # 检查模型文件是否存在
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"模型文件不存在: {checkpoint_path}")
    
    # 创建配置
    cfg = TrainConfig()

    # 评估专用：保证主循环调用 third_pers_func 并发布 /third_pers（训练使用独立 TrainConfig，不受此处影响）
    cfg.env.simulator.minimal_training_observation = False
    # 仅第三视角渲染：如需叠加自车 3DGS 模型，可指定本地 .ply 路径（留空则仅渲染场景）
    cfg.env.eval_third_person_ego_gs_ply = ""
    cfg.env.eval_third_person_slot_follow_ego = True

    # 设置模型路径
    cfg.agent.agent_ckpt = checkpoint_path
    
    # 评估模式配置
    cfg.env.collision.collide_stop = True  # 碰撞后停止
    cfg.agent.action.use_experience_mean_action = True  # True: 均值; False: 采样
    cfg.env.episode_finish.arrive_percentage = 0.75  # 到达阈值
    
    # 可视化配置
    cfg.agent.visualization.val_show_cv_image = visualize
    cfg.agent.visualization.val_save_video = save_video
    
    # RS规划器配置
    # 注意：测试时应该禁用RS，因为RS使用特权信息
    # 这里保留use_rs参数仅用于对比实验
    cfg.agent.reed_sheeps.use_rs = use_rs
    
    # 创建RL Agent
    if cfg.agent.policy_type == "sac":
        rl_agent = SACAgent(cfg.agent, use_dropout=False)
    elif cfg.agent.policy_type == "ppo":
        rl_agent = PPOAgent(cfg.agent, use_dropout=False)
    else:
        raise NotImplementedError(f"不支持的策略类型: {cfg.agent.policy_type}")
    
    # 创建 RS 规划器（仅在 use_rs=True 时创建，但测试时建议禁用）
    rs_planner = None
    if use_rs:
        rs_planner = RsPlanner(
            step_ratio=cfg.env.action.step_length * cfg.env.action.num_step * cfg.env.action.valid_speed[1],
            zuni=cfg.agent.reed_sheeps.rs_zuni
        )
    
    # 创建 E2E 模型管理器
    e2e_model_obj = E2EModelManager(
        train_param_cfg=cfg.param,
        rl_agent=rl_agent,
        rs_planner=rs_planner,
        checkpoint_path=checkpoint_path
    )
    
    # 创建数据接口
    data_interface_obj = DataInterface(
        agent_cfg=cfg.agent,
        val_save_video=save_video,
        val_show_cv_image=visualize,
    )
    
    # 创建环境
    env_obj = Environment(
        env_cfg=cfg.env,
        bev_cfg=cfg.agent.bev,
        data_interface_obj=data_interface_obj
    )

    # 若指定 slots_json，则在 HITL 选定的车位上评估；或 --other_slots_only 时在同场景非训练车位上评估
    training_slots = load_selected_slots_from_json(slots_json) if slots_json else None
    selected_slots = None
    slot_sampling = "round_robin"
    if training_slots is not None:
        if other_slots_only:
            selected_slots = compute_other_slots(env_obj, training_slots)
            if not selected_slots:
                print("[eval] 警告：同场景下无其他有效车位，回退到全场景随机评估")
                episode_obj = EpisodeManagerSingleThread(
                    cfg, e2e_model_obj, data_interface_obj, env_obj=env_obj,
                    step_num_init=cfg.agent.step_num_init, use_log=False
                )
            else:
                slot_sampling = "random"
                episode_obj = FixedSlotsEpisodeManager(
                    cfg, e2e_model_obj, data_interface_obj, env_obj=env_obj,
                    step_num_init=cfg.agent.step_num_init, use_log=False,
                    selected_slots=selected_slots, slot_sampling=slot_sampling,
                )
                print(f"[eval] 使用 {len(selected_slots)} 个非训练车位（排除 {len(training_slots)} 个训练车位），随机选取")
        else:
            selected_slots = training_slots
            episode_obj = FixedSlotsEpisodeManager(
                cfg, e2e_model_obj, data_interface_obj, env_obj=env_obj,
                step_num_init=cfg.agent.step_num_init, use_log=False,
                selected_slots=selected_slots, slot_sampling=slot_sampling,
            )
            print(f"[eval] 使用 {len(selected_slots)} 个训练车位，按 episode 轮询")
    else:
        episode_obj = EpisodeManagerSingleThread(
            cfg, e2e_model_obj, data_interface_obj, env_obj=env_obj,
            step_num_init=cfg.agent.step_num_init, use_log=False
        )
    
    # 开始评估
    print("\n开始评估...")
    print("-" * 60)
    print(
        "[eval] 第三视角已默认开启：RViz → Add → By topic → /third_pers → sensor_msgs/Image"
    )

    for episode_num in range(num_episodes):
        # 每个 episode 的 reset 前单独设 random/np，使 episode i 的起始位姿只由 (seed, i) 决定，
        # 与前面 episode 里 while 采样次数、evaluate 步数无关；多模型对比时同 seed 同 episode 位姿一致。
        if seed is not None:
            ep_seed = seed + episode_num
            random.seed(ep_seed)
            np.random.seed(ep_seed)

        # 根据 use_rs 参数决定是否启用 RS 规划器
        # 注意：如果 use_rs=True，RS 规划器会使用特权信息，测试结果不能代表真实环境性能
        episode_obj.reset(episode_num, use_rs_planner=use_rs)
        _enable_third_person_for_eval_rviz(env_obj)
        episode_obj.evaluate(
            save_parking_trajectory=save_parking_trajectory,
            trajectory_save_dir=trajectory_save_dir,
            save_perception=save_perception,
            save_perception_dir=save_perception_dir,
            save_q_priv_snapshot_dir=save_q_priv_snapshot_dir,
            save_third_person_video_dir=save_third_person_video_dir,
            third_person_video_fps=third_person_video_fps,
        )
        
        # 每10个episode打印一次进度
        if (episode_num + 1) % 10 == 0:
            metrics = episode_obj.metric_obj.get_metric()
            print(f"\n已完成 {episode_num + 1}/{num_episodes} episodes")
            for key, val in metrics.items():
                if key.find("NGS") != -1 or key.find("AST") != -1:
                    print(f"  {key}: {val:.2f}")
                else:
                    print(f"  {key}: {val*100:.2f}%")
            print("-" * 60)
    
    # 打印最终统计结果
    print("\n" + "=" * 60)
    print("最终评估结果")
    print("=" * 60)
    final_metrics = episode_obj.metric_obj.get_metric()
    for key, val in final_metrics.items():
        if key.find("NGS") != -1 or key.find("AST") != -1:
            print(f"{key}: {val:.2f}")
        else:
            print(f"{key}: {val*100:.2f}%")
    print("=" * 60)
    
    return final_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="评估训练好的模型性能")
    from src.meta_config import MetaConfig
    _default_ckpt = os.path.join(MetaConfig().parent_project_dir, "pretrained_model", "e2e", "SAC.pt")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=_default_ckpt,
        help="模型权重文件路径"
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=200,
        help="评估的episode数量（默认: 200）"
    )
    parser.add_argument(
        "--use_rs",
        action="store_true",
        help="是否使用RS规划器辅助（默认False，因为RS使用特权信息，测试时建议禁用）"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=True,
        help="是否开启可视化（OpenCV窗口，默认开启）"
    )
    parser.add_argument(
        "--no_visualize",
        action="store_true",
        help="关闭可视化窗口（适用于无界面/批量评估）"
    )
    parser.add_argument(
        "--save_video",
        action="store_true",
        help="是否保存评估视频"
    )
    parser.add_argument(
        "--save_parking_trajectory",
        action="store_true",
        help="是否保存泊车过程轨迹数据（用于后续可视化泊车过程图）"
    )
    parser.add_argument(
        "--trajectory_save_dir",
        type=str,
        default=None,
        help="轨迹数据保存目录（默认保存在模型文件同级目录下的parking_trajectories文件夹）"
    )
    parser.add_argument(
        "--save_perception",
        action="store_true",
        help="每个episode开始时保存组合感知预测图和对应的IPM图到子文件夹"
    )
    parser.add_argument(
        "--save_perception_dir",
        type=str,
        default=None,
        help="感知图保存根目录（默认：模型同级目录下的eval_perception_snapshots文件夹）"
    )
    parser.add_argument(
        "--slots_json",
        type=str,
        default=None,
        help="HITL 选定车位 JSON 路径，在相同车位上评估"
    )
    parser.add_argument(
        "--other_slots_only",
        action="store_true",
        help="与 --slots_json 同用：仅在同场景的非训练车位上评估，不测量训练车位（测试泛化）"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="基种子；每 episode 用 seed+episode 固定起始位姿，便于对比（如 --seed 42）"
    )
    parser.add_argument(
        "--save_q_priv_snapshot_dir",
        type=str,
        default=None,
        help="指定目录后，评估中双按 T 暂停时保存 critic 特权 BEV 与第三视角图；再双按 T 恢复",
    )
    parser.add_argument(
        "--save_third_person_video_dir",
        type=str,
        default=None,
        help="将每个 episode 的第三视角观测保存为该目录下的 episode_XXXXX.mp4",
    )
    parser.add_argument(
        "--third_person_video_fps",
        type=float,
        default=None,
        help="第三视角视频帧率（默认与仿真 render_frame_rate 一致）",
    )

    args = parser.parse_args()
    visualize = args.visualize and not args.no_visualize

    try:
        metrics = evaluate_model(
            checkpoint_path=args.checkpoint,
            num_episodes=args.num_episodes,
            use_rs=args.use_rs,
            visualize=visualize,
            save_video=args.save_video,
            save_parking_trajectory=args.save_parking_trajectory,
            trajectory_save_dir=args.trajectory_save_dir,
            save_perception=args.save_perception,
            save_perception_dir=args.save_perception_dir,
            slots_json=args.slots_json,
            other_slots_only=args.other_slots_only,
            seed=args.seed,
            save_q_priv_snapshot_dir=args.save_q_priv_snapshot_dir,
            save_third_person_video_dir=args.save_third_person_video_dir,
            third_person_video_fps=args.third_person_video_fps,
        )
        
        print("\n评估完成！")
        
    except Exception as e:
        print(f"\n评估过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
"""
HITL (Human-in-the-Loop) training configuration.

Based on the standard TrainConfig but with:
  - Pre-trained SAC checkpoint loaded (SAC_11699_disturb.pt)
  - RS guidance disabled (use_rs=False)
  - HITL enabled with human buffer
  - Perception frozen, only RL networks trained
  - actor_perception_encoder_only_forward: OCC/PSD 不跑解码支路，Target 不跑 fusion_net_decoder（需 use_2d_feature=True）
"""

import os
import sys

sys.path.append("..")
sys.path.append("../..")

from src.meta_config import MetaConfig
from dataclasses import dataclass
from src.config.config_utils import *

_PARENT_DIR = MetaConfig().parent_project_dir


@dataclass
class HitlTrainConfig:
    param: TrainParameterConfig = TrainParameterConfig(
        train_episode=20000,
        pretrained_actor_model="",
        pretrained_critic_model="",
        # 与下方 hitl.stats_save_interval 可分别调节：此为 SAC 权重 checkpoint
        model_save_item_times=100,
    )

    env: EnvConfig = EnvConfig(
        target_disturb=True,

        collision=CollisionConfig(
            collide_stop=True,
        ),

        reward=RewardConfig(
            dist_reward=0,
            angle_reward=0,
            log_time_stuck=0,
            collide_reward=0.3,
            stuck_reward=0.3,
            esdf_reward=0.3,
            time_cost=0,
            box_union_reward=10.0,
            rs_anchor_reward=50.0,
            rs_step_reward=0.1,
        ),
        episode_finish=EpisodeFinishConfig(
            tolerant_time=120,
            arrive_percentage=0.90,
        ),
        simulator=SimulatorConfig(
            use_domain_adaptation=True,
            minimal_training_observation=True,  # HITL：少算语义/IPM/深度展示等，仅保留训练必需观测
            min_slot_vehicle_area_ratio=1.1,  # 只有车位面积>=1.1倍车辆俯视面积的车位才可被选为目标
            vehicle=VehicleConfig(),
            scene_name_list=(
                os.path.join(_PARENT_DIR, "scene", "xingzhenglou"),
                os.path.join(_PARENT_DIR, "scene", "huanjingxi_u"),
            ),
        ),
    )

    agent: AgentConfig = AgentConfig(
        replay_memory_path=os.path.join(_PARENT_DIR, "replay_memory_hitl"),
        policy_type="sac",
        use_dropout=False,

        agent_ckpt=os.path.join(_PARENT_DIR, "pretrained_model", "e2e", "SAC.pt"),

        vehicle=VehicleConfig(),
        actor_nn=ActorConfig(
            use_trajectory_planner=False,
            use_occ=1,
            use_psd=1,
            use_2d_feature=True,
            # OCC/PSD 不跑解码支路；Target 不跑 fusion_net_decoder；需 use_2d_feature=True
            actor_perception_encoder_only_forward=True,
        ),
        critic_nn=CriticConfig(
            use_occ=1,
            use_psd=1,
            # Critic 侧 AE：整段冻结（与 actor 的 freeze_perception 独立）；前向不跑 decoder，省算力/显存且无重建辅助 loss
            freeze_critic_perception=True,
            critic_ae_encoder_only_forward=True,
        ),
        replay_buffer=ReplayBufferConfig(
            memory_size=2500,
            use_success_wo_collision_memory=False,
        ),
        off_policy_config=OffPolicyConfig(
            freeze_perception=True,
            freeze_actor_bev_head=True,
            freeze_actor_target_selector=True,
            freeze_actor_bev_feature_encoder=True,
            entropy_scale=0.4,
            predict_obs_std=False,
            unfreeze_actor_num=0,
            lr_alpha=1e-4,
            initial_temperature=1e-2,
            reset_alpha=True,
            new_temp=1e-2,
            reset_log_std=False,
            log_std_prop=(-0.4, -1.0),
            tau=0.005,
            add_actor_grad_clip=True,
            add_critic_grad_clip=True,
            use_actor_time_delay=False,
            actor_time_delay_freq=2,
            # 与 actor_perception_encoder_only_forward 联用：无解码图辅助 loss
            actor_perception_weight=0.0,
            # encoder-only 时 critic 辅助项为 0，此项可保持 0 或略大于 0，无实质影响
            critic_perception_weight=0.0,
            batch_size=8, # 改人类在环强化学习的批大小就改这里
            # 累计步数 > 该值后才 model_update（与 replay_buffer.memory_size 无关）
            rl_update_min_steps=50,
        ),
        reed_sheeps=RSConfig(
            use_rs=False,
        ),
        hitl=HitlConfig(
            enabled=True,
            human_buffer_size=2500,
            human_buffer_path=os.path.join(_PARENT_DIR, "replay_memory_hitl"),
            human_sample_ratio=0.5,
            # 降低每回合写 hitl_stats.json 的频率，减轻 episode 结尾卡顿（需实时曲线可改为 1）
            stats_save_interval=10,
            human_imitation_weight=1.0,
            human_steer_value=0.43,
            human_speed_value=2.5,  # 最大物理速度 (m/s)，与 action_space.max_speed_value 一致
            use_smooth_keyboard=False,  # True 则使用平滑键盘：长按累积、W/S 与 A/D 互消、松键回零
            accel_speed=1,
            accel_steer=0.75,
            decay_release=2,
            decay_opposite_factor=2,
            demo_episodes=5,
            stats_window_size=50,
            # 初步验证：选定的车位数。设为正整数则从多场景随机选该数量车位；None 则使用全部车位
            # selected_slot_num=5,
            correction_enabled=True,
            correction_min_rl_steps=4,
            correction_buffer_size=500,
            # 磁盘上 replay 根目录全部 buffer 落盘条数 > 该值后才 model_update（含历史；与 rl_update_min_steps 同时满足）
            min_total_replay_transitions_for_update=100,
        ),
        action=ActionConfig(
            use_revise_action=True,
            fix_std=False,
            use_experience_mean_action=False,
        ),
    )

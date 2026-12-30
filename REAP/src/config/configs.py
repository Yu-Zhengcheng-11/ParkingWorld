import os

import torch
import sys

sys.path.append('..')
sys.path.append('../..')

from src.meta_config import MetaConfig
from dataclasses import dataclass
from src.config.config_utils import *

_PARENT_DIR = MetaConfig().parent_project_dir



@dataclass
class TrainConfig:
    param: TrainParameterConfig = TrainParameterConfig(
        train_episode=20000,

        # ablation: w/o perception pretrain
        pretrained_actor_model="/path/to/ParkingWorld/pretrained_model/perception/pretrained_actor_perception_domain_adaptation.ckpt",
        # pretrained_critic_model="/path/to/ParkingWorld/pretrained_model/perception/pretrained_critic_perception.ckpt",
        ################
    )

    env: EnvConfig = EnvConfig(
        # ablation: w/o target disturb
        target_disturb=True,
        ################

        # ablation: hybrid reinforcement refine / reinforcement learning
        # rs_use_frequency=0.1,
        ################

        collision=CollisionConfig(
            collide_stop=True,
        ),

        reward=RewardConfig(
            dist_reward = 0,
            angle_reward = 0,
            log_time_stuck=0,

            # ablation: w/o soft/predictive collision reward
            collide_reward  = 0.3, # 碰撞惩罚 0.5
            stuck_reward  = 0.3,   # 卡死惩罚 0.5
            esdf_reward=0.3,  # ESDF碰撞惩罚
            ################

            time_cost = 0,
            box_union_reward = 10.0,

            # ablation: w/o parking anchor reward
            rs_anchor_reward = 50.0,
            rs_step_reward = 0.1,
            ################
        ),
        episode_finish=EpisodeFinishConfig(
            tolerant_time=120,
            arrive_percentage=0.90
        ),
        simulator = SimulatorConfig(
            # ablation: camera disturb
            use_domain_adaptation=True,
            ################

            vehicle=VehicleConfig(),
            scene_name_list = (
                os.path.join(_PARENT_DIR, "scene", "xingzhenglou"),
                os.path.join(_PARENT_DIR, "scene", "huanjingxi_u"),
            ),
            # image_render_type="3d",
        ),
        # target_track_mode="tracking",
    )

    agent: AgentConfig = AgentConfig(
        replay_memory_path = os.path.join(_PARENT_DIR, "replay_memory"),
        policy_type = "sac",
        use_dropout=False,
        # 三阶段最优模型(有相机扰动)
        agent_ckpt="",
        # # 二阶段最优模型(有相机扰动)
        # agent_ckpt="/path/to/ParkingWorld/pretrained_model/e2e/disturb/two_stage/w.o_reinforcement_refine/SAC_9599.pt",

        # 三阶段最优模型(无相机扰动)
        # agent_ckpt="/path/to/ParkingWorld/pretrained_model/e2e/no_disturb/three_stage/SAC_11699.pt",
        # 二阶段最优模型(无相机扰动)
        # agent_ckpt="/path/to/ParkingWorld/pretrained_model/e2e/no_disturb/two_stage/SAC_4199.pt",

        # vehicle=VehicleConfig(rear_hang=0.1),
        vehicle=VehicleConfig(),
        actor_nn=ActorConfig(
            use_trajectory_planner=False,

            # ablation: w/o auxiliary tasks (actor)
            use_occ=1,
            use_psd=1,
            ################
        ),
        critic_nn=CriticConfig(
            # ablation: w/o auxiliary tasks (critic)
            use_occ=1,
            use_psd=1,
            ################
        ),
        replay_buffer=ReplayBufferConfig(
            memory_size = 50, # 10240
            use_success_wo_collision_memory=True,
            success_wo_collision_memory_size=5120,
            success_wo_collision_memory_percent=0.3,
            success_wo_collision_memory_sample_threshold=2000,

            use_history_memory = False, # 是否使用硬盘上存储的历史经验缓存区数据 (用于断点接续训练)
            load_epoch = 0, # 断点接续训练的轮数
            load_step_point = 23916, # 如果使用历史replay buffer, 加载点是多少 [replay_buffer中最大的index+1]
            load_success_memory_point = 3511, # 如果使用历史replay buffer和成功经验缓存区, 加载点是多少
            load_success_wo_collision_memory_point = 0, # 如果使用历史replay buffer和无碰撞成功经验缓存区, 加载点是多少
        ),
        off_policy_config=OffPolicyConfig(
            freeze_perception=True,
            entropy_scale=0.4,
            predict_obs_std=False,
            unfreeze_actor_num=0,
            lr_alpha=1e-4,
            initial_temperature=1e-2,
            reset_alpha=True,
            new_temp=1e-2,

            reset_log_std=False,
            log_std_prop = (-0.4, -1.0),

            tau=0.005,
            add_actor_grad_clip=True,
            add_critic_grad_clip=True,

            use_actor_time_delay=False,
            actor_time_delay_freq=2,

            actor_perception_weight=0.01,
            critic_perception_weight=0.01,
        ),
        reed_sheeps=RSConfig(
            use_rs=True,
            start_rs_drop_rate_epoch = 0,
            release_rs_epoch = 20000
        ),
        action=ActionConfig(
            use_revise_action=True,
            fix_std=False,
            use_experience_mean_action=False
        )
    )



# Stage 6： 降碰
# Stage 5： 限制std
# Stage 4： 从里程计变为目标跟踪模式
# Stage 2: 丢掉RS
# Stage 1: 能泊入车位






@dataclass
class PretrainConfig:
    pretrained_data_dir: str = "/path/to/ParkingWorld/expert_dataset"
    param: PretrainParameterConfig = PretrainParameterConfig(
        pretrained_mode="actor",
        pretrained_path="/path/to/ParkingWorld/pretrained_model/e2e/three-stage/pretrained_actor_perception.ckpt"
    )

    env: EnvConfig = EnvConfig(simulator = SimulatorConfig())

    # agent: AgentConfig = AgentConfig(agent_ckpt="/path/to/ParkingWorld/REAP/log/exp/sac_20250509_222521/SAC_2999.pt")
    agent: AgentConfig = AgentConfig()

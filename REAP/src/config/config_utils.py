
from dataclasses import dataclass, field
# from pydantic.dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import math

from gym import spaces
from typing import Any

from src.meta_config import MetaConfig

import os

import torch

@dataclass
class RewardConfig:
    reward_ratio: float = 0.1  # 奖励乘的因子比例

    # 稀疏奖励
    arrive: int = 50 # 到达目标奖励
    collision: int = -50 # 碰撞惩罚
    outbound: int = -10 # 越界惩罚
    outtime: int = -3 # 超时惩罚
    log_time_stuck: int = -3 # 卡死惩罚

    # 稠密奖励
    box_union_reward: float = 10.0 # 车辆与目标车位overlap奖励
    box_align_reward: float = 0.0 # 车辆对齐中心线奖励
    dist_reward: float = 0 # 稠密距离奖励 0 or 3
    angle_reward: float = 0 # 稠密角度奖励 0 or 3
    esdf_reward: float = 0.3 # ESDF碰撞惩罚
    stuck_reward: float = 0.3 # 卡死惩罚 0.5
    collide_reward: float = 0.3 # 碰撞惩罚 0.5
    time_cost: float = 3.0  # 时间惩罚
    rs_anchor_reward: float = 50.0 # rs锚点奖励
    rs_step_reward: float = 0.1


    forward_esdf_reward: float = 0 # to delete
    gear_change_reward: float = 0 # to delete
    threshold_gear_count: int = 3 # 多少次换挡开始惩罚 to delete


@dataclass
class ReplayBufferConfig:
    memory_size: int = 10240 # 经验缓存区的大小

    # 成功经验缓存区配置
    use_success_memory: bool = False # 是否使用成功经验缓存区
    success_memory_size: int = 5120 # 成功经验缓存区大小
    success_memory_percent: float = 0.3 # 如果使用成功经验缓存区，在训练时从该缓存区中抽取多少比例的数据
    success_memory_sample_threshold: int = 2000 # 当成功经验数量大于该阈值时，才在训练中采样该缓存区数据

    # 无碰撞成功经验缓存区配置
    use_success_wo_collision_memory: bool = False # 是否使用无碰撞成功经验缓存区
    success_wo_collision_memory_size: int = 5120  # 无碰撞成功经验缓存区大小
    success_wo_collision_memory_percent: float = 0.3 # 如果使用无碰撞成功经验缓存区，在训练时从该缓存区中抽取多少比例的数据
    success_wo_collision_memory_sample_threshold: int = 2000 # 当无碰撞成功经验数量大于该阈值时，才在训练中采样该缓存区数据

    ###### Debug
    # 使用硬盘历史经验缓存区进行断点接续训练的配置
    use_history_memory: bool = False # 是否使用硬盘上存储的历史经验缓存区数据 (用于断点接续训练)
    load_epoch: int = 600 # 断点接续训练的轮数
    load_step_point: int = 131415 # 如果使用历史replay buffer, 加载点是多少 [replay_buffer中最大的index+1]
    load_success_memory_point: int = 16760 # 如果使用历史replay buffer和成功经验缓存区, 加载点是多少
    load_success_wo_collision_memory_point: int = 176 # 如果使用历史replay buffer和无碰撞成功经验缓存区, 加载点是多少

    ##### Calculate
    step_num_init: int = 0
    start_epoch: int = 0

    global_index: int = 0
    success_index: int = 0
    success_wo_collision_index: int = 0

    replay_memory_path: str = ""

    def __post_init__(self):
        self.step_num_init = 0 if not self.use_history_memory else self.load_step_point

        self.global_index = self.step_num_init
        self.success_index = 0 if not self.use_history_memory else self.load_success_memory_point
        self.success_wo_collision_index = 0 if not self.use_history_memory else self.load_success_wo_collision_memory_point

        self.start_epoch = 0 if not self.use_history_memory else self.load_epoch





@dataclass
class RSConfig:
    use_rs: bool = True
    rs_drop_mode: str = "direct" # RS曲线抛弃策略 [no_rs: 不使用rs; direct: 在特定轮直接抛弃RS; progressive: 逐步抛弃RS]
    start_rs_drop_rate_epoch: int = 0 # 开始抛弃RS曲线的轮数
    release_rs_epoch: int = 20000  # 完成抛弃RS曲线的轮数
    rs_zuni: float = 0.85 # RS曲线降速因子


# TODO: delete
@dataclass
class ScenarioCaseConfig:
    sample_method: str = "random"  # "random": 纯随机采样； “prob”: 依概率采样（成功率与碰撞率）

    # 如果选择prob: 依概率采样, 需要考虑如下配置
    horizon: int = 1000  # 启动依概率采样的案例数量，在低于这个案例数量的情况下，保持纯随机采样
    random_rate: float = 0.2 # 在依概率采样下，保持多少比例的纯随机采样
    fail_sample_rate: float = 0.5 # 以FAIL_SAMPLE_RATE的概率对失败率高的案例进行依概率采样，以1-FAIL_SAMPLE_RATE的概率对碰撞率高的案例进行依概率采样

    # 案例起始位置扰动
    # add_start_disturb: bool = True
    # disturb_x_range: float = 0.05
    # disturb_y_range: float = 0.05
    # disturb_z_range: float = 0.02

    # 案例目标位置扰动
    add_target_disturb: bool = True # 对于里程计跟踪模式，每一个eposide随机施加一个固定的扰动；对于图像预测跟踪模式，只对第一帧起作用，后续通过预测跟踪来确定
    disturb_distance_factor: float = 0.5 # 位置扰动因子（以车位为中心，车位长宽的DISTANCE_FACTOR倍为扰动范围）
    disturb_angle_threshold: int = 5 # 方向扰动范围（角度）


    # 预测跟踪模式设置
    predicting_tracking_disturb: bool = True
    tracking_disturb_x: float = 0.3
    tracking_disturb_y: float = 0.3
    tracking_disturb_yaw: float = 6

    ###### Debug
    use_fix_scene_id: bool = False # 是否fix在固定的场景id上
    fix_id: int = 0 # fix的场景index是多少


@dataclass
class BEVConfig:
    use_bev_fusion: bool = True # 是否使用bev_fusion, 如果为false，则使用LSS
    input_pv_size: Tuple[int, int] = (256, 256) # PV 图像输入的大小
    frustum_down_sample: int = 8 # PV 视角计算视锥时候图像的下采样率（N 个格子代表一个深度）
    use_depth_distribution: bool = False # 是否使用 BEV 深度预测
    # 标准 BEV 分辨率设置
    bev_resolution: float = 0.05 # BEV 分辨率
    bev_range: float = 20.0 # BEV 图像大小
    d_bound: Tuple[float, float, float] = (0.05, 10.05, 0.25) # 深度采样从0.05m到10.05m，每隔0.25m做一次采样

    # 近场感知 BEV 设置
    bev_resolution_near: float = 0.0125
    bev_range_near: float = 10.0
    d_bound_near: tuple = (0.05, 5.05, 0.25) # 深度采样从 0.05m 到 10.05m，每隔 0.25 米做一次采样

    # heatmap 相关配置
    input_heatmap_type: str = "slot" # ["circle", "slot"]
    point_sigma: int = 8 # 使用circle时，标准差的值 (pixel)
    sigma_divide_ratio: float = 5 # 使用slot时，相对于标准车位的宽高压缩比

    # freespace 相关配置
    freespace_range: float = 10.0 # freespace的范围
    freespace_point_num: int = 120 # freespace 360度采样的点数


    bev_x_bound: Tuple[float, float, float] = (-1, -1, -1)
    bev_y_bound: Tuple[float, float, float] = (-1, -1, -1)
    bev_z_bound: Tuple[float, float, float] = (-1, -1, -1)
    bev_image_size: int = -1
    bev_grid_per_meter: int = -1

    bev_x_bound_near: Tuple[float, float, float] = (-1, -1, -1)
    bev_y_bound_near: Tuple[float, float, float] = (-1, -1, -1)
    bev_z_bound_near: Tuple[float, float, float] = (-1, -1, -1)
    bev_image_size_near: int = -1
    bev_grid_per_meter_near: int = -1
    freespace_ray_angle_list: Any = None

    def __post_init__(self):
        self.bev_x_bound = (-self.bev_range / 2, self.bev_range / 2, self.bev_resolution)
        self.bev_y_bound = (-self.bev_range / 2, self.bev_range / 2, self.bev_resolution)
        self.bev_z_bound = (-self.bev_range / 2, self.bev_range / 2, self.bev_range)
        self.bev_image_size = int(self.bev_range / self.bev_resolution)
        self.bev_grid_per_meter = int(1 / self.bev_resolution)

        self.bev_x_bound_near = (-self.bev_range_near / 2, self.bev_range_near / 2, self.bev_resolution_near)
        self.bev_y_bound_near = (-self.bev_range_near / 2, self.bev_range_near / 2, self.bev_resolution_near)
        self.bev_z_bound_near = (-self.bev_range_near / 2, self.bev_range_near / 2, self.bev_range_near)
        self.bev_image_size_near = int(self.bev_range_near / self.bev_resolution_near)
        self.bev_grid_per_meter_near = int(1 / self.bev_resolution_near)

        self.freespace_ray_angle_list = np.array([index * (2 * math.pi) / self.freespace_point_num for index in range(self.freespace_point_num)])




@dataclass
class AttentionConfig:
    depth: int = 2
    heads: int = 2
    dim_head: int = 64
    mlp_dim: int = 256
    hidden_dim: int = 128


@dataclass
class ActorCriticConfig:
    embed_size: int = 128
    attention: AttentionConfig = AttentionConfig()
    output_size: int = -1
    n_modal: int = -1
    action_dim: int = 2

    use_target_map: int = 1 # 是否使用目标heatmap
    use_occ: int = 1 # 是否使用occ占据特征
    use_bev: int = 1 # 是否使用bev隐式感知特征
    use_psd: int = 1 # 是否使用泊车位检测
    use_near_field_occ: int = 0 # 是否使用精特征occ占据特征
    use_freespace: int = 0  # 是否使用freespace任务

@dataclass
class ActorConfig(ActorCriticConfig):
    action_nums: int = 1

    use_trajectory_planner: bool = False # 使用轨迹规划器/动作规划器

    use_2d_feature: bool = True # 是否使用2D编码特征

    # True：OCC/PSD 仅跑 encoder、不跑解码支路；TargetSelector 仅 fusion_net_encoder、不跑 fusion_net_decoder；需 use_2d_feature=True
    actor_perception_encoder_only_forward: bool = False

    # 历史动作编码
    use_history_action: int = 0
    history_action_num: int = 3 # 如果采用历史动作编码，输入多少个历史动作

    def __post_init__(self):
        self.n_modal = sum([self.use_occ * 1, self.use_psd * 1, self.use_target_map * 1, self.use_bev * 1, self.use_near_field_occ, self.use_history_action])
        self.output_size = 2 * self.action_nums
        self.action_dim = 2 * self.action_nums

@dataclass
class CriticConfig(ActorCriticConfig):
    use_critic_autoencoder: bool = True # critic采用自编码还是训练编码(训练编码无中间任务监督)
    use_2d_feature: bool = True # 是否使用2D编码特征
    action_nums: int = 1

    # 冻结 Critic 侧整段 critic_perception_model（occ/psd/target 的 AE 编码+解码均无梯度）；优化器仅更新 Q 头与 embed_action 等
    freeze_critic_perception: bool = False
    # 前向不跑 decoder（省算力/显存）；无重建图时不算 AE 辅助 loss；常与 freeze_critic_perception 或 critic_perception_weight=0 联用
    critic_ae_encoder_only_forward: bool = False

    def __post_init__(self):
        self.n_modal = sum([self.use_occ, self.use_psd, self.use_target_map, self.use_near_field_occ])
        self.output_size = 1
        self.action_dim = 2 * self.action_nums



@dataclass
class VehicleSetConfig:
    vehicle_box: List
    vehicle_box_extend: List
    vehicle_box_long: List
    vehicle_box_backbone: List
    vehicle_box_backbone_long: List
    front_rear_wheel: List
    front_rear_wheel_3d: List

    tyre_rear_left: List
    tyre_rear_right: List
    tyre_front_left: List
    tyre_front_right: List


@dataclass
class VehicleSet3DConfig:
    vehicle_box_3d: List

@dataclass
class VehicleConfig:
    wheel_base: float = 2.65 # 车辆轴距
    front_hang: float = 0.94 # 前悬挂长度
    rear_hang: float = 0.925 # 后悬挂长度;  0.925
    width: float = 1.86 # 车辆宽度

    tyre_base: float = 1.60  # 车辆轮距
    tyre_radius: float = 0.375  # TODO:调整长安车轮胎半径
    height: float = 1.69  # 车辆高度

    thin_threshold: float = 3

    padding_distance: float = 0.15

    length: float = field(init=False)
    tyre_width: float = field(init=False)
    vehicle_set: VehicleSetConfig = field(init=False)
    vehicle_set_3d: VehicleSet3DConfig = field(init=False)

    def __post_init__(self):
        # 计算衍生量
        self.length = self.wheel_base + self.front_hang + self.rear_hang
        self.tyre_width = self.width - self.tyre_base

        # 计算 vehicle_set
        self.vehicle_set = VehicleSetConfig(
            vehicle_box=[
                (-self.rear_hang, -self.width / 2),
                (self.front_hang + self.wheel_base, -self.width / 2),
                (self.front_hang + self.wheel_base, self.width / 2),
                (-self.rear_hang, self.width / 2)
            ],
            vehicle_box_extend=[
                (-self.rear_hang - self.padding_distance, -self.width / 2 - self.padding_distance),
                (self.front_hang + self.wheel_base + self.padding_distance, -self.width / 2 - self.padding_distance),
                (self.front_hang + self.wheel_base + self.padding_distance, self.width / 2 + self.padding_distance),
                (-self.rear_hang - self.padding_distance, self.width / 2 + self.padding_distance)
            ],
            vehicle_box_long=[
                (-self.rear_hang, -self.width / 2),
                (self.front_hang + self.wheel_base + self.length, -self.width / 2),
                (self.front_hang + self.wheel_base + self.length, self.width / 2),
                (-self.rear_hang, self.width / 2)
            ],
            vehicle_box_backbone=[
                (-self.rear_hang, -self.width / 2 / self.thin_threshold),
                (self.front_hang + self.wheel_base, -self.width / 2 / self.thin_threshold),
                (self.front_hang + self.wheel_base, self.width / 2 / self.thin_threshold),
                (-self.rear_hang, self.width / 2 / self.thin_threshold)
            ],
            vehicle_box_backbone_long=[
                (-self.rear_hang, -self.width / 2 / self.thin_threshold),
                (self.front_hang + self.wheel_base + 1.3 * self.length, -self.width / 2 / self.thin_threshold),
                (self.front_hang + self.wheel_base + 1.3 * self.length, self.width / 2 / self.thin_threshold),
                (-self.rear_hang, self.width / 2 / self.thin_threshold)
            ],
            front_rear_wheel=[
                (0, -self.width / 2),
                (self.wheel_base, -self.width / 2),
                (self.wheel_base, self.width / 2),
                (0, self.width / 2)
            ],
            front_rear_wheel_3d=[
                (0, -self.width / 2, 0),
                (self.wheel_base, -self.width / 2, 0),
                (self.wheel_base, self.width / 2, 0),
                (0, self.width / 2, 0)
            ],
            tyre_rear_left=[
                (-self.tyre_radius, -self.tyre_base / 2 - self.tyre_width / 2),
                (self.tyre_radius, -self.tyre_base / 2 - self.tyre_width / 2),
                (self.tyre_radius, -self.tyre_base / 2 + self.tyre_width / 2),
                (-self.tyre_radius, -self.tyre_base / 2 + self.tyre_width / 2)
            ],
            tyre_rear_right=[
                (-self.tyre_radius, self.tyre_base / 2 - self.tyre_width / 2),
                (self.tyre_radius, self.tyre_base / 2 - self.tyre_width / 2),
                (self.tyre_radius, self.tyre_base / 2 + self.tyre_width / 2),
                (-self.tyre_radius, self.tyre_base / 2 + self.tyre_width / 2)
            ],
            tyre_front_left=[
                (self.wheel_base - self.tyre_radius, -self.tyre_base / 2 - self.tyre_width / 2),
                (self.wheel_base + self.tyre_radius, -self.tyre_base / 2 - self.tyre_width / 2),
                (self.wheel_base + self.tyre_radius, -self.tyre_base / 2 + self.tyre_width / 2),
                (self.wheel_base - self.tyre_radius, -self.tyre_base / 2 + self.tyre_width / 2)
            ],
            tyre_front_right=[
                (self.wheel_base - self.tyre_radius, self.tyre_base / 2 - self.tyre_width / 2),
                (self.wheel_base + self.tyre_radius, self.tyre_base / 2 - self.tyre_width / 2),
                (self.wheel_base + self.tyre_radius, self.tyre_base / 2 + self.tyre_width / 2),
                (self.wheel_base - self.tyre_radius, self.tyre_base / 2 + self.tyre_width / 2)
            ]
        )

        # 计算 vehicle_set_3d
        self.vehicle_set_3d = VehicleSet3DConfig(
            vehicle_box_3d=[
                (-self.rear_hang, -self.width / 2, self.tyre_radius),
                (self.front_hang + self.wheel_base, -self.width / 2, self.tyre_radius),
                (self.front_hang + self.wheel_base, self.width / 2, self.tyre_radius),
                (-self.rear_hang, self.width / 2, self.tyre_radius),
                (-self.rear_hang, -self.width / 2, self.height),
                (self.front_hang + self.wheel_base, -self.width / 2, self.height),
                (self.front_hang + self.wheel_base, self.width / 2, self.height),
                (-self.rear_hang, self.width / 2, self.height)
            ]
        )


@dataclass
class VisualizationConfig:
    val_save_video: bool = False # 是否保存渲染视频，训练时需要关闭
    val_show_cv_image: bool = True  # 是否展示渲染图像，训练时需要关闭


@dataclass
class CollisionConfig:
    collide_stop: bool = False # 碰撞以后是否结束当前eposide

    use_point_collision_reward: bool = True # 预测性碰撞 (useful)
    stuck_stage_threshold: int = 20 # 连续卡住20次，结束当前轮

@dataclass
class EpisodeFinishConfig:
    # 最长容忍步数
    tolerant_time: float = 200

    # 到达百分比阈值
    arrive_percentage: float = 0.95

    # 角度到达阈值
    angle_arrive_threshold: float = 13.0

    # 越界阈值
    target_distance_threshold: float = 15



@dataclass
class ActionConfig:
    use_experience_mean_action: bool = False # 是否使用均值动作, 如果不使用均值动作，则给动作添加方差

    fix_std: bool = False # 如果使用方差，是否固定方差不优化

    use_pretrained_experience_action = True  # 如果有端到端预训练模型（有AGENT_CKPT），是否采用预训练模型的结果代替随机采样

    use_revise_action: bool = True # 是否采用后处理动作减少碰撞

    max_speed_value: float = 2.5  # 最大速度值
    max_steer_degree: float = 25  # 最大方向角度值

    action_nums: int = 1 # 每次预测几个动作
    num_step: int = 10 # 每个动作执行多少个小段
    step_length: float = 0.05  # 每一小段执行多久


    max_steer_value: float = field(init=False)
    valid_speed: Tuple[float, float] = field(init=False)
    valid_steer: Tuple[float, float] = field(init=False)
    action_space: Any = field(init=False)

    def __post_init__(self):
        self.max_steer_value = self.max_steer_degree * (np.pi / 180)
        self.valid_speed = (-self.max_speed_value, self.max_speed_value)
        self.valid_steer = (-self.max_steer_value, self.max_steer_value)
        self.action_space = spaces.Box(
            np.array([self.valid_steer[0], self.valid_speed[0]], dtype=np.float32),
            np.array([self.valid_steer[1], self.valid_speed[1]], dtype=np.float32),
        )


@dataclass
class OffPolicyConfig:
    unfreeze_actor_num: int = 0 # 多少轮以后actor解冻

    freeze_perception: bool = True # 是否冻结感知

    freeze_actor_bev_head: bool = False
    freeze_actor_target_selector: bool = False
    freeze_actor_bev_feature_encoder: bool = False

    lr_alpha: float = 5e-5
    initial_temperature: float = 0.01
    learn_temperature: float = True

    # 温度系数重置
    reset_alpha: bool = True
    new_temp: float = 0.01

    # 确定性策略添加随机扰动
    exploration_noise: float = 0.1 # the scale of exploration noise
    policy_noise: float = 0.2 # the scale of policy noise
    noise_clip: float = 0.5 # noise clip parameter of the Target Policy Smoothing Regularization

    # log_std设置
    reset_log_std: bool = False
    # init_log_coff: float = -0.0 # 初始化的log系数
    # eval_use_train: bool = True # 验证是否使用训练时候使用的std
    log_std_prop: Tuple[float, float] = (-0, -0)

    # 梯度clip
    add_actor_grad_clip: bool = False
    add_critic_grad_clip: bool = False

    # 感知损失权重
    actor_perception_weight: float = 1.0
    critic_perception_weight: float = 1.0

    # Time Delay
    use_actor_time_delay: bool = False
    actor_time_delay_freq: int = 2

    # 观测级方差设置
    predict_obs_std: bool = False # 是否使用观测级方差
    log_std_max: float = 1 # 观测方差的上限
    log_std_min: float = -5 # 观测方差的下限

    # environment
    action_dim: int = 2
    entropy_scale: float = 1.0

    # model
    gamma: float = 0.98
    batch_size: int = 1 # 16

    # 累计环境步数超过该值后才允许 model_update（与 replay_buffer.memory_size 解耦，避免大 buffer 推迟首次更新）
    rl_update_min_steps: int = 50

    lr_actor: float = 5e-5
    lr_critic: float = 5e-5

    tau: float = 5e-3 # when tau=0, the update becomes hard update; 0.1

    # # replay buffer
    # memory_size: int = 10240
    # success_memory_size: int = 5120
    # success_wo_collsion_memory_size: int = 2560

    target_entropy: float = field(init=False)


    # Debug
    min_alpha: float = 0 # 最低温度系数


    def __post_init__(self):
        self.target_entropy = -self.entropy_scale * self.action_dim



@dataclass
class OnPolicyConfig:
    unfreeze_actor_num: int = 0 # 多少轮以后actor解冻

    clip_eps: float = 0.2
    ppo_buffer_size: int = 512

    norm_adv: bool = True
    update_epochs: int = 10

    # log_std设置
    reset_log_std: bool = False
    # init_log_coff: float = -0.0 # 初始化的log系数
    # eval_use_train: bool = True # 验证是否使用训练时候使用的std
    log_std_prop: Tuple[float, float] = (-0, -0)

    # 梯度clip
    add_actor_grad_clip: bool = False
    add_critic_grad_clip: bool = False

    # 熵项权重
    ent_cof: float = 0.01

    # 感知损失权重
    actor_perception_weight: float = 0.01
    critic_perception_weight: float = 0.01

    # Time Delay
    use_actor_time_delay: bool = False
    actor_time_delay_freq: int = 2

    # 观测级方差设置
    predict_obs_std: bool = False # 是否使用观测级方差
    log_std_max: float = 1 # 观测方差的上限
    log_std_min: float = -5 # 观测方差的下限

    # environment
    action_dim: int = 2

    # model
    gamma: float = 0.98
    batch_size: int = 1

    lr_actor: float = 5e-5
    lr_critic: float = 5e-5

    tau: float = 5e-3 # when tau=0, the update becomes hard update; 0.1




@dataclass
class SimulatorConfig(MetaConfig):
    # device_type: str = "qi"  # qi or wu

    gaussian_sh_degree: int = 0
    gaussian_white_background: bool = True

    use_domain_adaptation: bool = True

    # True: 仅计算训练所需观测（环视 RGB、OCC/PSD/Target BEV、ESDF 奖励等），跳过语义 BEV、IPM、第三视角，
    #      不向 interface 写入深度图；环视仍渲染 RGB。3DGS 光栅化若仍输出 depth，属渲染器内部行为，可再调 render。
    minimal_training_observation: bool = False

    image_render_type: str = "2d"  # 3dgs视觉仿真模块输入位姿类型[2d: 输入2d位姿; 3d: 输入3d位姿]


    # use_ros_simulator: bool = False # 使用使用基于ROS service机制的3DGS仿真器 （如果为True，需要启动roscore和pipeline_service）
    # use_ros_visualization: bool = True # 是否采用ROS rviz可视化系统 （如果为True，需要启动roscore）

    vehicle: VehicleConfig = VehicleConfig()

    # 目标车位面积过滤：只有车位面积 >= 该倍数 * 车辆俯视面积 的车位才可被选为目标。1.0 表示不过滤。
    min_slot_vehicle_area_ratio: float = 1.0

    camera_list: tuple = ("CAM_FRONT", "CAM_LEFT", "CAM_RIGHT", "CAM_BACK") # ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")

    # Gaussian in the dark配置
    use_dk_para_disturb: bool = False
    exposure_time: float = 0.625
    iso: float = 1.6
    f_number: float = 1.78


    # calculate
    camera_file_name = ""
    scene_num: int = -1
    # grid_map_path_list = []
    model_path_list = []


    # 场景类型 "dk" or "original"
    scene_name_list: Tuple = ()


    def __post_init__(self):
        self.scene_num = len(self.scene_name_list)
        # for (scene_name, model_type) in self.scene_name_list:
        #     simulator_scene_project = os.path.join(self.parent_project_dir, "scene", scene_name)
        #     self.grid_map_path_list.append(os.path.join(simulator_scene_project, "grid_map"))
        #
        #     model_tag = 'original_gaussian' if model_type == "original" else 'DK_gaussian'
        #     self.model_path_list.append((os.path.join(simulator_scene_project, f"ret_3dgs_{model_type}"), model_tag))

        self.simulator_path = os.path.join(self.project_dir, "src", "simulator")
        self.camera_file_name = "camera_para_four.json" if len(self.camera_list) == 4 else "camera_para_six.json"




import datetime


@dataclass
class EnvConfig(MetaConfig):

    # 奖励配置
    reward: RewardConfig = RewardConfig()

    # 仿真器配置
    simulator: SimulatorConfig = SimulatorConfig()

    # 目标扰动配置
    target_disturb: bool = True # 是否添加目标扰动
    target_random_range: float = 0.5 # 目标车位随机扰动的距离（m）
    target_random_degree: int = 5 # 目标车位随机扰动的角度（degree）[-N, N]

    # RS使用频率
    # rs_use_frequency: float = 1.0 # 1.0为100%
    rs_max_dist: float = 10 # RS曲线最大规划的距离, 如果超出这个距离就不输出了

    # 场景案例配置
    # scenario_case: ScenarioCaseConfig = ScenarioCaseConfig()

    # 动作配置
    action: ActionConfig = ActionConfig()

    # 碰撞配置
    collision: CollisionConfig = CollisionConfig()

    # Episode结束配置
    episode_finish: EpisodeFinishConfig = EpisodeFinishConfig()

    # 第三视角专用：非空时在「仅第三视角渲染」的高斯副本中加入自车 PLY，不改变环视/主 MultiGaussian
    eval_third_person_ego_gs_ply: str = ""
    # 第三视角：reset 起始机位 + W/S/A/D/E/F 调位并每帧朝向车位；第三图不叠 CAM 字（evaluate_model 可打开）
    eval_third_person_slot_follow_ego: bool = False

    # target_track_mode: str = "odm" # 目标车位跟踪模式 [odm: 里程计跟踪模式; tracking: 图像预测跟踪模式]

    # 跟踪模式
    predicting_tracking_disturb: bool = True
    tracking_disturb_x: float = 0.3
    tracking_disturb_y: float = 0.3
    tracking_disturb_yaw: float = 6




@dataclass
class HitlConfig:
    enabled: bool = True

    intervention_key: str = "p"

    human_buffer_size: int = 10240
    human_buffer_path: str = ""

    human_sample_ratio: float = 0.5

    human_imitation_weight: float = 1.0

    human_steer_value: float = 0.43
    human_speed_value: float = 2.5

    # 平滑键盘控制器：长按累积、反向键互消、松键自然回零
    use_smooth_keyboard: bool = True
    accel_speed: float = 2.0   # 速度加速度 (1/s)，按键时速度变化率
    accel_steer: float = 1.5  # 转角加速度 (1/s)
    decay_release: float = 1.0  # 松键时衰减率 (1/s)
    decay_opposite_factor: float = 2  # 反向键衰减倍率（比松键更快）

    demo_episodes: int = 5

    stats_window_size: int = 50

    # 每隔多少 episode 写一次 hitl_stats.json（全量列表会随训练变长；设为 1 则每回合都写）
    stats_save_interval: int = 10

    # 训练时弹出 OpenCV 窗口，双 trackbar 调节人类干预的速度/转角绝对值上限（0..action 物理最大）
    use_human_limit_trackbars: bool = True

    # 是否显示 OpenCV「HITL Parking」窗口。使用网页端看 BEV 时可设为 False，仅内存渲染并推流
    show_opencv_window: bool = False

    # 初步验证：选定的车位数。None=使用所有车位；若设置，则从多场景所有车位中随机选 selected_slot_num 个，
    # 后续全部 episode 只围绕这几个车位（仅车辆初始位姿不同），并保存选定车位供测试使用。不得超过总车位数
    selected_slot_num: Optional[int] = None

    # ---- "错题本"纠错机制 ----
    correction_enabled: bool = True
    # RL 策略失败前最少产生多少步 RL transition 才触发纠错选项
    correction_min_rl_steps: int = 4
    # 每个纠错 episode 对应的 buffer 最大容量
    correction_buffer_size: int = 500
    # 扫描 human_buffer_path（replay 根目录）下全部 buffer 落盘 transition 总数 > 该值后才允许 model_update（含历史样本）
    min_total_replay_transitions_for_update: int = 100


@dataclass
class AgentConfig(MetaConfig):
    policy_type: str = "sac"  # "sac", "ppo"

    use_dropout: bool = False # 是否使用dropout

    # 端到端预训练模型路径，从外部传入
    agent_ckpt: str = ""

    # 计算配置
    seed: int = 999
    device: str = field(init=False)
    cuda_device: str = "0" # 使用哪一个cuda设备，支持多卡如"0,1,2,3"或"all"自动使用所有GPU
    use_multi_gpu: bool = True  # 是否启用多GPU并行数据采集（自动检测，如果只有1个GPU则自动禁用）
    num_workers_per_gpu: int = 1  # 每个GPU运行的worker数量（默认1，可以增加以提高数据采集速度）
    num_gpus: int = field(init=False)  # 实际使用的GPU数量（自动检测）

    # BEV配置
    bev: BEVConfig = BEVConfig()


    # 经验缓存区配置
    replay_buffer: ReplayBufferConfig = ReplayBufferConfig()

    # 动作配置
    action: ActionConfig = ActionConfig()

    # Actor相关配置
    actor_nn: ActorConfig = ActorConfig(action_nums=action.action_nums)

    # Critic相关配置
    critic_nn: CriticConfig = CriticConfig()

    # off-policy策略配置
    off_policy_config: OffPolicyConfig = OffPolicyConfig(action_dim = 2 * action.action_nums)

    # on-policy策略配置
    on_policy_config: OnPolicyConfig = OnPolicyConfig(action_dim = 2 * action.action_nums)

    # Reed-sheeps策略配置
    reed_sheeps: RSConfig = RSConfig()

    # HITL人类在环配置
    hitl: HitlConfig = HitlConfig(enabled=False)

    # 可视化配置
    visualization: VisualizationConfig = VisualizationConfig()

    # 车辆配置
    vehicle: VehicleConfig = VehicleConfig()


    ###### Debug
    is_eval: bool = False # 是否采用验证模式；如果在训练中采用验证模式，则会使用后处理, log_std也会进行相应修改
    use_gt2revise_action: bool = False # 是否使用真值占据而不是预测占据来修正动作防止碰撞，如果为False，则使用预测occ来修正动作
    use_special_load: bool = False

    ##### Calculate
    project_dir: str = field(init=False)
    start_epoch: int = field(init=False)
    step_num_init: int = field(init=False)


    def __post_init__(self):
        self.start_epoch = max(0, self.replay_buffer.start_epoch)
        self.step_num_init = max(0, self.replay_buffer.step_num_init)

        self.replay_buffer.replay_memory_path = self.replay_memory_path

        self.project_dir = os.path.join(self.parent_project_dir, self.project_name)

        # 自动检测GPU数量并设置设备
        import torch
        if torch.cuda.is_available():
            if self.cuda_device.lower() == "all":
                # 使用所有可用GPU
                self.num_gpus = torch.cuda.device_count()
                self.device = torch.device("cuda:0")  # 主设备
            elif "," in self.cuda_device:
                # 指定多个GPU，如"0,1,2,3"
                gpu_ids = [int(x.strip()) for x in self.cuda_device.split(",")]
                self.num_gpus = len(gpu_ids)
                self.device = torch.device(f"cuda:{gpu_ids[0]}")  # 主设备使用第一个GPU
            else:
                # 单个GPU
                self.num_gpus = 1
                self.device = torch.device(f"cuda:{self.cuda_device}")
            
            # 如果只有1个GPU，自动禁用多GPU模式
            if self.num_gpus == 1:
                self.use_multi_gpu = False
        else:
            self.num_gpus = 0
            self.device = torch.device("cpu")
            self.use_multi_gpu = False


@dataclass
class TrainParameterConfig(MetaConfig):

    # 感知预训练模型(actor网络) 如果没有就不填
    pretrained_actor_model: str = ""

    # 感知预训练模型(critic网络) 如果没有就不填
    pretrained_critic_model: str = ""

    # 总共训练的轮数; The total number of training
    train_episode: int = 20000

    # 每隔多少轮保存一次端到端模型
    model_save_item_times: int = 300

    # 使用哪些cpu计算，如果为空元组，则不进行指定
    cpu_use_list: List = ()


@dataclass
class PretrainParameterConfig(MetaConfig):
    pretrained_mode: str = "actor" # 预训练模型类型 [actor, critic]
    pretrained_epoch: int = 300 # 预训练的轮数
    pretrained_path: str = "" # 预训练模型路径（如果预训练模型有预预训练模型，填在这里）

    pretest_ckpt_path: str = "" # 预训练模型验证路径

    camera_list: Tuple = ("CAM_FRONT", "CAM_LEFT", "CAM_RIGHT", "CAM_BACK")

    pretrain_use_dropout: bool = True # 预训练时是否使用dropout
    pretrained_batch_size: int = 8
    pretrained_num_workers: int = 16
    pretrained_learning_rate: float = 1e-4
    pretrained_weight_decay: float = 1e-5

    # 生成预训练数据集的扰动参数
    ext_disturb_xy: tuple = (-0.1, 0.1)
    ext_disturb_z: tuple = (-0.08, 0.12)
    ext_disturb_angle: int = 3
    intrinsics_scale: tuple = (0.9, 1.1)

    ###### Debug
    pretrain_use_target: bool = True # 预训练网络中是否训练目标网络
    pretrain_use_action: bool = False # 预训练网络中是否添加动作
    pretrain_use_trajectory: bool = True # 预训练中是否添加轨迹
    use_perception_grad: bool = True # 感知网络是否使用梯度
    use_planning_grad: bool = True # 规划网络是否使用梯度

    # Calculate
    device: str = "cuda"


    log_dir: str = field(init=False)


    def __post_init__(self):
        def _get_exp_name():
            today = datetime.datetime.now()
            today_str = "{}_{}_{}_{}_{}_{}".format(today.year, today.month, today.day,
                                                   today.hour, today.minute, today.second)
            exp_name = "exp_{}".format(today_str)
            return exp_name

        self.pretrained_data_dir = os.path.join(self.parent_project_dir, "surround2bev_data")

        self.log_root_dir = os.path.join(self.parent_project_dir, self.project_name, "log", "pretrained", self.pretrained_mode)
        os.makedirs(self.log_root_dir, exist_ok=True)

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.log_dir = os.path.join(self.log_root_dir, _get_exp_name())

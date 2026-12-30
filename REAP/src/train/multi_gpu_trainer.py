"""
多GPU训练管理器
支持自适应单卡和多卡训练，充分利用多GPU资源进行并行数据采集
"""
import os
import sys
import time
import torch
import multiprocessing
from multiprocessing import Process, Queue, Manager
from typing import List, Optional

from src.config.configs import TrainConfig
from src.train.scheduler import E2EModelManager, EpisodeManagerSingleThread, EpisodeManagerMultiThread


class MultiGPUTrainer:
    """
    多GPU训练管理器
    
    功能：
    1. 自动检测GPU数量
    2. 为每个GPU创建独立的数据采集worker
    3. 统一管理模型训练（在主GPU上进行）
    4. 支持SAC和PPO两种策略
    """
    
    def __init__(self, cfg: TrainConfig, e2e_model_obj: E2EModelManager, data_interface_obj, step_num_init=0):
        self.cfg = cfg
        self.e2e_model_obj = e2e_model_obj
        self.data_interface_obj = data_interface_obj
        self.step_num_init = step_num_init
        
        # 检测GPU配置
        if not torch.cuda.is_available():
            print("警告: 未检测到CUDA，将使用CPU模式")
            self.use_multi_gpu = False
            self.num_gpus = 0
        else:
            self.num_gpus = cfg.agent.num_gpus
            self.use_multi_gpu = cfg.agent.use_multi_gpu and self.num_gpus > 1
        
        print(f"\n{'='*60}")
        print(f"多GPU训练配置")
        print(f"{'='*60}")
        print(f"检测到GPU数量: {self.num_gpus}")
        print(f"多GPU模式: {'启用' if self.use_multi_gpu else '禁用'}")
        try:
            from src.train.gpu_memory_visualizer import is_viz_enabled

            if is_viz_enabled() and self.use_multi_gpu:
                print(
                    "提示: REAP_GPU_MEM_VIZ=1 时显存曲线仅接在单线程 EpisodeManager；"
                    "多 GPU 并行采集时不会更新该图，建议单卡训练时使用。"
                )
        except ImportError:
            pass
        if self.use_multi_gpu:
            print(f"每个GPU的worker数量: {cfg.agent.num_workers_per_gpu}")
            print(f"总worker数量: {self.num_gpus * cfg.agent.num_workers_per_gpu}")
        print(f"{'='*60}\n")
    
    def train_sac(self):
        """SAC训练（支持多GPU）"""
        if self.use_multi_gpu:
            self._train_sac_multi_gpu()
        else:
            self._train_sac_single_gpu()
    
    def train_ppo(self):
        """PPO训练（支持多GPU）"""
        if self.use_multi_gpu:
            self._train_ppo_multi_gpu()
        else:
            self._train_ppo_single_gpu()
    
    def _train_sac_single_gpu(self):
        """单GPU SAC训练"""
        from src.env.env import Environment
        
        env_obj = Environment(
            env_cfg=self.cfg.env,
            bev_cfg=self.cfg.agent.bev,
            data_interface_obj=self.data_interface_obj
        )
        
        episode_obj = EpisodeManagerSingleThread(
            self.cfg, self.e2e_model_obj, self.data_interface_obj,
            env_obj=env_obj, step_num_init=self.step_num_init
        )
        
        for episode in range(self.cfg.agent.start_epoch, self.cfg.param.train_episode):
            episode_obj.reset(episode, use_rs_planner=self.cfg.agent.reed_sheeps.use_rs)
            episode_obj.run()
    
    def _train_sac_multi_gpu(self):
        """多GPU SAC训练"""
        print("启动多GPU SAC训练...")
        episode_obj = EpisodeManagerMultiThread(
            self.cfg, self.e2e_model_obj, self.data_interface_obj,
            step_num_init=self.step_num_init
        )
        episode_obj.run()
    
    def _train_ppo_single_gpu(self):
        """单GPU PPO训练"""
        from src.env.env import Environment
        
        env_obj = Environment(
            env_cfg=self.cfg.env,
            bev_cfg=self.cfg.agent.bev,
            data_interface_obj=self.data_interface_obj
        )
        
        episode_obj = EpisodeManagerSingleThread(
            self.cfg, self.e2e_model_obj, self.data_interface_obj,
            env_obj=env_obj, step_num_init=self.step_num_init
        )
        
        episode_obj.episode_num = 0
        while episode_obj.episode_num < self.cfg.param.train_episode:
            episode_obj.run_ppo()
    
    def _train_ppo_multi_gpu(self):
        """多GPU PPO训练"""
        print("启动多GPU PPO训练...")
        # PPO的多GPU训练需要特殊处理，因为需要rollout buffer
        # 这里先使用多线程模式
        episode_obj = EpisodeManagerMultiThread(
            self.cfg, self.e2e_model_obj, self.data_interface_obj,
            step_num_init=self.step_num_init
        )
        # 注意：PPO的多GPU训练可能需要修改EpisodeManagerMultiThread来支持rollout buffer
        print("警告: PPO的多GPU训练仍在开发中，当前使用多线程模式")
        episode_obj.run()


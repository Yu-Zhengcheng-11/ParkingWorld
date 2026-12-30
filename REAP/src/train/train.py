import sys


sys.path.append("../..")
sys.path.append("..")
sys.path.append(".")

import torch

from src.agent.rl_agent.ppo_agent import PPOAgent
from src.agent.rl_agent.sac_agent import SACAgent

from src.train.scheduler import E2EModelManager, EpisodeManagerSingleThread, EpisodeManagerMultiThread
from src.train.multi_gpu_trainer import MultiGPUTrainer

from src.interface.data_interface import DataInterface
from src.agent.rs_planner.rs_planner import RsPlanner
from src.env.env import Environment

from src.config.configs import TrainConfig
from src.train.gpu_memory_visualizer import attach_visualizer_from_env


if __name__=="__main__":
    # 创建配置
    cfg = TrainConfig()

    # 可选：REAP_GPU_MEM_VIZ=1 时显示 GPU 显存实时曲线（单卡训练主循环）
    if torch.cuda.is_available():
        attach_visualizer_from_env(torch.device(cfg.agent.device))

    # 创建RL Agent
    if cfg.agent.policy_type == "sac":
        rl_agent = SACAgent(cfg.agent, use_dropout=False)
    elif cfg.agent.policy_type == "ppo":
        rl_agent = PPOAgent(cfg.agent, use_dropout=False)
    else:
        raise NotImplementedError

    rs_planner = RsPlanner(step_ratio=cfg.env.action.step_length*cfg.env.action.num_step*cfg.env.action.valid_speed[1],
                           zuni=cfg.agent.reed_sheeps.rs_zuni)

    # 创建E2E模型管理器
    e2e_model_obj = E2EModelManager(train_param_cfg=cfg.param,
                                    rl_agent=rl_agent,
                                    rs_planner=rs_planner,
                                    checkpoint_path=cfg.agent.agent_ckpt)

    ############## Data
    data_interface_obj = DataInterface(agent_cfg=cfg.agent, val_save_video=cfg.agent.visualization.val_save_video,
                                       val_show_cv_image=cfg.agent.visualization.val_show_cv_image)

    ############## Strategy - 自适应单卡/多卡训练
    # 使用MultiGPUTrainer自动检测并选择单卡或多卡模式
    trainer = MultiGPUTrainer(
        cfg=cfg,
        e2e_model_obj=e2e_model_obj,
        data_interface_obj=data_interface_obj,
        step_num_init=cfg.agent.step_num_init
    )
    
    if cfg.agent.policy_type == "sac":
        trainer.train_sac()
    else:
        trainer.train_ppo()

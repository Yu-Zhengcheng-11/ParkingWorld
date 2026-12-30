from src.agent.rl_agent.ppo_agent import PPOAgent
from src.agent.rl_agent.sac_agent import SACAgent

from src.reap_utils.action_utils import action_de_norm

import numpy as np
from gym import spaces
import torch

import threading


class ParkingAgent(object):
    def __init__(
        self, rl_agent: SACAgent, planner=None,
    ) -> None:
        self.agent = rl_agent
        self.planner = planner

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError("attempted to get missing private attribute '{}'".format(name))
        return getattr(self.agent, name)
    
    def reset(self, *args):
        self.agent.set_episode(*args)
        if self.planner is not None:
            self.planner.reset()

    def set_planner_path(self, path=None, forced=False):
        if self.planner is None:
            return
        if path is not None and (forced or self.planner.route is None):
            self.planner.set_rs_path(path)

    @property
    def executing_rs(self,):
        """只要 planner 里面还有一条 RS 曲线 (route 不为 None)，就认为“当前在执行 RS”。"""
        # 即使 self.actions 为空，只要 route 还在，executing_rs 仍为 True
        return not (self.planner is None or self.planner.route is None)

    def get_parking_action(self, obs=None, use_rs=True, use_random_action=False, use_mean_action=False):
        # 有可用的 RS 轨迹，且当前允许使用 RS
        if self.executing_rs and use_rs:
            # 每次 step 调用 get_rs_action()，self.actions 长度减 1
            # 当所有动作被取出后，self.actions 变为空列表，下次再调用 get_rs_action() 会返回零动作
            action = self.planner.get_rs_action()
            action_chain_rs_norm = np.array([it for item in action for it in item])
            action_chain_rs_norm = torch.FloatTensor(action_chain_rs_norm).to(self.device)
            # 把 RS 动作作为“先验动作”输入 RL 策略
            # 最终执行的是 RL 输出的 action_chain，不是原始 RS 动作
            # 当 RS 动作被消耗完，会返回零动作，最终执行的动作也是 [0, 0]（车辆静止）
            action_chain, log_prob, perception_info = self.agent.get_rl_action(obs, action_chain_rs_norm)

            action_source = "rs"
            # action_chain_rs = action_de_norm(raw_action_chain_rs, self.agent.agent_cfg.action.action_space) if raw_action_chain_rs is not None else None
        # 没有 RS 或不再使用 RS，引导 RL 自己探索
        else:
            # 3) 早期：经验缓冲不满时，用随机动作 + RL refine
            if use_random_action and self.agent.agent_cfg.agent_ckpt == "":
                # 在 [-1, -1] 到 [1, 1] 的范围内随机采样一个动作
                # 训练时，对这类样本使用标准 RL 损失（SAC/PPO），让策略学习“在随机探索的状态下，如何优化动作选择”。
                norm_space = spaces.Box(np.array([-1, -1]).astype(np.float32), np.array([1, 1]).astype(np.float32))
                action_chain_rs_norm = np.hstack([norm_space.sample() for _ in range(1)])
                # action_chain = self.agent.agent_cfg.action.action_space
                action_chain_rs_norm = torch.FloatTensor(action_chain_rs_norm).to(self.device)
                # if obs is not None:
                action_chain, log_prob, perception_info = self.agent.get_rl_action(obs, action_chain_rs_norm)

                action_source = "random"
                # action_chain = action_de_norm(raw_action_chain, self.agent.agent_cfg.action.action_space) if raw_action_chain is not None else None
            # 4) 正常阶段：纯 RL 策略
            else:
                action_chain, log_prob, perception_info = self.agent.get_rl_action(obs, use_mean_action=use_mean_action, add_action_disturb=True)
                action_source = "rl"
                # action_chain_rl = action_de_norm(raw_action_chain_rl, self.agent.agent_cfg.action.action_space) if raw_action_chain_rl is not None else None


        return action_chain, log_prob, action_source, perception_info

    def push_memory(self, experience):
        self.agent.push_memory(experience)

    def push_human_memory(self, experience):
        self.agent.push_human_memory(experience)

    def compute_returns_and_advantages(self, last_value):
        self.agent.compute_returns_and_advantages(last_value)

    def push_success_memory(self, experience):
        self.agent.push_success_memory(experience)

    def push_success_wo_collision_memory(self, experience):
        self.agent.push_success_wo_collision_memory(experience)

    def update(self, batches=None):
        return self.agent.update(batches)

    
    def save(self, *args, **kwargs ):
        self.agent.save(*args, **kwargs )

    def load(self, *args, **kwargs ):
        self.agent.load(*args, **kwargs)
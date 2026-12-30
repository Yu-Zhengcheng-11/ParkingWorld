import bisect
import pickle
from shutil import copyfile
# matplotlib 惰性导入：仅 save_reward_curve 需要，HITL 跳过绘图故不加载
from torch.utils.tensorboard import SummaryWriter
from multiprocessing import cpu_count
import random
import time
from collections import defaultdict
from contextlib import contextmanager

from rospy.impl.validators import non_empty
from src.agent.parking_agent import ParkingAgent
from src.agent.rl_agent.ppo_agent import PPOAgent
from src.agent.rl_agent.sac_agent import SACAgent
from src.reap_utils.vehicle_utils import Status
from src.reap_utils.planning_utils import EgoPlanningTask
from src.interface.interaction_interface import InteractionManager
from src.env.env import Environment
from src.train.post_process import revised_action_func
from src.interface.data_interface import DataInterface

from src.config.configs import TrainConfig, AgentConfig, TrainParameterConfig

import os
import json
import cv2
import numpy as np
import torch
import multiprocessing

from multiprocessing import Process, Queue, Event
from threading import Thread, RLock, Condition
import threading

class ReadWriteLock:
    """
    读写锁：允许多个读操作并发，但写操作独占
    用于保护模型更新和数据采集之间的并发访问
    """
    def __init__(self):
        self._read_ready = Condition(RLock())
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False
    
    def acquire_read(self):
        """获取读锁（允许多个读操作并发）"""
        with self._read_ready:
            # 等待写操作完成
            while self._writer_active or self._writers_waiting > 0:
                self._read_ready.wait()
            self._readers += 1
    
    def release_read(self):
        """释放读锁"""
        with self._read_ready:
            self._readers -= 1
            if self._readers == 0:
                self._read_ready.notify_all()
    
    def acquire_write(self):
        """获取写锁（独占访问）"""
        with self._read_ready:
            self._writers_waiting += 1
            # 等待所有读操作和写操作完成
            while self._readers > 0 or self._writer_active:
                self._read_ready.wait()
            self._writers_waiting -= 1
            self._writer_active = True
    
    def release_write(self):
        """释放写锁"""
        with self._read_ready:
            self._writer_active = False
            self._read_ready.notify_all()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

class MetricManager:
    def __init__(self):
        self.success_list = []
        self.collision_list = []
        self.success_wo_collision_list = []

        self.timout_flag_list = []
        self.boundary_crossing_list = []
        self.num_of_gear_shifting_list = []

        self.delta_t_list = []


    def add_success_and_collsion(self, success, collision, timeout, boundary_crossing, gear_shifting, delta_t):
        self.success_list.append(success)
        self.collision_list.append(collision)
        self.success_wo_collision_list.append(success and not collision)

        self.timout_flag_list.append(timeout)
        self.boundary_crossing_list.append(boundary_crossing)
        self.num_of_gear_shifting_list.append(gear_shifting)

        self.delta_t_list.append(delta_t)


    def get_metric(self):
        metric = {
            "PSR (Parking Success Rate)": np.mean(self.success_wo_collision_list),
            "PCR (Parking Collision Rate)": np.mean(self.collision_list),
            # "Arrived Rate": np.mean(self.success_list),
            "PTR (Parking Timeout Rate)": np.mean(self.timout_flag_list),
            "PBR (Parking Boundary-Crossing Rate)": np.mean(self.boundary_crossing_list),
            "NGS (Number of Gear Shifts)": np.mean(self.num_of_gear_shifting_list),
            "AST (Average Simulate Time)": np.mean(self.delta_t_list),
        }

        return metric

class RSManager:
    def __init__(self, agent_cfg: AgentConfig):
        self.agent_cfg = agent_cfg
        self.use_rs = True
        self.init = False

    def use_rs_adjust(self, eposide):
        self.use_rs = False
        # 如果 rs_drop_mode == "no_rs"，use_rs = False
        # 如果 episode >= release_rs_epoch，use_rs = False
        if self.agent_cfg.reed_sheeps.rs_drop_mode != "no_rs" and eposide < self.agent_cfg.reed_sheeps.release_rs_epoch:
            self.use_rs = True


    def get_drop_rate(self, eposide):
        """
        progressive 模式下，在 [start_rs_drop_rate_epoch, release_rs_epoch] 区间，
        逐渐减少 RS 曲线可用长度，当路径太短时就不再引导；
        这样实现“前期强依赖 RS，引导 RL 学习；后期逐步放手，让 RL 独立控制”
        """
        rs_drop_rate = 0
        if self.agent_cfg.reed_sheeps.rs_drop_mode == "progressive":
            if eposide < self.agent_cfg.reed_sheeps.start_rs_drop_rate_epoch:

                rs_save_rate = 1
            elif eposide < self.agent_cfg.reed_sheeps.release_rs_epoch:
                # 从 1 线性减到 0 
                rs_save_rate = (eposide - self.agent_cfg.reed_sheeps.start_rs_drop_rate_epoch) / (self.agent_cfg.reed_sheeps.start_rs_drop_rate_epoch - self.agent_cfg.reed_sheeps.release_rs_epoch) + 1
            else:
                rs_save_rate = 0
            rs_drop_rate = 1 - rs_save_rate # 从 0 线性加到 1


        # print("rs_drop_rate: ", rs_drop_rate)
        return rs_drop_rate

    def initial(self):
        self.init = True

    def reset(self):
        self.init = False

    def use_rs_guidance_adjust(self, rs_drop_rate, rs_path):
        if self.agent_cfg.reed_sheeps.rs_drop_mode == "progressive":
            if not self.init:
                # RS 路径的总弧长
                self.rs_max_length = rs_path.L
                # 计算"允许使用的最小长度阈值"
                self.rs_drop_length = self.rs_max_length * rs_drop_rate
                self.initial()
            # 关键判断：如果当前路径总长度 < 阈值，就不使用 RS
            if rs_path.L < self.rs_drop_length:
                self.use_rs = False


class LogManager:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg

        # the path to log and save model
        current_time = time.localtime()
        timestamp = time.strftime("%Y%m%d_%H%M%S", current_time)

        self.save_path = os.path.join(self.cfg.agent.project_dir, 'log', 'exp', 'sac_%s' % timestamp)
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
        try:
            config_src = os.path.join(self.cfg.agent.project_dir, 'src', 'config', 'configs.py')
            if not os.path.exists(config_src):
                config_src = os.path.join(self.cfg.agent.project_dir, 'src', 'configs.py')
            copyfile(config_src, os.path.join(self.save_path, 'configs.txt'))
        except (FileNotFoundError, OSError):
            pass

        self.tensorboard_writer = SummaryWriter(self.save_path)

        self.reward_list = []

        self.step_num = None

        self.cfg = cfg

        self.loss_dict_list = {
            "actor_rl_loss_ret": [],
            "actor_rs_loss_ret": [],
            "entropy_loss_ret": [],
            "actor_occ_loss_ret": [],
            "actor_psd_loss_ret": [],
            "actor_target_map_loss_ret": [],
            "actor_target_input_reconstruction_loss_ret": [],
            "actor_freespace_box_loss_ret": [],
            "actor_occ_near_field_loss_ret": [],
            "actor_total_loss_ret": [],
            "critic_q_loss_ret": [],
            "critic_occ_loss_ret": [],
            "critic_psd_loss_ret": [],
            "critic_target_loss_ret": [],
            "critic_occ_near_loss_ret": [],
            "critic_total_loss_ret": [],
            "critic_state_val_loss_ret": []
        }


    def reset(self, episode_num, step_num):
        self.set_episode(episode_num)
        self.step_num = step_num

    def set_episode(self, episode):
        self.episode = episode


    def save_model(self, parking_agent_obj, episode_num_override=None):
        ep = episode_num_override if episode_num_override is not None else self.episode
        if (ep + 1) % self.cfg.param.model_save_item_times == 0:
            parking_agent_obj.save("%s/SAC_%s.pt" % (self.save_path, ep))

    def record_loss(self, loss_dict):

        for key in loss_dict:
            self.loss_dict_list[key].append(loss_dict[key])


    def clear_loss(self):
        for key in self.loss_dict_list:
            self.loss_dict_list[key].clear()

    def save_reward_curve(self, episode_rewards, episode_num_override=None):
        REWARD_SAVE_ITEM_TIMES = 4
        START_EPOCH = 50
        ep = episode_num_override if episode_num_override is not None else self.episode
        self.reward_list.append(episode_rewards)
        if ep % REWARD_SAVE_ITEM_TIMES == 0 and ep > START_EPOCH:
            import matplotlib
            matplotlib.use("Agg")  # 无 GUI 后端，避免阻塞
            import matplotlib.pyplot as plt
            episodes = [j for j in range(len(self.reward_list))]
            mean_reward = [np.mean(self.reward_list[max(0,j-50):j+1]) for j in range(len(self.reward_list))]
            plt.plot(episodes[START_EPOCH - 5:], mean_reward[START_EPOCH - 5:])
            plt.xlabel('episodes')
            plt.ylabel('reward')
            f = plt.gcf()
            f.savefig('%s/reward.png' % self.save_path)
            f.clear()

    def get_sample_method(self, cold_start_step_threshold):
        """cold_start_step_threshold: 通常为 rl_update_min_steps，用于日志文案而非回放池容量。"""
        if self.step_num <= cold_start_step_threshold:
            sample_method = ""
            if self.cfg.agent.agent_ckpt != "" and self.cfg.agent.action.use_pretrained_experience_action:
                sample_method += "Model sample..."
            else:
                sample_method += "Random sample (pure random)..."
        else:
            sample_method = "Model sample..."
        return sample_method

    def info_show(self, parking_agent, metric_dict, episode_rewards, episode_reward_list,
                  episode_num_override=None, quiet: bool = False):
        ep = episode_num_override if episode_num_override is not None else self.episode
        try:
            if quiet:
                return
            if self.cfg.agent.policy_type == "sac":
                print("episode: ", ep, " standard_memory_size: ", parking_agent.agent.standard_memory.__len__())
                if self.cfg.agent.replay_buffer.use_success_memory:
                    print("success_memory_size: ", parking_agent.agent.success_memory.__len__())
            elif self.cfg.agent.policy_type == "ppo":
                print("episode: ", ep, " rollout_size: ", parking_agent.agent.rollout_buffer.__len__())

            if metric_dict is not None:
                print("success rate (wo collision): ", metric_dict["success_rate_wo_collision_rate"])
                print("success rate: ", metric_dict["success_rate_record"])
                print("collision rate: ", metric_dict["collision_rate"])
            print("episode_rewards: ", episode_rewards)
            print("episode_reward_list: ", episode_reward_list)

        except BrokenPipeError as e:
            import traceback
            traceback.print_exc()


    def final(self, parking_agent, metric_dict, episode_rewards, episode_reward_list, skip_reward_curve=False,
              episode_num_override=None, quiet: bool = False):
        """episode_num_override: 后台线程调用时传入，避免 reset 覆盖 self.episode 导致记录错误"""
        ep = episode_num_override if episode_num_override is not None else self.episode
        self.info_show(parking_agent, metric_dict, episode_rewards, episode_reward_list, episode_num_override=ep, quiet=quiet)
        self.tensorboard_record(episode_rewards, parking_agent, metric_dict, skip_reward_curve=skip_reward_curve, episode_num_override=ep)
        self.save_model(parking_agent, episode_num_override=ep)


    def tensorboard_record(self, episode_rewards, parking_agent, metric_dict, skip_reward_curve=False, episode_num_override=None):
        ep = episode_num_override if episode_num_override is not None else self.episode

        for key, cur_list in self.loss_dict_list.items():
            if len(cur_list) == 0:
                continue
            pure_cur_list = [item for item in cur_list if item is not None]
            if len(pure_cur_list) > 0:
                # 修复：确保所有元素都是标量
                scalar_list = []
                for item in pure_cur_list:
                    try:
                        # 尝试转换为numpy数组
                        item_array = np.asarray(item, dtype=np.float64)
                        if item_array.ndim == 0:
                            # 标量
                            scalar_list.append(float(item_array))
                        else:
                            # 数组，取均值
                            scalar_list.append(float(np.mean(item_array)))
                    except (ValueError, TypeError):
                        # 如果无法转换，跳过该项
                        continue
                
                if len(scalar_list) > 0:
                    self.tensorboard_writer.add_scalar(key, np.mean(scalar_list), ep)

        self.clear_loss()

        # reward record
        self.tensorboard_writer.add_scalar("episode_rewards", episode_rewards, ep)
        if not skip_reward_curve:
            self.save_reward_curve(episode_rewards, episode_num_override=ep)

        # log std
        if not self.cfg.agent.off_policy_config.predict_obs_std:
            if self.cfg.agent.policy_type == "sac":
                log_std_list = parking_agent.agent.sac_actor.actor_net.log_std.detach().cpu().numpy().reshape(-1)
            elif self.cfg.agent.policy_type == "ppo":
                log_std_list = parking_agent.agent.actor_net.actor_net.log_std.detach().cpu().numpy().reshape(-1)
            for index in range(len(log_std_list)):
                self.tensorboard_writer.add_scalar("action_std{}".format(index), log_std_list[index], ep)

        # alpha
        if self.cfg.agent.policy_type == "sac":
            self.tensorboard_writer.add_scalar("alpha", parking_agent.alpha, ep)

        # metric
        if metric_dict is not None:
            if not np.isnan(metric_dict["success_rate_record"]):
                self.tensorboard_writer.add_scalar("success_rate", metric_dict["success_rate_record"], ep)
            if not np.isnan(metric_dict["collision_rate"]):
                self.tensorboard_writer.add_scalar("collision_rate", metric_dict["collision_rate"], ep)
            if not np.isnan(metric_dict["success_rate_wo_collision_rate"]):
                self.tensorboard_writer.add_scalar("success_wo_collision_rate", metric_dict["success_rate_wo_collision_rate"], ep)


class ComputeManager:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg


        torch.cuda.empty_cache()

        os.environ["EXPERIMENT_GLOBAL_SEED"] = str(self.cfg.agent.seed)
        # 设置CUDA_VISIBLE_DEVICES（仅在主进程设置）
        if self.cfg.agent.cuda_device.lower() != "all":
            os.environ["CUDA_VISIBLE_DEVICES"] = self.cfg.agent.cuda_device
        # 如果使用"all"，不设置CUDA_VISIBLE_DEVICES，让PyTorch看到所有GPU


        random.seed(self.cfg.agent.seed)
        np.random.seed(self.cfg.agent.seed)
        torch.manual_seed(self.cfg.agent.seed)

        cfg.agent.action.action_space.seed(self.cfg.agent.seed)
        
        # 打印GPU信息
        if torch.cuda.is_available():
            print(f"检测到 {self.cfg.agent.num_gpus} 个GPU")
            if self.cfg.agent.use_multi_gpu:
                print(f"启用多GPU模式，每个GPU运行 {self.cfg.agent.num_workers_per_gpu} 个worker")
            else:
                print("使用单GPU模式")



        if self.cfg.param.cpu_use_list:
            cpu_num = cpu_count()
            cur_pid = os.getpid()
            os.sched_setaffinity(cur_pid, self.cfg.param.cpu_use_list)
            print(f"num of cpu: {cpu_num}, the max number of cpu used to {self.cfg.param.cpu_use_list}")



class E2EModelManager:
    def __init__(self, train_param_cfg: TrainParameterConfig, rl_agent: SACAgent, rs_planner, checkpoint_path=None):
        self.checkpoint_path = checkpoint_path

        self.pretrained_actor_model_path = train_param_cfg.pretrained_actor_model
        self.pretrained_critic_model_path = train_param_cfg.pretrained_critic_model

        self.rl_agent = rl_agent
        self.load_rl_pretrained_model()

        self.rs_planner = rs_planner

        self.parking_agent = ParkingAgent(self.rl_agent, self.rs_planner)
        
        # 添加读写锁，保护模型更新和数据采集之间的并发访问
        self.model_lock = ReadWriteLock()

    def reset(self, *args):
        self.parking_agent.reset(*args)

    def load_rl_pretrained_model(self):
        if self.checkpoint_path is not None and self.checkpoint_path != "":
            # 端到端模型加载
            self.rl_agent.load(self.checkpoint_path)

            print('Load pretrained E2E model!')
        else:
            # Actor model load
            if self.pretrained_actor_model_path != "":
                self.rl_agent.load_pretrained_actor_model(self.pretrained_actor_model_path, require_grad=True)

            # Critic model load
            if self.pretrained_critic_model_path != "":
                self.rl_agent.load_pretrained_critic_model(self.pretrained_critic_model_path, require_grad=True)

        self.rl_agent.check_e2e()



class EpisodeManagerBasic:
    def __init__(self, cfg: TrainConfig, e2e_model_obj: E2EModelManager, data_interface_obj: DataInterface, env_obj: Environment, step_num_init=0, use_log=True, log_obj=None):

        self.cfg = cfg
        self.e2e_model_obj = e2e_model_obj
        self.data_interface_obj = data_interface_obj
        self.env_obj = env_obj
        self.rs_obj = RSManager(self.cfg.agent)
        self.compute_obj = ComputeManager(self.cfg)
        self.metric_obj = MetricManager()

        if use_log:
            self.log_obj = log_obj if log_obj is not None else LogManager(cfg)
        else:
            self.log_obj = None
        self.interaction_obj = InteractionManager(vehicle_cfg=self.cfg.agent.vehicle, bev_cfg=self.cfg.agent.bev, data_interface_obj=self.data_interface_obj)

        self.obs = None
        self.episode_num = None
        self.done = None
        self.info = None
        self.case_id, self.scene_id, self.start_id, self.target_id = None, None, None, None
        self.episode_rewards = None
        self.episode_reward_li = None

        self.success_flag = None
        self.collision_flag = None
        self.timeout_flag = 0
        self.boundary_crossing = 0

        self.rs_drop_rate = None
        self.target_input_predict_obj = None
        self.memory_buffer = None

        self.module_times = defaultdict(list)

        # evaluate 时双按 T 暂停：仅在进入暂停沿时保存一次快照，避免暂停期间每帧重复写盘
        self._eval_pause_was_active = False

        self.step_num = step_num_init

        self.memory_size = self.cfg.agent.replay_buffer.memory_size
        # 与回放池容量无关：仅当全局 step_num 超过该值后才做梯度更新（见 hitl / EpisodeManagerSingleThread）
        self.rl_update_min_steps = self.cfg.agent.off_policy_config.rl_update_min_steps

    def reset(self, episode_num, use_rs_planner=True, reset_mode="random"):
        self.episode_num = episode_num

        # 随机选择case
        # self.case_id, self.scene_id, self.start_id, self.target_id = self.case_obj.choose()

        self.scene_id = random.randint(0, self.cfg.env.simulator.scene_num - 1)

        self.obs = self.env_obj.reset(self.scene_id, episode_num, use_rs_planner=use_rs_planner, reset_mode=reset_mode)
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

        self.target_input_predict_obj = EgoPlanningTask(action_cfg=self.cfg.env.action,
                                                        vehicle_cfg=self.cfg.env.simulator.vehicle)

        if self.cfg.agent.replay_buffer.use_success_memory or self.cfg.agent.replay_buffer.use_success_wo_collision_memory:
            self.memory_buffer = []

        self._eval_pause_was_active = False

    @staticmethod
    def _tensor_to_numpy_priv_snapshot(arr):
        if arr is None:
            return None
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    def _save_eval_q_priv_snapshot(self, step_cnt: int, save_dir: str) -> None:
        """保存 critic 前向使用的特权 BEV 张量（occ_2d / psd_2d / target_gt）及第三视角 PNG。"""
        os.makedirs(save_dir, exist_ok=True)
        ts = int(time.time() * 1000)
        base = f"ep{int(self.episode_num):05d}_step{step_cnt:05d}_{ts}"
        obs = self.obs
        if obs is None:
            print("[eval-q-snap] self.obs 为 None，跳过保存")
            return
        npz_dict = {}
        for key in ("occ_2d", "psd_2d", "target_gt"):
            if key in obs and obs[key] is not None:
                npz_dict[key] = self._tensor_to_numpy_priv_snapshot(obs[key])
        if not npz_dict:
            print("[eval-q-snap] 观测中无 occ_2d/psd_2d/target_gt，跳过保存")
            return
        npz_path = os.path.join(save_dir, base + "_s_priv.npz")
        np.savez_compressed(npz_path, **npz_dict)
        low = self.cfg.env.action.action_space.low
        high = self.cfg.env.action.action_space.high
        meta = {
            "episode": int(self.episode_num),
            "step": int(step_cnt),
            "timestamp_ms": ts,
            "s_priv_keys": list(npz_dict.keys()),
            "action_order": ["steer_rad", "speed_m_s"],
            "action_space_low": np.asarray(low, dtype=np.float64).tolist(),
            "action_space_high": np.asarray(high, dtype=np.float64).tolist(),
            "policy_type": str(self.cfg.agent.policy_type),
        }
        with open(os.path.join(save_dir, base + "_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        st = getattr(self.env_obj, "sim_toolkit_obj", None)
        iface = getattr(st, "sim_toolkit_interface_obj", None) if st is not None else None
        third = getattr(iface, "third_pers_image", None) if iface is not None else None
        img_path = os.path.join(save_dir, base + "_third_pers.png")
        if third is not None:
            cv2.imwrite(img_path, third)
            print(f"[eval-q-snap] 已保存 s_priv 与第三视角:\n  {npz_path}\n  {img_path}")
        else:
            print(f"[eval-q-snap] 已保存 s_priv（第三视角暂不可用）:\n  {npz_path}")

    def _maybe_block_eval_double_t_pause(self, save_q_priv_snapshot_dir, step_cnt: int) -> None:
        """
        与 HITL 相同：在 1.5s 内连按两次 T 切换 ``training_paused``。
        若指定了 ``save_q_priv_snapshot_dir``，则在进入暂停时保存当前 ``self.obs`` 中的特权图与第三视角图，
        并阻塞直至再次双按 T 恢复。
        """
        if not save_q_priv_snapshot_dir:
            return
        st = getattr(self.env_obj, "sim_toolkit_obj", None)
        kb = getattr(st, "keyboard_thread_obj", None) if st is not None else None
        if kb is None:
            return
        paused = kb.is_training_paused()
        if paused:
            if not self._eval_pause_was_active:
                self._save_eval_q_priv_snapshot(step_cnt, save_q_priv_snapshot_dir)
                self._eval_pause_was_active = True
            while kb.is_training_paused():
                time.sleep(0.05)
        else:
            self._eval_pause_was_active = False

    def _get_sim_toolkit_third_person_bgr(self):
        """当前仿真 interface 上的第三视角 BGR 图（与 Q 快照中的 ``third_pers`` 一致）。"""
        st = getattr(self.env_obj, "sim_toolkit_obj", None)
        iface = getattr(st, "sim_toolkit_interface_obj", None) if st is not None else None
        if iface is None:
            return None
        return getattr(iface, "third_pers_image", None)

    @staticmethod
    def run():
        pass

    def model_predict(self, use_random_action=False, use_rs=True):
        # 获取读锁，允许多个worker同时进行推理
        self.e2e_model_obj.model_lock.acquire_read()
        try:
            return self.e2e_model_obj.parking_agent.get_parking_action(self.obs,
                                                                       use_random_action=use_random_action,
                                                                       use_rs=use_rs,
                                                                       use_mean_action=self.cfg.agent.action.use_experience_mean_action)
        finally:
            self.e2e_model_obj.model_lock.release_read()

    def get_value(self):
        # 获取读锁，允许多个worker同时读取
        self.e2e_model_obj.model_lock.acquire_read()
        try:
            return self.e2e_model_obj.parking_agent.agent.get_value(self.obs)
        finally:
            self.e2e_model_obj.model_lock.release_read()


    def model_update(self):
        # 获取写锁，独占访问模型（阻止所有数据采集worker）
        self.e2e_model_obj.model_lock.acquire_write()
        try:
            return self.e2e_model_obj.parking_agent.update()
        finally:
            self.e2e_model_obj.model_lock.release_write()

    def rs_check(self):
        rs_path = self.info['path_to_dest']
        # rs_path 不为 None 说明仿真器当前规划出了一条 Reeds–Shepp 曲线
        if rs_path is not None:
            self.rs_obj.use_rs_guidance_adjust(self.rs_drop_rate, rs_path)
            if self.rs_obj.use_rs:
                self.e2e_model_obj.parking_agent.set_planner_path(rs_path)


    def _update_collison_flag(self):
        if self.collision_flag == 0 and self.info["collision_rate_calculate_info"] == True:
            self.collision_flag = 1

    def _update_success_flag(self):
        self.success_flag = 1 if self.info['status'] == Status.ARRIVED else 0
        self.timeout_flag = 1 if self.info['status'] == Status.OUTTIME else 0
        self.boundary_crossing = 1 if self.info['status'] == Status.OUTBOUND else 0

    def _update_reward(self, reward):
        self.episode_rewards += reward
        self.episode_reward_li.append(reward)

    @contextmanager
    def _measure_time(self, module_name):
        """
        测量某个模块的运行时间，并将结果记录到 self.module_times 中。
        :param module_name: 模块名称
        :param func: 要执行的函数或 lambda 表达式
        :return: 函数的返回值
        """
        start_time = time.time()
        yield
        elapsed_time = time.time() - start_time
        self.module_times[module_name].append(elapsed_time)



    def _print_average_times(self):
        """每局结束后清空本局耗时统计（默认不再向终端打印）。"""
        try:
            self.module_times.clear()
        except BrokenPipeError:
            import traceback
            traceback.print_exc()



class EpisodeManagerSingleThread(EpisodeManagerBasic):
    def __init__(self, cfg: TrainConfig, e2e_model_obj: E2EModelManager, data_interface_obj: DataInterface, env_obj: Environment, step_num_init=0, use_log=True):
        super().__init__(cfg, e2e_model_obj, data_interface_obj, env_obj, step_num_init, use_log)

    def run(self):
        try:
            from src.train.gpu_memory_visualizer import get_viz as _get_mem_viz
        except ImportError:
            _get_mem_viz = lambda: None

        while not self.done:
            self.step_num += 1
            mem_viz = _get_mem_viz()
            mem_phases = {}

            # 模型预测与交互（发送ROS话题）
            with self._measure_time("model_predict"):
                if mem_viz:
                    mem_viz.reset_peak()
                memory_size = len(self.e2e_model_obj.parking_agent.agent.standard_memory)
                use_random_action = memory_size < self.e2e_model_obj.parking_agent.agent.standard_memory.memory_size
                # self.cfg.agent.reed_sheeps.use_rs：配置层面的“是否总共启用 RS 模式”
                action, log_prob, action_source, perception_info = self.model_predict(use_random_action=use_random_action,
                                                                                  use_rs=self.cfg.agent.reed_sheeps.use_rs)
                if mem_viz:
                    mem_phases["actor_fwd"] = mem_viz.peak_mb_since_reset()

            # if self.cfg.agent.is_eval and self.cfg.agent.action.use_revise_action:
            #     action = revised_action_func(self.cfg.agent, self.cfg.env.action, occ_map_near_field, action, self.env_obj)

            with self._measure_time("interaction"):
                # target_predict_from_action = self.target_input_predict_obj.update_target_image(
                #                                                 self.cfg.env.scenario_case,
                #                                                 target_slot_pred,
                #                                                 action,
                #                                                 self.cfg.agent.bev.bev_grid_per_meter
                #                                                 )
                self.interaction_obj.interaction(perception_info, action)

            # 模型动作执行与 env 更新
            with self._measure_time('env_update'):
                if mem_viz:
                    mem_viz.reset_peak()
                # self.rs_obj.use_rs：训练过程中动态调整的“这一段时间还用不用 RS”
                next_obs, reward, self.done, self.info = self.env_obj.step(action, target_predict_from_action=None, use_rs=self.rs_obj.use_rs)
                if mem_viz:
                    mem_phases["env_gs"] = mem_viz.peak_mb_since_reset()

            # 维护 Replay buffer
            with self._measure_time('push_memory'):
                rs_action = self.info["path_to_dest"] is not None
                # memory = (self.obs, action, reward, self.done, log_prob, next_obs, rs_action)
                memory = (self.obs, action, reward, self.done, next_obs, rs_action)
                self.e2e_model_obj.parking_agent.push_memory(memory)
                if self.cfg.agent.replay_buffer.use_success_memory or self.cfg.agent.replay_buffer.use_success_wo_collision_memory:
                    self.memory_buffer.append(memory)
                self.obs = next_obs

            # 模型更新 🔥🥶💪🤝
            if self.step_num > self.rl_update_min_steps and self.step_num % 10==0:
            # if self.step_num % 10 == 0:
                with self._measure_time('model_update'):
                    loss_dict = self.model_update()
                    self.log_obj.record_loss(loss_dict)
                    print("Model update finished. 👾👾👾")
                    if mem_viz and self.cfg.agent.policy_type == "sac":
                        agent = self.e2e_model_obj.parking_agent.agent
                        extra = getattr(agent, "_last_mem_phases", None)
                        if isinstance(extra, dict):
                            mem_phases.update(extra)

            # RS 动作辅助
            with self._measure_time('rs_check'):
                self.rs_check()

            if mem_viz:
                mem_viz.end_env_step(mem_phases)

            # 指标更新
            with self._measure_time('log_record'):
                self._update_collison_flag()
                self._update_reward(reward)

                if self.done:
                    self._update_success_flag()
                    # self.case_obj.update_all_record(self.case_id, self.success_flag, self.collision_flag)

        if self.cfg.agent.replay_buffer.use_success_memory and self.success_flag:
            for item in self.memory_buffer:
                self.e2e_model_obj.parking_agent.push_success_memory(item)

        if self.cfg.agent.replay_buffer.use_success_wo_collision_memory and self.success_flag and not self.collision_flag:
            for item in self.memory_buffer:
                self.e2e_model_obj.parking_agent.push_success_wo_collision_memory(item)


        # Last dance
        with self._measure_time("model_predict"):
            memory_size = len(self.e2e_model_obj.parking_agent.agent.standard_memory)
            use_random_action = memory_size < self.e2e_model_obj.parking_agent.agent.standard_memory.memory_size
            action, log_prob, action_source, perception_info = self.model_predict(use_random_action=use_random_action,
                                                                                  use_rs=self.cfg.agent.reed_sheeps.use_rs)

            print("action: ", action)


        with self._measure_time("interaction"):
            self.interaction_obj.interaction(perception_info, action)
        # # Final process
        with self._measure_time('final_process'):
            # self.log_obj.final(self.e2e_model_obj.parking_agent, self.case_obj.get_metric_dict(), self.episode_rewards, self.episode_reward_li)
            self.log_obj.final(self.e2e_model_obj.parking_agent, None, self.episode_rewards, self.episode_reward_li)

        self._print_average_times()

    def get_shifting_num(self, last_action, action):
        gear_change_cnt = 0
        if action is not None and last_action is not None:
            if np.sign(action[1]) * np.sign(last_action[1]) < 0:
                gear_change_cnt = 1
        return gear_change_cnt


    def evaluate(self, save_parking_trajectory=False, trajectory_save_dir=None, save_perception=False, save_perception_dir=None,
                 save_q_priv_snapshot_dir=None, save_third_person_video_dir=None, third_person_video_fps=None):
        last_action = None
        gear_change_cnt = 0
        t_start = time.time()

        third_writer = None
        third_path = None
        third_fps = None
        third_fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        def _third_video_write(img):
            nonlocal third_writer
            if img is None or third_path is None or third_fps is None:
                return
            if third_writer is None:
                h, w = img.shape[:2]
                third_writer = cv2.VideoWriter(third_path, third_fourcc, third_fps, (w, h))
            third_writer.write(img)

        if save_third_person_video_dir:
            os.makedirs(save_third_person_video_dir, exist_ok=True)
            third_path = os.path.join(
                save_third_person_video_dir, f"episode_{self.episode_num:05d}.mp4"
            )
            st0 = getattr(self.env_obj, "sim_toolkit_obj", None)
            if third_person_video_fps is not None:
                third_fps = float(third_person_video_fps)
            elif st0 is not None and getattr(st0, "sim_toolkit_cfg", None) is not None:
                third_fps = float(getattr(st0.sim_toolkit_cfg, "render_frame_rate", 10))
            else:
                third_fps = 10.0
        
        # 获取RS配置（是否使用RS规划器）
        use_rs = self.cfg.agent.reed_sheeps.use_rs

        # 记录泊车轨迹：初始位姿
        pose_records = []
        if save_parking_trajectory:
            state2d = self.env_obj.sim_toolkit_obj.state2d
            pose_records.append({
                "step": 0,
                "x": float(state2d.loc.x),
                "y": float(state2d.loc.y),
                "heading": float(state2d.heading)
            })
        
        try:
            if save_third_person_video_dir:
                _third_video_write(self._get_sim_toolkit_third_person_bgr())

            step_cnt = 0
            while not self.done:
                step_cnt += 1
                self._maybe_block_eval_double_t_pause(save_q_priv_snapshot_dir, step_cnt)
                # 正常策略执行（使用配置中的RS设置）
                action, log_prob, action_source, perception_info = self.model_predict(use_random_action=False, use_rs=use_rs)

                self.interaction_obj.interaction(perception_info, action, env_obj=self.env_obj)

                # 每个episode开始时（第一步）保存组合感知图和IPM图
                if save_perception and save_perception_dir is not None and step_cnt == 1:
                    episode_subdir = os.path.join(save_perception_dir, f"episode_{self.episode_num:05d}")
                    os.makedirs(episode_subdir, exist_ok=True)
                    compose_map = self.data_interface_obj.get_vis_predict_compose_map()
                    if compose_map is not None:
                        cv2.imwrite(os.path.join(episode_subdir, "composed_perception.png"), compose_map)
                    ipm_img = self.env_obj.sim_toolkit_obj.sim_toolkit_interface_obj.ipm_image
                    if ipm_img is not None:
                        cv2.imwrite(os.path.join(episode_subdir, "ipm.png"), ipm_img)

                next_obs, reward, self.done, self.info = self.env_obj.step(action, target_predict_from_action=None, use_rs=use_rs)

                self.obs = next_obs

                if save_third_person_video_dir:
                    _third_video_write(self._get_sim_toolkit_third_person_bgr())

                # 记录泊车轨迹：每步位姿
                if save_parking_trajectory:
                    state2d = self.env_obj.sim_toolkit_obj.state2d
                    pose_records.append({
                        "step": step_cnt,
                        "x": float(state2d.loc.x),
                        "y": float(state2d.loc.y),
                        "heading": float(state2d.heading)
                    })

                gear_change_cnt += self.get_shifting_num(last_action, action)

                last_action = action

                self._update_collison_flag()

                if self.done:
                    self._update_success_flag()
            delta_t = time.time() - t_start
            action, _, _, perception_info = self.model_predict(use_random_action=False, use_rs=use_rs)
            self.interaction_obj.interaction(perception_info, action, env_obj=self.env_obj)

            self.metric_obj.add_success_and_collsion(self.success_flag, self.collision_flag, self.timeout_flag,
                                                     self.boundary_crossing, gear_change_cnt, delta_t)

            # 保存泊车轨迹数据
            if save_parking_trajectory and trajectory_save_dir is not None:
                import json
                os.makedirs(trajectory_save_dir, exist_ok=True)

                vehicle_cfg = self.cfg.env.simulator.vehicle
                sim_obj = self.env_obj.sim_toolkit_obj
                target_polygon = sim_obj.get_target_polygon_in_world()
                target_rad = sim_obj.get_target_rad_in_world()

                pcl_info = sim_obj.pcl_image_obj.info
                scene_path = sim_obj.sim_toolkit_cfg.scene_path

                status_name = self.info['status'].name if self.info else "UNKNOWN"
                trajectory_data = {
                    "episode": self.episode_num,
                    "scene_id": self.scene_id,
                    "status": status_name,
                    "scene_path": scene_path,
                    "scene_image": {
                        "projected_image": os.path.join(scene_path, "sim_toolkit", "projected_image.png"),
                        "origin_x": float(pcl_info["origin"]["x"]),
                        "origin_y": float(pcl_info["origin"]["y"]),
                        "resolution_x": float(pcl_info["resolution"]["x"]),
                        "resolution_y": float(pcl_info["resolution"]["y"]),
                    },
                    "vehicle": {
                        "length": float(vehicle_cfg.length),
                        "width": float(vehicle_cfg.width),
                        "rear_hang": float(vehicle_cfg.rear_hang),
                        "front_hang": float(vehicle_cfg.front_hang),
                        "wheel_base": float(vehicle_cfg.wheel_base)
                    },
                    "target_slot": {
                        "polygon": [[float(p[0]), float(p[1])] for p in target_polygon],
                        "heading": float(target_rad)
                    },
                    "poses": pose_records
                }

                save_path = os.path.join(trajectory_save_dir, f"episode_{self.episode_num:04d}_{status_name}.json")
                with open(save_path, 'w') as f:
                    json.dump(trajectory_data, f, indent=2)
                print(f"泊车轨迹已保存: {save_path}")
        finally:
            if third_writer is not None:
                third_writer.release()
                print(f"[eval] 第三视角视频已保存: {third_path}")
            elif save_third_person_video_dir and third_path is not None:
                print(
                    f"[eval] 警告: episode {self.episode_num} 未得到任何第三视角帧，跳过视频: {third_path}"
                )

    def evaluate_one(self):
        last_action = None
        gear_change_cnt = 0
        action_list = []
        while not self.done:
            action, log_prob, action_source, perception_info = self.model_predict(use_random_action=False, use_rs=False)
            self.interaction_obj.interaction(perception_info, action)
            action_list.append(action.tolist())

            next_obs, reward, self.done, self.info = self.env_obj.step(action, target_predict_from_action=None, use_rs=False)
            self.obs = next_obs

            gear_change_cnt += self.get_shifting_num(last_action, action)

            last_action = action

            self._update_collison_flag()

            if self.done:
                self._update_success_flag()
        action, _, _, perception_info = self.model_predict(use_random_action=False, use_rs=False)
        self.interaction_obj.interaction(perception_info, action)
        action_list.append(action)

        return self.success_flag and not self.collision_flag, action_list


    def run_ppo(self):

        collection_flag = True
        while collection_flag:
            self.reset(self.episode_num)
            while not self.done:
                self.step_num += 1

                # 模型预测与交互（发送ROS话题）
                with self._measure_time("model_predict"):
                    action, log_prob, action_source, perception_info = self.model_predict()
                    value, _ = self.get_value()

                with self._measure_time("interaction"):
                    self.interaction_obj.interaction(perception_info, action)

                # 模型动作执行
                with self._measure_time('env_update'):
                    next_obs, reward, self.done, self.info = self.env_obj.step(action, target_predict_from_action=None,
                                                                               use_rs=self.rs_obj.use_rs)

                # 维护 Replay buffer
                with self._measure_time('push_memory'):
                    rs_action = action_source == "rs"

                    # obs, action, reward, done, value, log_prob
                    memory = (self.obs, action, reward, self.done, value, log_prob, rs_action)
                    self.e2e_model_obj.parking_agent.push_memory(memory)
                    self.obs = next_obs

                if self.e2e_model_obj.parking_agent.agent.rollout_buffer.is_full():
                    collection_flag = False
                    break

                # RS动作辅助
                with self._measure_time('rs_check'):
                    self.rs_check()

                # 指标更新
                with self._measure_time('log_record'):
                    self._update_collison_flag()
                    self._update_reward(reward)

                    if self.done:
                        self._update_success_flag()

            self.episode_num += 1

            # Last dance
            with self._measure_time("model_predict"):
                action, log_prob, action_source, perception_info = self.model_predict()

            with self._measure_time("interaction"):
                self.interaction_obj.interaction(perception_info, action)

            # # Final process
            with self._measure_time('final_process'):
                # self.log_obj.final(self.e2e_model_obj.parking_agent, self.case_obj.get_metric_dict(), self.episode_rewards, self.episode_reward_li)
                self.log_obj.final(self.e2e_model_obj.parking_agent, None, self.episode_rewards, self.episode_reward_li)

            self._print_average_times()


        value, _ = self.get_value()
        self.e2e_model_obj.parking_agent.compute_returns_and_advantages(value)

        for epoch in range(self.cfg.agent.on_policy_config.update_epochs): # 每一波数据利用update_epochs次
            for batch in self.e2e_model_obj.parking_agent.agent.get_batches():
                loss_dict = self.e2e_model_obj.parking_agent.update(batch)

                self.log_obj.record_loss(loss_dict)

        self.e2e_model_obj.parking_agent.agent.rollout_buffer.reset()


class DataCollectionThread(EpisodeManagerBasic):
    def __init__(self, cfg: TrainConfig, e2e_model_obj: E2EModelManager, data_interface_obj: DataInterface, env_obj: Environment, step_num_init=0, gpu_id=0):
        super().__init__(cfg, e2e_model_obj, data_interface_obj, env_obj, step_num_init)
        self.gpu_id = gpu_id
        # 如果使用多GPU，将模型移动到对应的GPU
        if cfg.agent.use_multi_gpu and cfg.agent.num_gpus > 1:
            # 注意：这里需要确保模型在正确的GPU上
            # 由于多个worker共享同一个e2e_model_obj，我们需要在推理时指定device
            pass  # 模型推理时会自动使用配置的device


    def run(self):
        while not self.done:
            self.step_num += 1

            # 模型预测与交互（发送ROS话题）
            with self._measure_time("model_predict"):
                memory_size = len(self.e2e_model_obj.parking_agent.agent.standard_memory)
                use_random_action = memory_size < self.e2e_model_obj.parking_agent.agent.standard_memory.memory_size
                action, log_prob, action_source, perception_info = self.model_predict(use_random_action=use_random_action)

            # if self.cfg.agent.is_eval and self.cfg.agent.action.use_revise_action:
            #     action = revised_action_func(self.cfg.agent, self.cfg.env.action, occ_map_near_field, action, self.env_obj)

            with self._measure_time("interaction"):
                # target_predict_from_action = self.target_input_predict_obj.update_target_image(
                #                                                 self.cfg.env.scenario_case,
                #                                                 target_slot_pred,
                #                                                 action,
                #                                                 self.cfg.agent.bev.bev_grid_per_meter
                #                                                 )


                self.interaction_obj.interaction(perception_info, action)

            # 模型动作执行与env更新
            with self._measure_time('env_update'):
                next_obs, reward, self.done, self.info = self.env_obj.step(action, target_predict_from_action=None, use_rs=self.rs_obj.use_rs)

            # 维护 Replay buffer
            with self._measure_time('push_memory'):
                rs_action = action_source == "rs"
                # rs_action = self.info["path_to_dest"] is not None
                # memory = (self.obs, action, reward, self.done, log_prob, next_obs, rs_action)
                memory = (self.obs, action, reward, self.done, next_obs, rs_action)
                self.e2e_model_obj.parking_agent.push_memory(memory)
                if self.cfg.agent.replay_buffer.use_success_memory or self.cfg.agent.replay_buffer.use_success_wo_collision_memory:

                    # if not self.info["stuck_flag"]:
                    self.memory_buffer.append(memory)
                self.obs = next_obs

            # # 模型更新 🔥🥶💪🤝
            # if self.step_num > self.rl_update_min_steps and self.step_num % 10==0:
            # # if self.step_num % 10 == 0:
            #     with self._measure_time('model_update'):
            #         loss_dict = self.model_update()
            #         self.log_obj.record_loss(loss_dict)

            # RS动作辅助
            with self._measure_time('rs_check'):
                self.rs_check()

            # 指标更新
            with self._measure_time('log_record'):
                self._update_collison_flag()
                self._update_reward(reward)

                if self.done:
                    self._update_success_flag()
                    # self.case_obj.update_all_record(self.case_id, self.success_flag, self.collision_flag)

        if self.cfg.agent.replay_buffer.use_success_memory and self.success_flag:
            for item in self.memory_buffer:
                self.e2e_model_obj.parking_agent.push_success_memory(item)

        # if self.cfg.agent.replay_buffer.use_success_wo_collision_memory and self.success_flag and not self.collision_flag:
        #     for item in self.memory_buffer:
        #         self.e2e_model_obj.parking_agent.push_success_wo_collision_memory(item)

        # Last dance
        with self._measure_time("model_predict"):
            memory_size = len(self.e2e_model_obj.parking_agent.agent.standard_memory)
            use_random_action = memory_size < self.e2e_model_obj.parking_agent.agent.standard_memory.memory_size
            action, log_prob, action_source, perception_info = self.model_predict(use_random_action=use_random_action)

        with self._measure_time("interaction"):
            self.interaction_obj.interaction(perception_info, action)

        # # Final process
        with self._measure_time('final_process'):
            # self.log_obj.final(self.e2e_model_obj.parking_agent, self.case_obj.get_metric_dict(), self.episode_rewards, self.episode_reward_li)
            self.log_obj.final(self.e2e_model_obj.parking_agent, None, self.episode_rewards, self.episode_reward_li)

        self._print_average_times()


    def start_data_collection_thread(self):
        collector = Thread(target=self.data_collection)
        collector.daemon = True  # 进程关闭时自动退出
        collector.start()

    def data_collection(self):
        for episode in range(self.cfg.agent.start_epoch, self.cfg.param.train_episode):
            self.reset(episode)
            self.run()


class EpisodeManagerMultiThread:
    def __init__(self, cfg: TrainConfig, e2e_model_obj: E2EModelManager, data_interface_obj: DataInterface, step_num_init=0):
        # multiprocessing.set_start_method('spawn', force=True)

        self.cfg = cfg
        self.e2e_model_obj = e2e_model_obj
        self.data_interface_obj = data_interface_obj

        self.env_obj_list = []
        self.data_collection_manager_list = []
        
        # 根据GPU数量创建worker
        if cfg.agent.use_multi_gpu and cfg.agent.num_gpus > 1:
            num_workers = cfg.agent.num_gpus * cfg.agent.num_workers_per_gpu
            print(f"创建 {num_workers} 个数据采集worker（{cfg.agent.num_gpus}个GPU × {cfg.agent.num_workers_per_gpu}个worker/GPU）")
        else:
            num_workers = 1
            print("使用单worker模式")
        
        for index in range(num_workers):
            self.env_obj_list.append(Environment(env_cfg=self.cfg.env, bev_cfg=self.cfg.agent.bev, data_interface_obj=self.data_interface_obj, process_index=index))
            # 为每个worker分配GPU（如果使用多GPU）
            worker_gpu_id = index % cfg.agent.num_gpus if cfg.agent.use_multi_gpu and cfg.agent.num_gpus > 1 else 0
            self.data_collection_manager_list.append(DataCollectionThread(cfg, e2e_model_obj, data_interface_obj, env_obj=self.env_obj_list[index], gpu_id=worker_gpu_id))


    def model_update(self):
        # 获取写锁，独占访问模型（阻止所有数据采集worker）
        self.e2e_model_obj.model_lock.acquire_write()
        try:
            return self.e2e_model_obj.parking_agent.update()
        finally:
            self.e2e_model_obj.model_lock.release_write()


    def run(self):
        # self.start_collector()

        for item in self.data_collection_manager_list:
            item.start_data_collection_thread()

        while True:
            # self.step_num += 1
            # time.sleep(2)
            # print(len(self.e2e_model_obj.parking_agent.agent.standard_memory))

            # print(self.e2e_model_obj.parking_agent.agent.standard_memory.memory_size)

            # 模型更新 🔥🥶💪🤝
            # t0 = time.time()
            # old_index = self.e2e_model_obj.parking_agent.agent.standard_memory.global_index
            if len(self.e2e_model_obj.parking_agent.agent.standard_memory) == self.e2e_model_obj.parking_agent.agent.standard_memory.memory_size:
                t1 = time.time()
                loss_dict = self.model_update()
                t2 = time.time()
                print("model update time: ", 1000 * (t2 - t1))
                print("Model update finished. 👾👾👾")
                self.data_collection_manager_list[0].log_obj.record_loss(loss_dict)

                time.sleep(0.2)

            else:
                time.sleep(5)

            # print("global index: ", self.e2e_model_obj.parking_agent.agent.standard_memory.global_index)
            # print("Efficiency: ", 1000 * (time.time() - t0) / (1e-6 + self.e2e_model_obj.parking_agent.agent.standard_memory.global_index - old_index))

            #     time.sleep(2)
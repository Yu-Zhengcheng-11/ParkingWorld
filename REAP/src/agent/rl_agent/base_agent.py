from abc import ABC, abstractmethod

from src.reap_utils.replay_memory_utils import ReplayMemory
from src.reap_utils.rollout_utils import PPORolloutBuffer

from src.config.configs import AgentConfig
# from src.reap_utils.action_utils import action_norm_torch

from copy import deepcopy
import glob
import torch.nn as nn
import numpy as np
import os
import torch

from src.model.utils.loss import OCCLoss, PSDLoss, PSDSelectLoss, AutoEncoderLoss
from src.reap_utils.vehicle_utils import get_ego_image_utils
from collections import OrderedDict, defaultdict

import torch.optim as optim


def safe_load_torch_state_dict(item, state_dict, name: str) -> None:
    """
    加载 Module 或 Optimizer 的 state_dict。
    若 checkpoint 与当前优化器参数组不一致（例如 freeze_critic_perception 重建了优化器），
    则跳过加载并打印警告，动量等优化器状态将重置。
    """
    if isinstance(item, optim.Optimizer):
        try:
            item.load_state_dict(state_dict)
        except ValueError as e:
            print(
                f"[Warning] 跳过加载优化器 `{name}`：与 checkpoint 参数组数量/形状不一致 "
                f"（常见于 Critic 冻结后重建优化器）。动量等状态将重置。\n  {e}"
            )
    else:
        item.load_state_dict(state_dict)


def critic_aux_loss_to_float(x):
    """Critic 辅助 loss 可能为 None（无 decoder 输出时），用于日志。"""
    if x is None:
        return 0.0
    return float(x.detach().cpu().numpy())


def min_two_critic_aux_losses(a, b):
    """双 Critic 时取两侧辅助 loss 的 min；任一侧为 None 则取另一侧。"""
    if a is None and b is None:
        return 0.0
    if a is None:
        return critic_aux_loss_to_float(b)
    if b is None:
        return critic_aux_loss_to_float(a)
    return min(critic_aux_loss_to_float(a), critic_aux_loss_to_float(b))


class OffPolicyAgent(ABC):
    def __init__(self, agent_cfg: AgentConfig) -> None:
        self.device = agent_cfg.device
        self.agent_cfg = agent_cfg
        self.check_list = []

        self.episode_num = -1

        replay_buf_for_standard = agent_cfg.replay_buffer
        if hasattr(self.agent_cfg, "hitl") and self.agent_cfg.hitl.enabled:
            from src.reap_utils.replay_memory_utils import disk_standard_rl_transition_count

            hitl_root = (
                getattr(self.agent_cfg.hitl, "human_buffer_path", None)
                or getattr(self.agent_cfg.replay_buffer, "replay_memory_path", None)
                or ""
            ).strip()
            cfg_rl_path = (getattr(replay_buf_for_standard, "replay_memory_path", None) or "").strip()
            replay_root = cfg_rl_path or hitl_root
            if replay_root and os.path.isdir(replay_root):
                n_rl_disk = disk_standard_rl_transition_count(replay_root)
                if n_rl_disk > 0 and not replay_buf_for_standard.use_history_memory:
                    replay_buf_for_standard = deepcopy(agent_cfg.replay_buffer)
                    if not cfg_rl_path and hitl_root:
                        replay_buf_for_standard.replay_memory_path = hitl_root
                    replay_buf_for_standard.use_history_memory = True
                    replay_buf_for_standard.load_step_point = n_rl_disk

        self.standard_memory = ReplayMemory(memory_cfg=replay_buf_for_standard, tag="standard")

        if self.agent_cfg.replay_buffer.use_success_memory:
            self.success_memory = ReplayMemory(memory_cfg=agent_cfg.replay_buffer, tag="success")

        if self.agent_cfg.replay_buffer.use_success_wo_collision_memory:
            self.success_wo_collision_memory = ReplayMemory(memory_cfg=agent_cfg.replay_buffer, tag="success_wo_collision")

        self.human_memory = None
        self.correction_buffers: list = []
        self._correction_base_path: str = ""
        self._correction_buffer_size: int = 500

        if hasattr(self.agent_cfg, 'hitl') and self.agent_cfg.hitl.enabled:
            from src.config.config_utils import ReplayBufferConfig
            from src.reap_utils.replay_memory_utils import get_human_buffer_existing_count

            human_path = self.agent_cfg.hitl.human_buffer_path or self.agent_cfg.replay_buffer.replay_memory_path
            existing_count = get_human_buffer_existing_count(human_path)

            human_buf_cfg = ReplayBufferConfig(
                memory_size=self.agent_cfg.hitl.human_buffer_size,
                replay_memory_path=human_path,
                use_history_memory=(existing_count > 0),
                load_step_point=existing_count,
            )
            self.human_memory = ReplayMemory(memory_cfg=human_buf_cfg, tag="human")

            self._correction_base_path = human_path
            self._correction_buffer_size = getattr(
                self.agent_cfg.hitl, 'correction_buffer_size', 500
            )

            self._sync_correction_buffers_from_disk()

        self.tiktok = 0


    @abstractmethod
    def get_rl_action(self, obs: np.ndarray, action: np.ndarray, use_mean_action: bool):
        pass

    @abstractmethod
    def update(self):
        pass

    def check_freeze_actor(self):
        if self.episode_num is None:
            return True
        return self.episode_num < self.agent_cfg.off_policy_config.unfreeze_actor_num

    def soft_update(self, target_net, current_net):
        for target, current in zip(target_net.parameters(), current_net.parameters()):
            target.data.copy_(current.data * self.agent_cfg.off_policy_config.tau + target.data * (1.0 - self.agent_cfg.off_policy_config.tau))

    def set_episode(self, episode_num):
        self.episode_num = episode_num

    def get_train_episode(self):
        return self.episode_num

    @staticmethod
    def _merge_batches(batch_list: list) -> dict:
        """Merge a list of batch dicts (same keys) into one."""
        if len(batch_list) == 1:
            return batch_list[0]
        merged = {}
        all_keys = set()
        for b in batch_list:
            all_keys |= set(b.keys())
        for key in all_keys:
            parts = [b[key] for b in batch_list if key in b]
            if not parts:
                continue
            if isinstance(parts[0], np.ndarray):
                merged[key] = np.concatenate(parts)
            elif isinstance(parts[0], list):
                merged[key] = []
                for p in parts:
                    merged[key].extend(p)
            else:
                merged[key] = parts[0]
                for p in parts[1:]:
                    if isinstance(merged[key], list):
                        merged[key].extend(p)
                    else:
                        merged[key] = [merged[key]] + ([p] if not isinstance(p, list) else p)
        return merged

    def _sample_tagged(self, memory: ReplayMemory, n: int, source_label: str) -> dict:
        """Sample from replay memory and attach one source string per transition."""
        if n <= 0:
            return {}
        b = memory.sample(n)
        m = len(b.get("reward", []))
        b["_source_tags"] = [source_label] * m
        return b

    def _hitl_assemble_batch_from_index_slots(self, slots: list) -> dict:
        """按 (ReplayMemory, idx, tag) 槽位组 batch：对每个 buffer 只调用 get_items(索引列表)，不加载整池。

        slots 长度 B；同一 ReplayMemory 上多次索引会合并为一次 get_items，再按槽位 scatter。
        """
        if not slots:
            return {}
        B = len(slots)
        item_names = slots[0][0].items
        out = {item: [None] * B for item in item_names}
        tags: list = [None] * B

        by_mem = defaultdict(list)
        for pos, (mem, idx, tag) in enumerate(slots):
            tags[pos] = tag
            by_mem[mem].append((pos, int(idx)))

        for mem, pos_idx_list in by_mem.items():
            idx_arr = np.array([p[1] for p in pos_idx_list], dtype=np.int64)
            pos_arr = [p[0] for p in pos_idx_list]
            with mem.lock:
                chunk = mem.get_items(idx_arr)
            L = len(idx_arr)
            for ki in range(L):
                pos = pos_arr[ki]
                for item in item_names:
                    data = chunk[item]
                    if isinstance(data, np.ndarray):
                        if data.ndim == 0:
                            row = data
                        elif item == "action" or data.shape[0] == L:
                            row = data[ki]
                        else:
                            row = data
                    elif isinstance(data, list):
                        row = data[ki]
                    else:
                        row = data
                    out[item][pos] = row

        out["_source_tags"] = tags
        return out

    def get_batches(self):
        batch_size = self.agent_cfg.off_policy_config.batch_size

        # Human buffer 可为空（仅 RL / 纠错数据时）；仍走 HITL 配对采样，才能带齐 _source_tags
        use_hitl = (
            self.human_memory is not None
            and hasattr(self.agent_cfg, "hitl")
            and self.agent_cfg.hitl.enabled
        )

        if use_hitl:
            if batch_size % 2 != 0:
                raise ValueError(
                    "HITL 采样按「每次 2 条、共 batch_size/2 轮」组 batch，batch_size 须为偶数；"
                    f"当前为 {batch_size}"
                )
            bsz = batch_size
            n_rl = len(self.standard_memory)
            n_h = len(self.human_memory)

            def _corr_region_ready(e: dict) -> bool:
                fn = e.get("failed_normal_rl")
                if fn is None or len(fn) < 1:
                    return False
                if len(e["rl"]) + len(e["human"]) < 1:
                    return False
                return True

            # 区域：每个 episode_k_correction（需 failed normal + correction 侧至少一条）以及 normal
            # 概率权重：优先用 replay_memory_hitl 根目录下磁盘实际条数；为 0 时回退到当前内存 len
            from src.reap_utils.replay_memory_utils import (
                disk_correction_region_transition_weight,
                disk_normal_human_transition_count,
                disk_normal_rl_transition_count,
            )

            root = (getattr(self, "_correction_base_path", None) or "").strip()
            regions: list = []
            weights: list = []

            for e in self.correction_buffers:
                if not _corr_region_ready(e):
                    continue
                regions.append(("corr", e))
                fn = e["failed_normal_rl"]
                ek = int(e["id"])
                w_disk = disk_correction_region_transition_weight(root, ek)
                w_mem = len(fn) + len(e["rl"]) + len(e["human"])
                w = float(w_disk if w_disk > 0 else max(w_mem, 1))
                weights.append(w)

            if n_rl > 0 and n_h > 0:
                regions.append(("normal", None))
                w_disk_n = disk_normal_rl_transition_count(root) + disk_normal_human_transition_count(
                    root
                )
                w_mem_n = float(n_rl + n_h)
                weights.append(float(w_disk_n if w_disk_n > 0 else max(w_mem_n, 1.0)))

            if not regions:
                b = self.standard_memory.sample(bsz)
                m = len(b.get("reward", []))
                b["_source_tags"] = ["normal/normal/rl_replay_buffer"] * m
                return b

            p = np.asarray(weights, dtype=np.float64)
            p = p / p.sum()

            slots: list = []
            half = bsz // 2
            # 共 half 次；每次 **独立** 按概率向量 p 抽一个区域，再在该区域内抽一对 transition（非整批共用一个区域）
            for _ in range(half):
                ridx = int(np.random.choice(len(regions), p=p))
                kind, entry = regions[ridx]
                if kind == "normal":
                    i_rl = int(np.random.randint(0, n_rl))
                    i_hu = int(np.random.randint(0, n_h))
                    slots.append(
                        (self.standard_memory, i_rl, "normal/normal/rl_replay_buffer")
                    )
                    slots.append(
                        (self.human_memory, i_hu, "normal/normal/human_replay_buffer")
                    )
                else:
                    ek = int(entry["id"])
                    fn_buf = entry["failed_normal_rl"]
                    n_fail = len(fn_buf)
                    n_r = len(entry["rl"])
                    n_hu = len(entry["human"])
                    n_union = n_r + n_hu
                    i_fail = int(np.random.randint(0, n_fail))
                    j = int(np.random.randint(0, n_union))
                    slots.append(
                        (
                            fn_buf,
                            i_fail,
                            f"episode_{ek}_correction/normal/rl_replay_buffer",
                        )
                    )
                    if j < n_r:
                        slots.append(
                            (
                                entry["rl"],
                                j,
                                f"episode_{ek}_correction/correction/rl_replay_buffer",
                            )
                        )
                    else:
                        slots.append(
                            (
                                entry["human"],
                                j - n_r,
                                f"episode_{ek}_correction/correction/human_replay_buffer",
                            )
                        )

            return self._hitl_assemble_batch_from_index_slots(slots)

        # --- non-HITL path (unchanged) ---
        if self.agent_cfg.replay_buffer.use_success_memory:
            sample_success = self.success_memory.__len__() > self.agent_cfg.replay_buffer.success_memory_sample_threshold
        else:
            sample_success = False

        if self.agent_cfg.replay_buffer.use_success_wo_collision_memory:
            sample_success_wo_collision = self.success_wo_collision_memory.__len__() > self.agent_cfg.replay_buffer.success_wo_collision_memory_sample_threshold
        else:
            sample_success_wo_collision = False

        standard_sample_num = batch_size

        if sample_success:
            success_sample_num = int(batch_size * self.agent_cfg.replay_buffer.success_memory_percent)
            standard_sample_num -= success_sample_num

        if sample_success_wo_collision:
            success_wo_collision_num = int(batch_size * self.agent_cfg.replay_buffer.success_wo_collision_memory_percent)
            standard_sample_num -= success_wo_collision_num

        if standard_sample_num == batch_size:
            batches = self.standard_memory.sample(batch_size)
            m = len(batches.get("reward", []))
            batches["_source_tags"] = ["normal/normal/rl_replay_buffer"] * m
        else:
            standard_batches = self.standard_memory.sample(standard_sample_num)
            if sample_success:
                success_batches = self.success_memory.sample(success_sample_num)
            if sample_success_wo_collision:
                success_wo_collision_batches = self.success_wo_collision_memory.sample(success_wo_collision_num)

            batches = {}
            for key in standard_batches.keys():
                if key == "action":
                    if sample_success and not sample_success_wo_collision:
                        batches[key] = np.concatenate([standard_batches[key], success_batches[key]])
                    if not sample_success and sample_success_wo_collision:
                        batches[key] = np.concatenate([standard_batches[key], success_wo_collision_batches[key]])
                    if sample_success and sample_success_wo_collision:
                        batches[key] = np.concatenate(
                            [standard_batches[key], success_batches[key], success_wo_collision_batches[key]])
                else:
                    batches[key] = standard_batches[key]
                    if sample_success:
                        batches[key].extend(success_batches[key])
                    if sample_success_wo_collision:
                        batches[key].extend(success_wo_collision_batches[key])

            src_tags: list = ["normal/normal/rl_replay_buffer"] * standard_sample_num
            if sample_success:
                src_tags.extend(["success/rl_replay_buffer"] * success_sample_num)
            if sample_success_wo_collision:
                src_tags.extend(["success_wo_collision/rl_replay_buffer"] * success_wo_collision_num)
            batches["_source_tags"] = src_tags

        return batches

    def reorganize_batch(self, batches):
        state_batch = self.obs2tensor(batches["state"])
        state_batch["rs_action"] = torch.tensor(batches["rs_action"], dtype=torch.bool)

        action_batch = torch.FloatTensor(batches["action"]).to(self.device)
        # action_batch = action_norm_torch(action
        #
        # _batch, self.agent_cfg.action.action_space)


        reward_batch = torch.FloatTensor(np.array(batches["reward"])).unsqueeze(1)
        reward_batch = reward_batch.to(self.device)
        done_batch = torch.FloatTensor(batches["done"]).to(self.device).unsqueeze(1)
        next_state_batch = self.obs2tensor(batches["next_state"])

        return state_batch, action_batch, reward_batch, done_batch, next_state_batch


    def obs2tensor(self, obs):
        if isinstance(obs, list):
            merged_obs = {}
            # for obs_type in self.agent_cfg.observation_shape.keys():

            for obs_type in obs[0]:
                if obs[0][obs_type] is None:
                    continue
                merged_obs[obs_type] = []
                for o in obs:
                    merged_obs[obs_type].append(o[obs_type])
                # merged_obs[obs_type] = torch.cat(merged_obs[obs_type], dim=0).to(self.device)
                merged_obs[obs_type] = torch.cat(merged_obs[obs_type], dim=0)
            obs = merged_obs

        return obs


    def push_memory(self, observations):
        self.standard_memory.push(deepcopy(observations))

    def push_human_memory(self, observations):
        if self.human_memory is not None:
            self.human_memory.push(deepcopy(observations))

    def push_success_memory(self, observations):
        self.success_memory.push(deepcopy(observations))

    def push_success_wo_collision_memory(self, observations):
        self.success_wo_collision_memory.push(deepcopy(observations))

    # ---- correction ("错题本") buffer API ----

    def _sync_correction_buffers_from_disk(self) -> None:
        """将 ``replay_memory_hitl`` 根下已落盘的 ``episode_*_correction`` 注册进 ``correction_buffers``，供采样与权重与磁盘一致。"""
        root = (getattr(self, "_correction_base_path", None) or "").strip()
        if not root or not os.path.isdir(root):
            return
        from src.reap_utils.replay_memory_utils import get_correction_subbuffer_existing_counts

        for ep_dir in sorted(glob.glob(os.path.join(root, "episode_*_correction"))):
            if not os.path.isdir(ep_dir):
                continue
            base = os.path.basename(ep_dir)
            if not (base.startswith("episode_") and base.endswith("_correction")):
                continue
            try:
                k = int(base[len("episode_") : -len("_correction")])
            except ValueError:
                continue
            if any(int(e["id"]) == k for e in self.correction_buffers):
                continue
            fn_n, crl_n, chu_n = get_correction_subbuffer_existing_counts(ep_dir)
            if fn_n < 1 or (crl_n + chu_n) < 1:
                continue
            self.register_correction_buffer(k)

    def register_correction_buffer(self, episode_k: int) -> dict:
        """Create correction buffers for episode_k under ``episode_{k}_correction/``.

        Disk layout (relative to ``_correction_base_path``)::

            episode_{k}_correction/normal/rl_replay_buffer          — failed Normal RL
            episode_{k}_correction/correction/rl_replay_buffer       — correction RL
            episode_{k}_correction/correction/human_replay_buffer    — correction Human

        Returns ``{"failed_normal_rl", "rl", "human", "id"}`` and appends to ``correction_buffers``.
        ``k`` 为训练回合号 ``episode_num``；若该 ``episode_k`` 已注册过则直接返回已有 entry（同目录复用）。
        """
        from src.config.config_utils import ReplayBufferConfig
        from src.reap_utils.replay_memory_utils import get_correction_subbuffer_existing_counts

        ek = int(episode_k)
        for ex in self.correction_buffers:
            if int(ex["id"]) == ek:
                return ex

        ep_dir = os.path.join(self._correction_base_path, f"episode_{ek}_correction")
        fn_n, crl_n, chu_n = get_correction_subbuffer_existing_counts(ep_dir)

        def _cfg(n: int) -> ReplayBufferConfig:
            return ReplayBufferConfig(
                memory_size=self._correction_buffer_size,
                replay_memory_path=ep_dir,
                use_history_memory=(n > 0),
                load_step_point=n,
            )

        failed_cfg = _cfg(fn_n)
        rl_cfg = _cfg(crl_n)
        human_cfg = _cfg(chu_n)
        failed_buf = ReplayMemory(memory_cfg=failed_cfg, tag="episode_correction_failed_rl")
        rl_buf = ReplayMemory(memory_cfg=rl_cfg, tag="episode_correction_rl")
        human_buf = ReplayMemory(memory_cfg=human_cfg, tag="episode_correction_human")
        entry = {
            "failed_normal_rl": failed_buf,
            "rl": rl_buf,
            "human": human_buf,
            "id": ek,
        }
        self.correction_buffers.append(entry)
        return entry

    def push_correction_failed_normal_rl(self, buf_entry: dict, observations):
        buf_entry["failed_normal_rl"].push(deepcopy(observations))

    def push_correction_rl(self, buf_entry: dict, observations):
        buf_entry["rl"].push(deepcopy(observations))

    def push_correction_human(self, buf_entry: dict, observations):
        buf_entry["human"].push(deepcopy(observations))

    def get_total_correction_count(self) -> int:
        return sum(
            len(e["rl"]) + len(e["human"]) + len(e.get("failed_normal_rl", []))
            for e in self.correction_buffers
        )

    def get_correction_counts_split(self) -> tuple:
        """Return (correction_rl, correction_human, correction_failed_normal_rl)."""
        rl_n = sum(len(e["rl"]) for e in self.correction_buffers)
        hu_n = sum(len(e["human"]) for e in self.correction_buffers)
        fn_n = sum(len(e.get("failed_normal_rl", [])) for e in self.correction_buffers)
        return rl_n, hu_n, fn_n

    def get_total_hitl_replay_transition_count(self) -> int:
        """全部参与训练的 replay：standard + human + 各 correction 子缓冲 transition 条数之和。"""
        n = len(self.standard_memory)
        if self.human_memory is not None:
            n += len(self.human_memory)
        for e in self.correction_buffers:
            fn = e.get("failed_normal_rl")
            if fn is not None:
                n += len(fn)
            n += len(e["rl"]) + len(e["human"])
        return n

    def load_model(self, model: nn.Module, model_name, checkpoint = None, checkpoint_path: str = None, require_grad=True) -> bool:
        load_flag = False

        if checkpoint is None:
            if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Can't find checkpoint path: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        model_state_dict = OrderedDict(
            [(k.replace('{}.'.format(model_name), ''), v) for k, v in checkpoint['state_dict'].items() if
             k.find(model_name) != -1])
        
        # print("--------------------------------")
        # if(model_name == "planning_model"):
        #     target_name = "target_selector_model"
        #     print([k for k, v in checkpoint['state_dict'].items() ])
        # print("--------------------------------")

        if len(model_state_dict) > 0:
            load_flag = True

        if load_flag:
            model_state_dict = OrderedDict({item: model_state_dict[item] for item in model_state_dict if item.find("bev_head") == -1 and item.find("slot_encoder") == -1 })

            model.load_state_dict(model_state_dict, strict=False)

            for params in model.parameters():
                if params.requires_grad:
                    params.requires_grad = require_grad

        return load_flag



class OnPolicyAgent(ABC):
    def __init__(self, agent_cfg: AgentConfig) -> None:
        self.device = agent_cfg.device
        self.agent_cfg = agent_cfg
        self.check_list = []

        self.episode_num = -1

        self.tiktok = 0

        self.rollout_buffer = PPORolloutBuffer(buffer_size=self.agent_cfg.on_policy_config.ppo_buffer_size)

    @abstractmethod
    def get_rl_action(self, obs: np.ndarray, action: np.ndarray, use_mean_action: bool):
        pass

    @abstractmethod
    def update(self, batches):
        pass

    def check_freeze_actor(self):
        if self.episode_num is None:
            return True
        return self.episode_num < self.agent_cfg.off_policy_config.unfreeze_actor_num

    def set_episode(self, episode_num):
        self.episode_num = episode_num

    def get_train_episode(self):
        return self.episode_num

    def obs2tensor(self, obs):
        if isinstance(obs, list):
            merged_obs = {}
            # for obs_type in self.agent_cfg.observation_shape.keys():

            for obs_type in obs[0]:
                if obs[0][obs_type] is None:
                    continue
                merged_obs[obs_type] = []
                for o in obs:
                    merged_obs[obs_type].append(o[obs_type])
                # merged_obs[obs_type] = torch.cat(merged_obs[obs_type], dim=0).to(self.device)
                merged_obs[obs_type] = torch.cat(merged_obs[obs_type], dim=0)
            obs = merged_obs

        return obs

    def push_memory(self, observations):
        obs, action, reward, done, value, log_prob, rs_action = observations
        self.rollout_buffer.add(obs, action, reward, done, value, log_prob, rs_action)

    def compute_returns_and_advantages(self, last_value):
        self.rollout_buffer.compute_returns_and_advantages(last_value)

    def get_batches(self):
        """从 rollout buffer 中取出全部 batch 数据。"""
        return list(self.rollout_buffer.get(self.agent_cfg.on_policy_config.batch_size))


    def reorganize_batch(self, batches):
        """将batch列表重新组织成一个大字典/列表，方便整体loss计算。"""
        obs_dict = {k: [] for k in batches[0][0].keys()}
        actions, values, log_probs, returns, advantages, rs_actions = [], [], [], [], [], []

        for mb_obs, mb_actions, mb_values, mb_log_probs, mb_returns, mb_advantages, mb_rs_actions in batches:
            for k in obs_dict:
                obs_dict[k].append(mb_obs[k])
            actions.append(mb_actions)
            values.append(mb_values)
            log_probs.append(mb_log_probs)
            returns.append(mb_returns)
            advantages.append(mb_advantages)
            rs_actions.append(mb_rs_actions)

        # 合并所有小 batch
        state_batch = {k: torch.cat(obs_dict[k], dim=0) for k in obs_dict}
        action_batch = torch.cat(actions, dim=0)
        values_batch = torch.cat(values, dim=0)
        log_probs_batch = torch.cat(log_probs, dim=0)
        returns_batch = torch.cat(returns, dim=0)
        advantages_batch = torch.cat(advantages, dim=0)
        rs_actions_batch = torch.cat(rs_actions, dim=0)

        return state_batch, action_batch, values_batch, log_probs_batch, returns_batch, advantages_batch, rs_actions_batch


    def load_model(self, model: nn.Module, model_name, checkpoint = None, checkpoint_path: str = None, require_grad=True) -> bool:
        load_flag = False

        if checkpoint is None:
            if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Can't find checkpoint path: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        model_state_dict = OrderedDict(
            [(k.replace('{}.'.format(model_name), ''), v) for k, v in checkpoint['state_dict'].items() if
             k.find(model_name) != -1])


        if len(model_state_dict) > 0:
            load_flag = True

        if load_flag:
            model_state_dict = OrderedDict({item: model_state_dict[item] for item in model_state_dict if item.find("bev_head") == -1 and item.find("slot_encoder") == -1 })

            model.load_state_dict(model_state_dict, strict=False)

            for params in model.parameters():
                if params.requires_grad:
                    params.requires_grad = require_grad

        return load_flag


class ActorPerceptionLoss:
    def __init__(self, agent_cfg: AgentConfig):
        self.agent_cfg = agent_cfg

        self.occ_loss_obj = OCCLoss()
        self.psd_loss_obj = PSDLoss()
        self.target_loss_obj = PSDSelectLoss()
        # self.freespace_box_loss_obj = FreeSpaceBoxLoss(self.agent_cfg.bev.freespace_range)
        # self.target_input_reconstruction_function = AutoEncoderLoss()

        # if self.agent_cfg.actor_nn.use_near_field_occ:
        #     self.occ_loss_near_field_obj = OCCLoss()

    def get_loss(self, pred, state_batch):

        perception_loss = 0
        occ_loss, psd_loss, target_map_loss, target_input_reconstruction_loss, freespace_box_loss, occ_near_field_loss = None, None, None, None, None, None

        if self.agent_cfg.actor_nn.use_occ and pred.get("occ_pred") is not None:
            target_occ_2d = state_batch["occ_2d"][:, 0:1].to(self.agent_cfg.device).long()
            occ_loss = self.occ_loss_obj(pred["occ_pred"], target_occ_2d)

        if self.agent_cfg.actor_nn.use_psd and pred.get("psd_pred") is not None:
            target_psd_2d = state_batch["psd_2d"][:, 0:1].to(self.agent_cfg.device)
            psd_loss = self.psd_loss_obj(pred["psd_pred"], target_psd_2d)

        if self.agent_cfg.actor_nn.use_target_map and pred.get("target_pred") is not None:
            target_target_head = state_batch["target_gt"][:, 0:1].to(self.agent_cfg.device)
            target_map_loss = self.target_loss_obj(pred["target_pred"], target_target_head)
            # target_input_gt_tag = "target_input_torch_image"
            # target_input_gt_tag = "target_gt"
            # target_input_reconstruction_loss = self.target_input_reconstruction_function(pred["reconstruction_select_input_pred"], state_batch[target_input_gt_tag])

        # if self.agent_cfg.actor_nn.use_freespace:
        #     freespace_range = self.freespace_box_loss_obj.free_space_norm(state_batch["freespace_range"]).to(self.agent_cfg.device)
        #     freespace_box_loss = self.freespace_box_loss_obj(pred["freespace_range_pred"], freespace_range)
        #
        #
        # if self.agent_cfg.actor_nn.use_near_field_occ:
        #     target_occ_2d_near = state_batch["occ_2d_near"][:, 0:1]
        #
        #     ego_image_near_field = 2 * (1 - (torch.tensor(
        #         get_ego_image_utils(vehicle_cfg=self.agent_cfg.vehicle, bev_image_size=self.agent_cfg.bev.bev_image_size_near, bev_resolution=self.agent_cfg.bev.bev_resolution_near)[
        #             ..., 0]) / 255.0)).unsqueeze(0).repeat(target_occ_2d_near.shape[0], 1, 1, 1)
        #     occ_2d_near_with_ego = torch.maximum(target_occ_2d_near, ego_image_near_field)
        #     # target_occ_2d_near_revise = target_occ_2d_near.to(self.agent_cfg.device).long()
        #     target_occ_2d_near_revise = occ_2d_near_with_ego.to(self.agent_cfg.device).long()
        #
        #     occ_near_field_loss = self.occ_loss_near_field_obj(pred["pred_occ_map_near_field"], target_occ_2d_near_revise)

        # tttt
        # perception_loss += occ_loss if occ_loss is not None else 0
        # perception_loss += psd_loss if psd_loss is not None else 0
        perception_loss += target_map_loss if target_map_loss is not None else 0




        # perception_loss += target_input_reconstruction_loss if target_input_reconstruction_loss is not None else 0
        # perception_loss += freespace_box_loss if freespace_box_loss is not None else 0
        # perception_loss += occ_near_field_loss if occ_near_field_loss is not None else 0


        perception_loss_dict = {
            "occ_loss": occ_loss,
            "psd_loss": psd_loss,
            "target_loss": target_map_loss,
            # "reconstruction_select_input_loss": target_input_reconstruction_loss,
            # "freespace_range_loss": freespace_box_loss,
            # "occ_near_field_loss": occ_near_field_loss,
            "perception_actor": perception_loss
        }

        return perception_loss_dict



class CriticPerceptionLoss:
    def __init__(self, agent_cfg: AgentConfig):
        self.agent_cfg = agent_cfg

        self.occ_critic = AutoEncoderLoss()
        self.psd_critic = AutoEncoderLoss()
        self.target_critic = AutoEncoderLoss()
        # self.occ_near_field_critic = AutoEncoderLoss()



    def get_loss_dict(self, pred, state_batch):


        occ_loss_critic, psd_loss_critic, target_loss_critic, occ_near_loss_critic = None, None, None, None


        if self.agent_cfg.critic_nn.use_occ:
            target_occ_2d = state_batch["occ_2d"][:, 0:1].to(self.agent_cfg.device).long()
            if pred.get("occ_decoder_map") is not None:
                occ_loss_critic = self.occ_critic(pred["occ_decoder_map"], target_occ_2d)


            # target_occ_2d_near = state_batch["occ_2d_near"][:, 0:1].to(self.agent_cfg.device).long()
            # ego_image_near_field = 1 - (torch.tensor(
            #     get_ego_image_utils(
            #         vehicle_cfg=self.agent_cfg.vehicle,
            #         bev_image_size=self.agent_cfg.bev.bev_image_size_near,
            #         bev_resolution=self.agent_cfg.bev.bev_resolution_near)[
            #         ..., 0]).unsqueeze(0) / 255.0).unsqueeze(0).repeat(target_occ_2d_near.shape[0], 1, 1, 1)
            # occ_2d_near_with_ego = target_occ_2d_near.clone()
            # occ_2d_near_with_ego[ego_image_near_field != 0] = 0
            # occ_2d_near_with_ego = occ_2d_near_with_ego
            #
            # occ_near_loss_critic1 = self.occ_near_field_critic1(pred["predict_occ_near_critic1"], occ_2d_near_with_ego)

        if self.agent_cfg.critic_nn.use_psd:
            target_psd_2d = state_batch["psd_2d"][:, 0:1].to(self.agent_cfg.device)
            if pred.get("psd_decoder_map") is not None:
                psd_loss_critic = self.psd_critic(pred["psd_decoder_map"], target_psd_2d)

        if self.agent_cfg.critic_nn.use_target_map:
            target_target_head = state_batch["target_gt"][:, 0:1].to(self.agent_cfg.device)
            if pred.get("target_decoder_map") is not None:
                target_loss_critic = self.target_critic(pred["target_decoder_map"], target_target_head)

        perception_critic = 0
        perception_critic += occ_loss_critic if occ_loss_critic is not None else 0
        perception_critic += psd_loss_critic if psd_loss_critic is not None else 0
        perception_critic += target_loss_critic if target_loss_critic is not None else 0
        # perception_critic += occ_near_loss_critic if occ_near_loss_critic is not None else 0


        perception_critic_loss = {
            "occ_loss_critic": occ_loss_critic,
            "psd_loss_critic": psd_loss_critic,
            "target_loss_critic": target_loss_critic,
            # "occ_near_loss_critic": occ_near_loss_critic,
            "perception_critic": perception_critic,
        }

        return perception_critic_loss



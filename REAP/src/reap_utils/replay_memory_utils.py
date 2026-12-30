import glob
import logging
import os
import shutil
import threading

import numpy as np
from collections import deque
import pickle
from typing import Optional

from src.config.config_utils import ReplayBufferConfig


def get_human_buffer_existing_count(human_buffer_path: str) -> int:
    """Scan human buffer directory for existing transitions (ReplayMemory disk format).

    Returns the number of transitions (global_index) if human/state/ has idx_*.pkl files,
    else 0. Used to load existing human demos when starting HITL training.
    """
    if not human_buffer_path:
        return 0
    # Preferred: normal/normal/human_replay_buffer; legacy: normal/human_replay_buffer
    for rel in (
        ("normal", "normal", "human_replay_buffer"),
        ("normal", "human_replay_buffer"),
    ):
        state_dir = os.path.join(human_buffer_path, *rel, "state")
        if not os.path.isdir(state_dir):
            continue
        max_idx = -1
        for f in os.listdir(state_dir):
            if f.startswith("idx_") and f.endswith(".pkl"):
                try:
                    idx = int(f[4:-4])
                    max_idx = max(max_idx, idx)
                except ValueError:
                    pass
        if max_idx >= 0:
            return max_idx + 1
    return 0


def _transition_count_from_state_dir(state_dir: str) -> int:
    """与 ReplayMemory 磁盘格式一致：用 state/ 下 idx_*.pkl 的最大编号 +1 作为该缓冲条数。"""
    if not state_dir or not os.path.isdir(state_dir):
        return 0
    max_idx = -1
    try:
        names = os.listdir(state_dir)
    except OSError:
        return 0
    for f in names:
        if f.startswith("idx_") and f.endswith(".pkl"):
            try:
                idx = int(f[4:-4])
                max_idx = max(max_idx, idx)
            except ValueError:
                pass
    return max_idx + 1 if max_idx >= 0 else 0


def count_hitl_replay_transitions_on_disk(hitl_replay_root: str) -> int:
    """扫描 ``replay_memory_hitl`` 根目录下全部 HITL 相关 buffer，累加 transition 条数（仅磁盘，与内存 deque 无关）。

    覆盖：``normal/normal/{rl,human}_replay_buffer``、旧版 ``normal/{rl,human}_replay_buffer``，
    以及各 ``episode_*_correction/{normal,correction}/...`` 子目录。
    """
    if not hitl_replay_root or not os.path.isdir(hitl_replay_root):
        return 0
    total = 0
    for rel in (
        ("normal", "normal", "rl_replay_buffer"),
        ("normal", "normal", "human_replay_buffer"),
        ("normal", "human_replay_buffer"),
        ("normal", "rl_replay_buffer"),
    ):
        sd = os.path.join(hitl_replay_root, *rel, "state")
        total += _transition_count_from_state_dir(sd)
    for ep in glob.glob(os.path.join(hitl_replay_root, "episode_*_correction")):
        if not os.path.isdir(ep):
            continue
        for rel in (
            ("normal", "rl_replay_buffer"),
            ("correction", "rl_replay_buffer"),
            ("correction", "human_replay_buffer"),
        ):
            sd = os.path.join(ep, *rel, "state")
            total += _transition_count_from_state_dir(sd)
    return total


def disk_normal_rl_transition_count(hitl_replay_root: str) -> int:
    """主缓冲 RL：``normal/normal/rl`` + 旧版 ``normal/rl`` 下 state 条数之和。"""
    if not hitl_replay_root or not os.path.isdir(hitl_replay_root):
        return 0
    return (
        _transition_count_from_state_dir(
            os.path.join(hitl_replay_root, "normal", "normal", "rl_replay_buffer", "state")
        )
        + _transition_count_from_state_dir(
            os.path.join(hitl_replay_root, "normal", "rl_replay_buffer", "state")
        )
    )


def disk_standard_rl_transition_count(replay_memory_root: str) -> int:
    """与 ``ReplayMemory(tag='standard')`` 落盘路径一致，仅统计 ``normal/normal/rl_replay_buffer/state``。

    断点接续时 ``load_step_point`` 必须与该目录下最大 ``idx_*.pkl`` 编号一致（+1），
    不可使用 ``disk_normal_rl_transition_count`` 的双路径之和，否则 ``global_index`` 与真实文件不同步会触发
    ``_save_state_to_file`` 中断言失败。
    """
    if not replay_memory_root or not os.path.isdir(replay_memory_root):
        return 0
    return _transition_count_from_state_dir(
        os.path.join(replay_memory_root, "normal", "normal", "rl_replay_buffer", "state")
    )


def disk_normal_human_transition_count(hitl_replay_root: str) -> int:
    """主缓冲 Human：``normal/normal/human`` + 旧版 ``normal/human``。"""
    if not hitl_replay_root or not os.path.isdir(hitl_replay_root):
        return 0
    return (
        _transition_count_from_state_dir(
            os.path.join(hitl_replay_root, "normal", "normal", "human_replay_buffer", "state")
        )
        + _transition_count_from_state_dir(
            os.path.join(hitl_replay_root, "normal", "human_replay_buffer", "state")
        )
    )


def get_correction_subbuffer_existing_counts(episode_correction_dir: str) -> tuple:
    """某 ``episode_{k}_correction`` 目录下三段缓冲在磁盘上的 transition 条数。

    Returns:
        (failed_normal_rl_n, correction_rl_n, correction_human_n)，与 ``register_correction_buffer`` 中
        三个 ``ReplayMemory`` 一一对应；用于 ``use_history_memory`` / ``load_step_point`` 断点接续。
    """
    if not episode_correction_dir or not os.path.isdir(episode_correction_dir):
        return (0, 0, 0)
    ep = episode_correction_dir
    fn = _transition_count_from_state_dir(os.path.join(ep, "normal", "rl_replay_buffer", "state"))
    crl = _transition_count_from_state_dir(os.path.join(ep, "correction", "rl_replay_buffer", "state"))
    chu = _transition_count_from_state_dir(os.path.join(ep, "correction", "human_replay_buffer", "state"))
    return (fn, crl, chu)


def disk_correction_region_transition_weight(hitl_replay_root: str, episode_k: int) -> int:
    """某 ``episode_{k}_correction`` 下三段缓冲（failed normal RL + correction rl + correction human）磁盘条数之和。"""
    if not hitl_replay_root or not os.path.isdir(hitl_replay_root):
        return 0
    ep = os.path.join(hitl_replay_root, f"episode_{int(episode_k)}_correction")
    if not os.path.isdir(ep):
        return 0
    n_fail = _transition_count_from_state_dir(
        os.path.join(ep, "normal", "rl_replay_buffer", "state")
    )
    n_crl = _transition_count_from_state_dir(
        os.path.join(ep, "correction", "rl_replay_buffer", "state")
    )
    n_chu = _transition_count_from_state_dir(
        os.path.join(ep, "correction", "human_replay_buffer", "state")
    )
    return n_fail + n_crl + n_chu


def disk_hitl_correction_subbuffer_totals(hitl_replay_root: str) -> tuple:
    """对所有 ``episode_*_correction`` 分别累计三段缓冲的磁盘条数。

    Returns:
        (failed_normal_rl_total, correction_rl_total, correction_human_total)
    """
    if not hitl_replay_root or not os.path.isdir(hitl_replay_root):
        return (0, 0, 0)
    failed = crl = chu = 0
    for ep in glob.glob(os.path.join(hitl_replay_root, "episode_*_correction")):
        if not os.path.isdir(ep):
            continue
        failed += _transition_count_from_state_dir(
            os.path.join(ep, "normal", "rl_replay_buffer", "state")
        )
        crl += _transition_count_from_state_dir(
            os.path.join(ep, "correction", "rl_replay_buffer", "state")
        )
        chu += _transition_count_from_state_dir(
            os.path.join(ep, "correction", "human_replay_buffer", "state")
        )
    return (failed, crl, chu)


class ReplayMemory:
    def __init__(self, memory_cfg: ReplayBufferConfig, tag: str = "standard", use_disk_memory: bool = True, use_priority=False):
        # self.items = ["state", "action", "reward", "done", "log_prob", "next_state", "rs_action"]
        self.items = ["state", "action", "reward", "done", "next_state", "rs_action"]
        self.state_tag_di = self.get_index_from_state_tag()

        self.memory_cfg = memory_cfg

        memory_size, global_index = 0, 0
        if tag == "standard":
            memory_size = self.memory_cfg.memory_size
            global_index = self.memory_cfg.global_index

        elif tag == "success":
            memory_size = self.memory_cfg.success_memory_size
            global_index = self.memory_cfg.success_index

        elif tag == "success_wo_collision":
            memory_size = self.memory_cfg.success_wo_collision_memory_size
            global_index = self.memory_cfg.success_wo_collision_index

        else:
            memory_size = self.memory_cfg.memory_size
            global_index = self.memory_cfg.global_index

        self.memory = {}
        self.use_priority = use_priority
        for item in self.items:
            self.memory[item] = deque([], maxlen=memory_size)

        self.memory["raw_state"] = deque([], maxlen=memory_size + 1)


        if use_disk_memory:
            self.use_disk_memory = use_disk_memory
            _TAG_DIR_MAP = {
                "standard": os.path.join("normal", "normal", "rl_replay_buffer"),
                "human": os.path.join("normal", "normal", "human_replay_buffer"),
                # episode_{k}_correction/ 下相对 replay_memory_path 的子路径
                "episode_correction_failed_rl": os.path.join("normal", "rl_replay_buffer"),
                "episode_correction_rl": os.path.join("correction", "rl_replay_buffer"),
                "episode_correction_human": os.path.join("correction", "human_replay_buffer"),
            }
            sub_dir = _TAG_DIR_MAP.get(tag, tag)
            self.storage_dir = os.path.join(self.memory_cfg.replay_memory_path, sub_dir)
            self.memory_size = memory_size
            self.global_index = global_index



            for item in self.items + ["raw_state"]:
                cur_dir = os.path.join(self.storage_dir, item)

                if not memory_cfg.use_history_memory:
                    if os.path.isdir(cur_dir):
                        shutil.rmtree(cur_dir)
                else:
                    # for ittem in self.items:
                    if item != "raw_state":
                        self.memory[item] = deque([os.path.join(self.storage_dir, item, f"idx_{idx}.pkl") for idx in
                                                   range(max(0, self.global_index - memory_size), self.global_index)],
                                                  maxlen=memory_size)
                    else:
                        self.memory["raw_state"] = deque([os.path.join(self.storage_dir, "raw_state", f"idx_{idx}.pkl") for idx in
                                                   range(max(0, self.global_index - memory_size), self.global_index + 1)],
                                                  maxlen=memory_size + 1)

                if not os.path.exists(cur_dir):
                    os.makedirs(cur_dir)

        if self.use_priority:
            self.priority = deque([], maxlen=memory_size)

        self.lock = threading.Lock()

    def get_index_from_state_tag(self):
        state_tag_di = {}
        for i, item in enumerate(self.items):
            state_tag_di[item] = i
        return state_tag_di

    def _rebuild_disk_deques_from_global_index(self) -> None:
        """与 ``__init__`` 中 ``use_history_memory`` 分支一致，按当前 ``global_index`` 重建路径 deque。"""
        memory_size = self.memory_size
        g = self.global_index
        for item in self.items:
            self.memory[item] = deque(
                [
                    os.path.join(self.storage_dir, item, f"idx_{idx}.pkl")
                    for idx in range(max(0, g - memory_size), g)
                ],
                maxlen=memory_size,
            )
        self.memory["raw_state"] = deque(
            [
                os.path.join(self.storage_dir, "raw_state", f"idx_{idx}.pkl")
                for idx in range(max(0, g - memory_size), g + 1)
            ],
            maxlen=memory_size + 1,
        )

    def _align_global_index_with_disk_state_locked(self) -> None:
        """若 ``global_index`` 落后于 ``state/`` 下已有文件（配置错、断点、手工拷贝等），对齐后再写入。

        避免 ``_save_state_to_file`` 在已存在的 ``idx_*.pkl`` 上创建符号链接时触发断言。
        """
        if not self.use_disk_memory:
            return
        state_dir = os.path.join(self.storage_dir, "state")
        disk_next = _transition_count_from_state_dir(state_dir)
        changed = False
        if disk_next > self.global_index:
            self.global_index = disk_next
            changed = True
        state_at_g = os.path.join(state_dir, f"idx_{self.global_index}.pkl")
        if os.path.exists(state_at_g):
            while os.path.exists(os.path.join(state_dir, f"idx_{self.global_index}.pkl")):
                self.global_index += 1
                changed = True
        if changed:
            self._rebuild_disk_deques_from_global_index()
            if self.use_priority:
                self.priority.clear()

    def push(self, observations: tuple):
        with self.lock:
            if self.use_disk_memory:
                self._align_global_index_with_disk_state_locked()
                if len(self.memory["raw_state"]) == self.memory_size + 1:
                    self._delete_file(self.memory["raw_state"][0])
                if len(self.memory["raw_state"]) == 0:
                    file_path = self._save_state_to_file("raw_state", observations[self.state_tag_di['state']], self.global_index)
                    self.memory["raw_state"].append(file_path)
                file_path = self._save_state_to_file("raw_state", observations[self.state_tag_di['next_state']], self.global_index + 1)
                self.memory["raw_state"].append(file_path)


                for i, item in enumerate(self.items):
                    if len(self.memory[item]) == self.memory_size:
                        old_file_path = self.memory[item][0]
                        self._delete_file(old_file_path)

                    file_path = self._save_state_to_file(item, observations[i], self.global_index)
                    self.memory[item].append(file_path)

                    if self.use_priority and item == "reward":
                        self.priority.append(observations[i])

                self.global_index += 1
            else:
                for i, item in enumerate(self.items):
                    self.memory[item].append(observations[i])

                    if self.use_priority and item == "reward":
                        self.priority.append(observations[i])

    def _save_state_to_file(self, tag, state, idx):
        """Save state to a file and return its file path."""
        file_path = os.path.join(self.storage_dir, tag, f"idx_{idx}.pkl")
        if tag == "state" or tag == "next_state":
            idxx = min(idx, self.memory_size - 1) if tag == "state" else min(idx + 1, self.memory_size)

            src_path = self.memory["raw_state"][idxx]

            assert not os.path.exists(file_path)
            
            # 尝试创建符号链接，如果失败则复制文件（适用于U盘等不支持符号链接的文件系统）
            try:
                os.symlink(src_path, file_path)
            except (OSError, NotImplementedError):
                # 符号链接失败（如U盘FAT32/exFAT文件系统），使用文件复制
                shutil.copy2(src_path, file_path)
        else:
            with open(file_path, "wb") as f:
                pickle.dump(state, f)
        return file_path


    # def shuffle(self, idx_range: int = None):
    #     idx_range = self.__len__() if idx_range is None else idx_range
    #     idx_list = np.arange(idx_range)
    #     np.random.shuffle(idx_list)
    #     return self.get_items(idx_list)
    #
    # def clear(self):
    #     if self.use_disk_memory:
    #         for item in self.items:
    #             for file_path in self.memory[item]:
    #                 self._delete_file(file_path)
    #     else:
    #         for item in self.items:
    #             self.memory[item].clear()

    def sample(self, batch_size: int):
        """Random batch; retries on truncated/corrupt pickle (common after crash mid-write)."""
        last_exc: Optional[Exception] = None
        for _ in range(48):
            with self.lock:
                n = self.__len__()
                if n == 0:
                    raise RuntimeError("Replay buffer is empty")
                if self.use_priority:
                    prob = self.get_prob()
                    assert n == len(prob)
                    idx_list = np.random.choice(n, size=batch_size, p=prob)
                else:
                    idx_list = np.random.randint(n, size=batch_size)
                try:
                    return self.get_items(idx_list)
                except (
                    pickle.UnpicklingError,
                    EOFError,
                    FileNotFoundError,
                    OSError,
                ) as e:
                    last_exc = e
                    logging.warning(
                        "Replay sample failed (%s), resampling batch: %s", type(e).__name__, e
                    )
                    continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Replay sample failed after retries")

    def get_items(self, idx_list: np.ndarray):
        batches = {item: [] for item in self.items}

        if self.use_disk_memory:
            for idx in idx_list:
                for item in self.items:
                    file_path = self.memory[item][idx]
                    batches[item].append(self._load_state_from_file(file_path))

            for idx in batches:
                if isinstance(batches[idx][0], np.ndarray) and idx == "action":
                    batches[idx] = np.array(batches[idx])
        else:
            for idx in idx_list:
                for item in self.items:
                    batches[item].append(self.memory[item][idx])
            for idx in batches.keys():
                if isinstance(batches[idx][0], np.ndarray):
                    batches[idx] = np.array(batches[idx])

        return batches


    def __len__(self):
        return len(self.memory["state"])

    def _load_state_from_file(self, file_path):
        """Load state from the file."""
        try:
            with open(file_path, "rb") as f:
                return pickle.load(f)
        except (pickle.UnpicklingError, EOFError) as e:
            logging.warning(
                "Removing unreadable replay pickle (truncated/corrupt): %s — %s",
                file_path,
                e,
            )
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
            except OSError:
                pass
            raise

    def _delete_file(self, file_path):
        """Delete the file from disk."""
        if os.path.exists(file_path):
            os.remove(file_path)

        if os.path.islink(file_path):
            os.unlink(file_path)

    def get_prob(self):
        min_value = min(self.priority)
        max_value = max(self.priority)
        bias_value = 0.1
        if min_value == max_value:
            return [1 / len(self.priority)] * len(self.priority)
        scaled_values = [(v - min_value) / (max_value - min_value) + bias_value for v in self.priority]
        total = sum(scaled_values)
        probabilities = [v / total for v in scaled_values]
        return probabilities
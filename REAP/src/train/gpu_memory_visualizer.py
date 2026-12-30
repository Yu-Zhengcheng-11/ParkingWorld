"""
训练过程 GPU 显存实时监控（可选）

通过环境变量启用:
    REAP_GPU_MEM_VIZ=1 python src/train/train.py

什么是「各自阶段内」
--------------------
代码在某一阶段**开始前**调用 torch.cuda.reset_peak_memory_stats（并 synchronize），
在该阶段**结束后**再读 torch.cuda.max_memory_allocated。
因此每条彩色曲线表示：**在这一段时间窗口里，PyTorch 观测到的「GPU 上张量已分配字节数」
曾经达到过的最大值**（单位换算为 MB）。

注意：窗口开始时显存里通常**已经**有模型权重、优化器状态、上一轮未释放的张量等；
峰值统计的是**整卡 PyTorch 分配量的水位**，不是「只属于这一段逻辑、与其它段无关的纯增量」。

各量的「段内」边界（与代码一一对应）
------------------------------------
EpisodeManagerSingleThread.run() 单步顺序大致为:

1) actor_fwd
   - 段内: 仅 ``with _measure_time("model_predict")`` 里，从 reset_peak 之后到
     ``model_predict(...)`` 返回（含端到端选动作 / SAC actor 前向等）。
   - 段外: 不含其后的 ``interaction``、``env_obj.step``、replay push、``model_update``。

2) env_gs
   - 段内: ``with _measure_time('env_update')`` 里，从 reset_peak 之后到
     ``env_obj.step(...)`` 返回（仿真步、若与训练同进程同卡则含 3DGS 等 CUDA 工作）。
   - 段外: 不含 ``interaction``（在 env 之前）、不含 push_memory / model_update。

3) critic_train / actor_alpha_train / soft_update（仅 SAC，且本步执行了 model_update 时）
   来自 SACAgent.update()，顺序为:
   - critic_train: reset 后整段 ``update_critic``（含 Q 网络前向、感知辅助 loss、反向等）。
   - actor_alpha_train: 再一次 reset 后，连续执行 ``update_actor`` 与 ``update_alpha``，
     段末取一次峰值（Actor 与 α 合在同一段统计，未再拆分）。
   - soft_update: 再一次 reset 后，两次 ``soft_update``（目标网络软更新）整段。

4) torch allocated / reserved（图中黑虚线、灰点线）
   - 时刻: ``end_env_step`` 调用时（本步已做完 env、可能做完 model_update、已做完 rs_check），
     读取 torch.cuda.memory_allocated 与 memory_reserved。
   - 含义: **当前仍存活张量**占用的量（allocated）；以及缓存池向驱动多申请的量（reserved）。

5) nvidia-smi used（洋红）
   - 时刻: 同上，在 end_env_step 里另起子进程查该 GPU 的 memory.used。
   - 含义: **整卡**视角，含其它进程、驱动上下文等，与 PyTorch 只统计本进程 CUDA 分配不同。

其它
----
- 各条彩色曲线是不同时间窗口的峰值，**不可相加**与显存容量对比。
- 3DGS 若在子进程或其它 GPU，env_gs / torch 统计与 nvidia-smi 可能不一致。
- 多 GPU 时当前实现主要面向单线程主卡；多卡需扩展。

matplotlib 在部分无显示环境可能失败，此时自动改为周期性保存 PNG 到 log/gpu_memory_live.png
"""
from __future__ import annotations

import atexit
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import torch

# 全局单例，供 SACAgent 等模块在无需改构造函数的情况下上报
_global_viz: Optional["GPUMemoryVisualizer"] = None


def get_viz() -> Optional["GPUMemoryVisualizer"]:
    return _global_viz


def set_viz(v: Optional["GPUMemoryVisualizer"]) -> None:
    global _global_viz
    _global_viz = v


def is_viz_enabled() -> bool:
    return os.environ.get("REAP_GPU_MEM_VIZ", "").strip() in ("1", "true", "True", "yes")


@dataclass
class StepRecord:
    step: int
    phases: Dict[str, float] = field(default_factory=dict)
    total_allocated_mb: float = 0.0
    total_reserved_mb: float = 0.0
    nvsmi_used_mb: Optional[float] = None


class GPUMemoryVisualizer:
    def __init__(
        self,
        device: Optional[torch.device] = None,
        history_len: int = 600,
        refresh_interval_sec: float = 1.5,
        save_png_path: Optional[str] = None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("GPUMemoryVisualizer 需要 CUDA")
        self.device = device or torch.device("cuda:0")
        self.device_index = self.device.index if self.device.index is not None else 0
        self.history: Deque[StepRecord] = deque(maxlen=history_len)
        self._lock = threading.Lock()
        self._global_step = 0
        self._stop = threading.Event()
        self.refresh_interval_sec = refresh_interval_sec
        self.save_png_path = save_png_path or os.path.join(
            os.getcwd(), "log", "gpu_memory_live.png"
        )
        os.makedirs(os.path.dirname(self.save_png_path), exist_ok=True)

        self._thread: Optional[threading.Thread] = None
        self._use_interactive = True

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._plot_loop, daemon=True)
        self._thread.start()
        atexit.register(self.stop)

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _nvidia_smi_used_mb(self) -> Optional[float]:
        try:
            import subprocess

            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    f"-i={self.device_index}",
                ],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                text=True,
            )
            return float(out.strip().split("\n")[0])
        except Exception:
            return None

    def end_env_step(self, phases: Dict[str, float]):
        """每个环境 step 结束时调用，写入一条历史记录。"""
        torch.cuda.synchronize(self.device)
        with self._lock:
            rec = StepRecord(
                step=self._global_step,
                phases=dict(phases),
                total_allocated_mb=torch.cuda.memory_allocated(self.device) / 1024**2,
                total_reserved_mb=torch.cuda.memory_reserved(self.device) / 1024**2,
                nvsmi_used_mb=self._nvidia_smi_used_mb(),
            )
            self.history.append(rec)
            self._global_step += 1

    def reset_peak(self):
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def peak_mb_since_reset(self) -> float:
        torch.cuda.synchronize(self.device)
        return torch.cuda.max_memory_allocated(self.device) / 1024**2

    def _plot_loop(self):
        import matplotlib

        if self._use_interactive:
            for backend in ("TkAgg", "Qt5Agg", "QtAgg"):
                try:
                    matplotlib.use(backend)
                    break
                except Exception:
                    continue
        import matplotlib.pyplot as plt

        fig = None
        try:
            plt.ion()
            fig, ax = plt.subplots(figsize=(12, 6.5))
            mgr = getattr(fig.canvas, "manager", None)
            if mgr is not None and hasattr(mgr, "set_window_title"):
                mgr.set_window_title("REAP GPU Memory (REAP_GPU_MEM_VIZ=1)")
        except Exception:
            self._use_interactive = False
            fig, ax = None, None

        while not self._stop.is_set():
            time.sleep(self.refresh_interval_sec)
            with self._lock:
                if len(self.history) < 1:
                    continue
                records = list(self.history)

            # 组装序列
            steps = [r.step for r in records]
            keys = set()
            for r in records:
                keys.update(r.phases.keys())
            keys = sorted(keys)

            phase_series = {k: [r.phases.get(k, 0.0) for r in records] for k in keys}
            totals = [r.total_allocated_mb for r in records]
            reserved = [r.total_reserved_mb for r in records]
            nvsmi_series = [r.nvsmi_used_mb for r in records]

            try:
                if self._use_interactive and fig is not None:
                    ax.clear()
                    for k in keys:
                        ax.plot(steps, phase_series[k], label=k, linewidth=1.2)
                    ax.plot(steps, totals, "k--", label="torch allocated (end step)", linewidth=1.0)
                    ax.plot(steps, reserved, color="gray", linestyle=":", label="torch reserved", linewidth=1.0)
                    if any(v is not None for v in nvsmi_series):
                        nv_plot = [v if v is not None else float("nan") for v in nvsmi_series]
                        ax.plot(steps, nv_plot, color="magenta", alpha=0.7, label="nvidia-smi used (GPU)", linewidth=1.0)
                    ax.set_xlabel("Env step")
                    ax.set_ylabel("Memory (MB)")
                    ax.set_title(
                        "Per-phase peak within segment (MB) — not additive; "
                        "actor_fwd=inference, env_gs=sim+3DGS, critic/actor/soft=SAC training substeps\n"
                        "Black dashed=end-step torch allocated, gray dotted=caching reserved, magenta=nvidia-smi GPU used"
                    )
                    ax.legend(
                        loc="upper left",
                        fontsize=11,
                        ncol=1,
                        framealpha=0.92,
                        borderpad=0.8,
                        labelspacing=0.6,
                    )
                    ax.grid(True, alpha=0.3)
                    fig.tight_layout()
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                else:
                    self._save_png_static(steps, phase_series, keys, totals, reserved, nvsmi_series)
            except Exception as e:
                print(f"[GPUMemoryVisualizer] 绘图失败: {e}，改存 PNG")
                self._use_interactive = False
                try:
                    self._save_png_static(steps, phase_series, keys, totals, reserved, nvsmi_series)
                except Exception as e2:
                    print(f"[GPUMemoryVisualizer] 保存 PNG 失败: {e2}")

        try:
            if fig is not None:
                plt.close(fig)
        except Exception:
            pass

    def _save_png_static(self, steps, phase_series, keys, totals, reserved, nvsmi_series):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 6.5))
        for k in keys:
            ax.plot(steps, phase_series[k], label=k, linewidth=1.2)
        ax.plot(steps, totals, "k--", label="torch allocated", linewidth=1.0)
        ax.plot(steps, reserved, ":", color="gray", label="torch reserved", linewidth=1.0)
        if nvsmi_series and any(v is not None for v in nvsmi_series):
            nv_plot = [v if v is not None else float("nan") for v in nvsmi_series]
            ax.plot(steps, nv_plot, color="magenta", alpha=0.7, label="nvidia-smi used", linewidth=1.0)
        ax.set_xlabel("Env step")
        ax.set_ylabel("Memory (MB)")
        ax.set_title(
            "Per-phase peak (MB), not additive; black dashed=allocated, gray dotted=reserved, magenta=nvidia-smi"
        )
        ax.legend(
            loc="upper left",
            fontsize=11,
            ncol=1,
            framealpha=0.92,
            borderpad=0.8,
            labelspacing=0.6,
        )
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.save_png_path, dpi=120)
        plt.close(fig)


def attach_visualizer_from_env(device: Optional[torch.device] = None) -> Optional[GPUMemoryVisualizer]:
    if not is_viz_enabled():
        return None
    if not torch.cuda.is_available():
        print("[GPUMemoryVisualizer] 无 CUDA，跳过")
        return None
    if device is None or device.type != "cuda":
        device = torch.device("cuda:0")
    viz = GPUMemoryVisualizer(device=device)
    set_viz(viz)
    viz.start()
    print(
        "[GPUMemoryVisualizer] 已启用 (REAP_GPU_MEM_VIZ=1)。"
        " 图表窗口或 log/gpu_memory_live.png；Ctrl+C 结束训练后窗口会关闭。"
    )
    return viz

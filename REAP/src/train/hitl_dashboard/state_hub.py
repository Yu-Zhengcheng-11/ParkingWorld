"""
DashboardStateHub — thread-safe singleton that bridges the training loop
and the WebSocket server.

Writers (training thread):
    hub.set_frame(np_img)           — push a BEV frame
    hub.update_status(...)          — push scalar training state
    hub.push_episode_end(...)       — record episode reward/loss + pie bucket for charts
    hub.request_correction(...)     — ask the user for a correction choice
    hub.get_correction_choice()     — poll the user's reply (blocking-capable)

Readers (WebSocket async tasks in server.py):
    hub.get_frame_jpeg()            — latest JPEG bytes
    hub.get_status()                — latest status dict
    hub.get_episode_history()       — list of past episode summaries
    hub.pop_correction_request()    — pending correction event (or None)
    hub.set_correction_choice(ch)   — write user's button click
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class DashboardStateHub:

    def __init__(self, history_maxlen: int = 500):
        self._lock = threading.Lock()

        # BEV frame (JPEG bytes, ready to send over WS)
        self._frame_jpeg: bytes = b""
        self._frame_seq: int = 0

        # 训练前车选：阻塞 train_hitl 直至用户在网页确认
        self._slot_picker_active: bool = False
        self._slot_picker_payload: Optional[Dict[str, Any]] = None
        self._slot_picker_result: Optional[List[Tuple[int, int]]] = None
        self._slot_picker_event = threading.Event()
        # 与本次训练 LogManager.save_path 一致，用于车选确认时落盘合成图
        self._slot_picker_save_dir: Optional[str] = None

        # Scalar training state
        self._status: dict = {
            "episode": 0,
            "step": 0,
            "mode": "rl",
            "reward": 0.0,
            "episode_reward": 0.0,
            "success": False,
            "collision": False,
            "rl_buf_size": 0,
            "human_buf_size": 0,
            "correction_rl_size": 0,
            "correction_failed_normal_rl_size": 0,
            "correction_human_size": 0,
            "current_speed": 0.0,
            "current_steer": 0.0,
            "cap_speed_ratio": 1.0,
            "cap_steer_ratio": 1.0,
            "phys_max_speed": 1.5,
            "phys_max_steer": 0.75,
            "is_human": False,
            "training_paused": False,
            "correction_pp_blocked": False,
            "step_types": [],
            "max_steps": 120,
            "current_scene_id": -1,
            "current_target_slot_index": -1,
        }

        # Per-episode history for charts
        self._episode_history: deque = deque(maxlen=history_maxlen)

        # Episode outcome tallies for dashboard pie chart (mutually exclusive buckets)
        self._pie_counts: dict = {
            "rl_pure_success": 0,
            "human_success": 0,
            "correction_success": 0,
            "discard": 0,
        }

        # Correction interaction
        self._correction_request: Optional[dict] = None
        self._correction_choice: Optional[str] = None
        self._correction_event = threading.Event()

        # Speed / steer cap sliders (Web -> training)
        self._pending_caps: Optional[dict] = None

        # 训练阶段右侧「车位结果图」：与车选 payload 结构一致 + trainable 列表
        self._training_slot_map: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    #  BEV frame
    # ------------------------------------------------------------------

    def set_frame(self, img: np.ndarray, jpeg_quality: int = 88):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            return
        with self._lock:
            self._frame_jpeg = buf.tobytes()
            self._frame_seq += 1

    def get_frame_jpeg(self) -> tuple[bytes, int]:
        with self._lock:
            return self._frame_jpeg, self._frame_seq

    # ------------------------------------------------------------------
    #  Training status
    # ------------------------------------------------------------------

    def update_status(self, **kwargs):
        with self._lock:
            self._status.update(kwargs)

    def get_status(self) -> dict:
        with self._lock:
            snap = dict(self._status)
            snap["pie_counts"] = dict(self._pie_counts)
            if self._training_slot_map is not None:
                snap["training_slot_map"] = dict(self._training_slot_map)
            else:
                snap["training_slot_map"] = None
            if snap.get("correction_pp_blocked"):
                self._status["correction_pp_blocked"] = False
            return snap

    # ------------------------------------------------------------------
    #  Episode history (for charts)
    # ------------------------------------------------------------------

    def push_episode_end(self, episode: int, reward: float,
                         success: bool, collision: bool,
                         loss: Optional[float] = None,
                         had_intervention: bool = False,
                         pie_category: Optional[str] = None):
        entry = {
            "episode": episode,
            "reward": reward,
            "success": success,
            "collision": collision,
            "loss": loss,
            "had_intervention": had_intervention,
            "pie_category": pie_category,
            "ts": time.time(),
        }
        with self._lock:
            self._episode_history.append(entry)
            if pie_category and pie_category in self._pie_counts:
                self._pie_counts[pie_category] += 1

    def get_episode_history(self) -> list:
        with self._lock:
            return list(self._episode_history)

    # ------------------------------------------------------------------
    #  Correction interaction
    # ------------------------------------------------------------------

    def request_correction(self, fail_status: str, rl_steps: int,
                           episode: int) -> str:
        """Called by training thread. Blocks until user clicks in the Web UI."""
        with self._lock:
            self._correction_request = {
                "fail_status": str(fail_status),
                "rl_steps": rl_steps,
                "episode": episode,
            }
            self._correction_choice = None
            self._correction_event.clear()

        # Block until user clicks Record / Discard in the Web UI (no terminal fallback)
        self._correction_event.wait()
        with self._lock:
            choice = self._correction_choice
            self._correction_request = None
            self._correction_choice = None
        return choice if choice in ("r", "d") else ""

    def pop_correction_request(self) -> Optional[dict]:
        with self._lock:
            return dict(self._correction_request) if self._correction_request else None

    def set_correction_choice(self, choice: str):
        with self._lock:
            self._correction_choice = choice
        self._correction_event.set()

    # ------------------------------------------------------------------
    #  Speed / steer cap sliders
    # ------------------------------------------------------------------

    def set_caps(self, speed_ratio: float, steer_ratio: float):
        with self._lock:
            self._pending_caps = {
                "speed_ratio": float(speed_ratio),
                "steer_ratio": float(steer_ratio),
            }

    def pop_caps(self) -> Optional[dict]:
        with self._lock:
            caps = self._pending_caps
            self._pending_caps = None
            return caps

    # ------------------------------------------------------------------
    #  HITL 训练前车选（网页 BEV 叠加层，ESC 确认）
    # ------------------------------------------------------------------

    def set_slot_picker_save_dir(self, path: Optional[str]) -> None:
        with self._lock:
            self._slot_picker_save_dir = (path.strip() if path else None) or None

    def get_slot_picker_save_dir(self) -> Optional[str]:
        with self._lock:
            return self._slot_picker_save_dir

    def begin_slot_picker(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self._slot_picker_active = True
            self._slot_picker_payload = dict(payload)
            self._slot_picker_result = None
            self._slot_picker_event.clear()

    def is_slot_picker_active(self) -> bool:
        with self._lock:
            return bool(self._slot_picker_active)

    def get_slot_picker_payload(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._slot_picker_active or self._slot_picker_payload is None:
                return None
            return dict(self._slot_picker_payload)

    def submit_slot_picker_result(
        self, trainable_slots: List[List[int]], payload_for_validate: Dict[str, Any]
    ) -> Tuple[bool, str, List[Tuple[int, int]]]:
        """校验并结束阻塞；trainable_slots 为 [[scene_id, slot_index], ...]。"""
        from src.train.hitl_slot_picker import validate_trainable_slot_picks

        validated = validate_trainable_slot_picks(payload_for_validate, trainable_slots)
        if len(validated) < 1:
            return False, "请至少保留一个可训练车位（浅绿色）", []

        with self._lock:
            self._slot_picker_result = validated
            self._slot_picker_active = False
        self._slot_picker_event.set()
        return True, "ok", validated

    def cancel_slot_picker(self) -> None:
        with self._lock:
            self._slot_picker_active = False
            self._slot_picker_result = None
        self._slot_picker_event.set()

    def wait_slot_picker_result(self, timeout: Optional[float] = None) -> List[Tuple[int, int]]:
        ok = self._slot_picker_event.wait(timeout=timeout)
        if not ok:
            return []
        with self._lock:
            res = self._slot_picker_result
            return list(res) if res else []

    def set_training_slot_map(
        self,
        scenes_payload: Optional[Dict[str, Any]],
        trainable_slots: Optional[List[Tuple[int, int]]],
    ) -> None:
        """供训练阶段右侧面板绘制：语义 BEV + 车位多边形；trainable 为确认后的可训练列表。"""
        with self._lock:
            if not scenes_payload:
                self._training_slot_map = None
                return
            self._training_slot_map = {
                "scenes": list(scenes_payload.get("scenes", [])),
                "trainable": [[int(a), int(b)] for a, b in (trainable_slots or [])],
                "vehicle_area_m2": scenes_payload.get("vehicle_area_m2"),
                "min_slot_vehicle_area_ratio": scenes_payload.get(
                    "min_slot_vehicle_area_ratio"
                ),
            }


# Module-level singleton
hub = DashboardStateHub()

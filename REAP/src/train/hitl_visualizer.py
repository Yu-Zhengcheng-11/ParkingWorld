"""
Real-time HITL Parking Visualizer.

Renders a bird's-eye view of the parking scene (NumPy / OpenCV drawing),
optionally shown in an OpenCV window. When using the web dashboard only,
set ``show_opencv_window=False`` so frames are still composed and pushed
to the dashboard without opening a desktop window.

Features
--------
- Scene background (3DGS projected image), rotated so the target slot
  heading points upward.
- Target parking slot (green dashed outline).
- Vehicle body (semi-transparent yellow) with four wheels (dark red)
  and a heading arrow, matching the geometry from ``get_global_map``.
- No trajectory history or starting-position markers.
- Progress bar at the top: **red** = human step, **green** = RL step.
- Speed and steer bars at the bottom: show current action (human or RL).
- Optional strip: **Spe Lim / Ste Lim** (right side: cap numbers only; steer on degree scale); gray-white fills; draggable **only in HUMAN** mode.
- Episode info overlay (episode number, step count, mode).

Usage
-----
    viz = HitlVisualizer(max_steps=120)
    viz.reset(sim_toolkit_obj, episode_num=1)
    ...
    viz.update(step_type='human')   # or 'rl'
    ...
    viz.close()
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


class HitlVisualizer:
    """Demo 采集与 HITL 训练共用同一窗口参数，保证视野一致。"""
    BAR_HEIGHT = 28
    ACTION_BAR_HEIGHT = 40
    # 与 ACTION_BAR_HEIGHT 一致：两行「上限」条与上方 Speed/Steer 对齐
    SLIDER_STRIP_HEIGHT = 40
    # 与 _render_action_bars 中 bar 区域一致，便于鼠标命中与视觉对齐
    ACTION_BAR_X0 = 65
    ACTION_BAR_LABEL_X = 8
    MAX_STEER_RAD = 0.436  # ~25°, physical steer limit (rad)
    MAX_SPEED = 2.5        # m/s, physical speed limit (from action_space)
    DISPLAY_W = 560
    DISPLAY_H = 560
    CROP_MARGIN_M = 15.0  # 裁剪边距（米），正方形区域，视野开阔
    WINDOW_NAME = "HITL Parking"  # demo 采集与训练阶段统一使用

    # Colours (BGR)
    COL_BODY = (0, 230, 255)        # vehicle body fill (yellow-ish)
    COL_BODY_EDGE = (0, 180, 200)   # vehicle body outline
    COL_TYRE = (40, 40, 160)        # wheel fill (dark red)
    COL_ARROW = (0, 0, 255)         # heading arrow (red)
    COL_TARGET_FILL = (180, 255, 180)
    COL_TARGET_EDGE = (0, 200, 0)
    COL_HUMAN = (60, 60, 220)       # progress-bar red (Human Normal)
    COL_RL = (60, 180, 60)          # progress-bar green (RL Normal)
    COL_HUMAN_CORR = (180, 80, 220) # progress-bar purple (Human Correction)
    COL_RL_CORR = (220, 180, 50)    # progress-bar yellow (RL Correction)
    COL_BAR_BG = (50, 50, 50)
    COL_TEXT_BG = (0, 0, 0)

    MODE_LABEL_MAP = {
        "rl": "RL NORMAL (double-P to switch)",
        "human": "HUMAN NORMAL (double-P to switch)",
        "human_corr": "HUMAN CORRECTION (double-P to switch)",
        "rl_corr": "RL CORRECTION (double-P to switch)",
    }

    def __init__(
        self,
        max_steps: int = 120,
        window_name: str = "HITL Parking",
        phys_max_steer: float = None,
        phys_max_speed: float = None,
        show_limit_sliders: bool = False,
        show_opencv_window: bool = True,
    ):
        self.max_steps = max_steps
        self.window_name = window_name
        self._show_opencv_window = bool(show_opencv_window)
        # 与 AgentConfig.action（Box 边界）一致，用于底部条刻度
        self._phys_max_steer = (
            float(phys_max_steer) if phys_max_steer is not None else self.MAX_STEER_RAD
        )
        self._phys_max_speed = (
            float(phys_max_speed) if phys_max_speed is not None else self.MAX_SPEED
        )
        self._show_limit_sliders = bool(show_limit_sliders)

        # 人类干预时 |steer|/|speed| 允许达到的最大值 = ratio * phys_max（指令始终在 [-cap,+cap]）
        self._cap_steer_ratio = 1.0
        self._cap_speed_ratio = 1.0
        self._human_intervention_active = False
        self._drag_which = None  # None, "steer", "speed"
        self._mouse_cb_registered = False
        self._slider_strip_y0 = 0
        self._slider_strip_y1 = 0
        self._disp_w = 0
        self._track_x0 = 0
        self._track_w = 0
        self._slider_h_row = self.SLIDER_STRIP_HEIGHT // 2  # 单行高度，与 Speed/Steer 半行一致

        self.step_types: list[str] = []
        self.episode_num: int = 0
        self.mode_label: str = ""
        self._training_paused: bool = False

        # Internal state set by reset()
        self._sim_obj = None
        self._pcl_img_obj = None
        self._occ_2d_obj = None

        self._bg_rotated: np.ndarray | None = None
        self._rot_M: np.ndarray | None = None
        self._crop_slice: tuple | None = None  # (y1, y2, x1, x2)
        self._target_px_local: np.ndarray | None = None
        self._window_created = False

        self._last_steer: float = 0.0
        self._last_speed: float = 0.0
        # 网页仪表盘 Parking Slot Selection：与当前场景 / 目标车位索引同步（每帧推送）
        self._dash_scene_id: int = -1

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def reset(
        self,
        sim_toolkit_obj,
        episode_num: int = 0,
        clear_bar: bool = True,
        scene_id: Optional[int] = None,
    ):
        """Call at the start of each episode after ``env.reset()``."""
        self._sim_obj = sim_toolkit_obj
        self._dash_scene_id = int(scene_id) if scene_id is not None else -1
        self._pcl_img_obj = sim_toolkit_obj.pcl_image_obj
        self._occ_2d_obj = sim_toolkit_obj.occ_2d_obj
        self.episode_num = episode_num

        if clear_bar:
            self.step_types.clear()

        target_world = np.array(sim_toolkit_obj.get_target_polygon_in_world(),
                                dtype=np.float64)
        target_heading = sim_toolkit_obj.get_target_rad_in_world()
        target_center_world = target_world.mean(axis=0)

        # Rotation: slot heading -> perpendicular to horizontal, pointing UP (not down)
        # rot_angle = -pi/2 - target_heading => rotated heading = -pi/2 => (0,-1) => 屏幕上方
        rot_angle = -np.pi / 2 - target_heading
        rot_deg = -np.degrees(rot_angle)

        # Vehicle start corners in world (for crop bounds)
        state = sim_toolkit_obj.state2d
        body_ring = state.create_box(use_vehicle_box="normal")
        start_corners_world = np.array(list(body_ring.coords)[:-1], dtype=np.float64)

        # Rotate target and start in world coords around target center
        def rotate_pt(x, y, cx, cy, a):
            dx, dy = x - cx, y - cy
            c, s = np.cos(a), np.sin(a)
            return cx + dx * c - dy * s, cy + dx * s + dy * c

        cx, cy = target_center_world[0], target_center_world[1]
        target_rot = np.array([rotate_pt(p[0], p[1], cx, cy, rot_angle) for p in target_world])
        start_rot = np.array([rotate_pt(p[0], p[1], cx, cy, rot_angle) for p in start_corners_world])

        all_rot = np.vstack([target_rot, start_rot])
        x_min = all_rot[:, 0].min() - self.CROP_MARGIN_M
        x_max = all_rot[:, 0].max() + self.CROP_MARGIN_M
        y_min = all_rot[:, 1].min() - self.CROP_MARGIN_M
        y_max = all_rot[:, 1].max() + self.CROP_MARGIN_M
        # 裁剪为正方形区域，视野更规整
        side = max(x_max - x_min, y_max - y_min)
        cx_crop = (x_min + x_max) / 2
        cy_crop = (y_min + y_max) / 2
        x_min = cx_crop - side / 2
        x_max = cx_crop + side / 2
        y_min = cy_crop - side / 2
        y_max = cy_crop + side / 2

        target_center_px = self._pcl_img_obj.world_to_pixel(target_center_world).astype(np.float64)
        self._build_rotated_bg(target_center_px, rot_deg, target_world,
                               rot_angle, (x_min, x_max, y_min, y_max))

    def update(self, step_type: str = "rl", steer: float = None, speed: float = None):
        """Render one frame and record step.  *step_type* is ``rl`` / ``human`` /
        ``rl_corr`` / ``human_corr``.
        *steer* and *speed* are the action [steer_rad, speed] for display."""
        self.step_types.append(step_type)
        self.mode_label = self.MODE_LABEL_MAP.get(step_type, "RL NORMAL")
        self._set_action(steer, speed)
        self._render_frame()

    def refresh(self, steer: float = None, speed: float = None):
        """Redraw current state without recording a new step."""
        if self._bg_rotated is None or self._sim_obj is None:
            return
        self._set_action(steer, speed)
        self._render_frame()

    def set_training_paused(self, paused: bool) -> None:
        """Show PAUSED on BEV overlay when training loop is frozen (double-T)."""
        self._training_paused = bool(paused)

    def sync_mode_label(self, is_human: bool, correction: bool = False) -> None:
        """Update overlay mode text from current control mode without advancing step_types.

        Call each frame when PP toggles RL vs human so BEV shows the correct mode immediately.
        """
        st = (
            ("human_corr" if is_human else "rl_corr")
            if correction
            else ("human" if is_human else "rl")
        )
        self.mode_label = self.MODE_LABEL_MAP.get(st, "RL NORMAL")

    def _set_action(self, steer: float = None, speed: float = None):
        """Update displayed action. If not provided, fall back to exec_action."""
        if steer is not None and speed is not None:
            self._last_steer = float(steer)
            self._last_speed = float(speed)
        elif self._sim_obj is not None and hasattr(self._sim_obj, 'exec_action') and self._sim_obj.exec_action is not None:
            self._last_steer = float(self._sim_obj.exec_action[0])
            self._last_speed = float(self._sim_obj.exec_action[1])

    def set_human_intervention_active(self, active: bool) -> None:
        """仅人类干预时可拖动上限滑条；RL 模式下滑条锁定。"""
        self._human_intervention_active = bool(active)

    def get_steer_cap(self) -> float:
        """当前允许的 |steer| 上限 [0, phys_max]，指令范围 [-cap, +cap]。"""
        return self._cap_steer_ratio * self._phys_max_steer

    def get_speed_cap(self) -> float:
        """当前允许的 |speed| 上限 [0, phys_max]，指令范围 [-cap, +cap]。"""
        return self._cap_speed_ratio * self._phys_max_speed

    def _render_frame(self):
        if self._bg_rotated is None or self._sim_obj is None:
            return

        y1, y2, x1, x2 = self._crop_slice
        frame = self._bg_rotated[y1:y2, x1:x2].copy()
        offset = np.array([x1, y1])

        # --- target slot ---
        self._draw_target(frame, offset)

        # --- vehicle body + wheels ---
        self._draw_vehicle(frame, offset)

        # --- no resize: preserve native scene scale (1 pixel = 1 pixel) ---
        display = frame
        disp_w, disp_h = display.shape[1], display.shape[0]

        # --- text overlay ---
        self._draw_overlay_text(display)

        # --- progress bar at top, action bars at bottom, optional limit sliders ---
        bar = self._render_bar(width=disp_w)
        action_bars = self._render_action_bars(disp_w)
        self._disp_w = disp_w
        self._track_x0 = self.ACTION_BAR_X0
        self._track_w = max(40, disp_w - 2 * self.ACTION_BAR_X0)

        if self._show_limit_sliders:
            slider_strip = self._render_limit_sliders(disp_w)
            final = np.vstack([bar, display, action_bars, slider_strip])
            self._slider_strip_y0 = self.BAR_HEIGHT + disp_h + self.ACTION_BAR_HEIGHT
            self._slider_strip_y1 = self._slider_strip_y0 + self.SLIDER_STRIP_HEIGHT
        else:
            final = np.vstack([bar, display, action_bars])
            self._slider_strip_y0 = 0
            self._slider_strip_y1 = 0

        if self._show_opencv_window:
            if not self._window_created:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                total_h = self.BAR_HEIGHT + disp_h + self.ACTION_BAR_HEIGHT
                if self._show_limit_sliders:
                    total_h += self.SLIDER_STRIP_HEIGHT
                cv2.resizeWindow(self.window_name, disp_w, total_h)
                self._window_created = True
            if self._show_limit_sliders and not self._mouse_cb_registered:
                cv2.setMouseCallback(self.window_name, self._on_slider_mouse)
                self._mouse_cb_registered = True

            cv2.imshow(self.window_name, final)
            cv2.waitKey(1)

        # Apply pending Web slider caps, then push BEV frame + values
        try:
            from src.train.hitl_dashboard.state_hub import hub as _dash_hub
            caps = _dash_hub.pop_caps()
            if caps and self._human_intervention_active:
                self._cap_speed_ratio = float(caps["speed_ratio"])
                self._cap_steer_ratio = float(caps["steer_ratio"])
            _dash_hub.set_frame(display)
            tid = -1
            if self._sim_obj is not None:
                tix = getattr(self._sim_obj, "target_index", None)
                if tix is not None:
                    tid = int(tix)
            _dash_hub.update_status(
                current_speed=float(self._last_speed),
                current_steer=float(self._last_steer),
                cap_speed_ratio=float(self._cap_speed_ratio),
                cap_steer_ratio=float(self._cap_steer_ratio),
                phys_max_speed=float(self._phys_max_speed),
                phys_max_steer=float(self._phys_max_steer),
                is_human=bool(self._human_intervention_active),
                step_types=list(self.step_types),
                max_steps=int(self.max_steps),
                current_scene_id=int(self._dash_scene_id),
                current_target_slot_index=tid,
            )
        except Exception:
            pass

    def close(self):
        if self._window_created:
            cv2.destroyWindow(self.window_name)
            self._window_created = False

    # ------------------------------------------------------------------
    #  Limit caps: Spe Lim (speed) then Ste Lim (steer); 0..phys_max; steer display in degrees
    # ------------------------------------------------------------------

    # 上限条填充：始终灰白（与上方彩色「当前值」条区分）
    COL_LIM_BAR_FILL = (218, 218, 218)

    def _render_limit_sliders(self, width: int) -> np.ndarray:
        h = self.SLIDER_STRIP_HEIGHT
        img = np.full((h, width, 3), self.COL_BAR_BG, dtype=np.uint8)
        hr = self._slider_h_row
        # 先 speed 后 steer（与用户需求一致）
        self._draw_cap_limit_row(
            img[0:hr, :],
            self._phys_max_speed,
            self._cap_speed_ratio,
            "Spe Lim",
            is_steer=False,
        )
        self._draw_cap_limit_row(
            img[hr:h, :],
            self._phys_max_steer,
            self._cap_steer_ratio,
            "Ste Lim",
            is_steer=True,
        )
        return img

    def _draw_cap_limit_row(
        self,
        row: np.ndarray,
        phys_max: float,
        ratio: float,
        label: str,
        is_steer: bool,
    ) -> None:
        """单向条：左=0，右=物理上限；填充长度 = max|cmd|（ratio×phys_max）。"""
        h, w = row.shape[:2]
        pad = 3
        bar_x0 = self.ACTION_BAR_X0
        bar_w = w - 2 * bar_x0
        bar_y1 = pad
        bar_y2 = h - pad
        enabled = self._human_intervention_active
        cap = float(ratio * phys_max)

        cv2.rectangle(
            row, (bar_x0, bar_y1), (bar_x0 + bar_w, bar_y2), (70, 70, 70), -1
        )
        fill_w = int(np.clip(ratio, 0.0, 1.0) * bar_w)
        if fill_w > 0:
            cv2.rectangle(
                row,
                (bar_x0, bar_y1),
                (bar_x0 + fill_w, bar_y2),
                self.COL_LIM_BAR_FILL,
                -1,
            )
        # 右端刻度：物理最大可设范围
        cv2.line(
            row,
            (bar_x0 + bar_w, bar_y1),
            (bar_x0 + bar_w, bar_y2),
            (110, 110, 110),
            1,
        )
        # 拖动手柄（与填充右缘对齐，人类模式略亮）
        edge_x = bar_x0 + fill_w
        kx = int(np.clip(edge_x, bar_x0 + 2, bar_x0 + bar_w - 2))
        kcol = (235, 235, 235) if enabled else (190, 190, 190)
        cv2.circle(row, (kx, (bar_y1 + bar_y2) // 2), 4, kcol, -1)
        cv2.circle(row, (kx, (bar_y1 + bar_y2) // 2), 4, (55, 55, 55), 1)

        cv2.putText(
            row,
            label,
            (self.ACTION_BAR_LABEL_X, h - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200) if enabled else (130, 130, 130),
            1,
            cv2.LINE_AA,
        )
        if is_steer:
            val_str = f"{np.degrees(cap):.1f}"
        else:
            val_str = f"{cap:.3f}"
        cv2.putText(
            row,
            val_str,
            (bar_x0 + bar_w + 6, h - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (210, 210, 210) if enabled else (120, 120, 120),
            1,
            cv2.LINE_AA,
        )

    def _on_slider_mouse(self, event, x, y, flags, param) -> None:
        if not self._show_limit_sliders or self._slider_strip_y1 <= self._slider_strip_y0:
            return
        if not self._human_intervention_active:
            return

        tx0, tw = self._track_x0, self._track_w
        hr = self._slider_h_row
        y0s = self._slider_strip_y0

        def ratio_from_x(ix: float) -> float:
            return float(np.clip((ix - tx0) / max(tw, 1), 0.0, 1.0))

        speed_ys = (y0s, y0s + hr)
        steer_ys = (y0s + hr, y0s + 2 * hr)

        def in_track(ix: int, iy: int, ylo: int, yhi: int) -> bool:
            return ylo <= iy < yhi and tx0 <= ix <= tx0 + tw

        if event == cv2.EVENT_LBUTTONDOWN:
            if in_track(x, y, *speed_ys):
                self._drag_which = "speed"
                self._cap_speed_ratio = ratio_from_x(x)
            elif in_track(x, y, *steer_ys):
                self._drag_which = "steer"
                self._cap_steer_ratio = ratio_from_x(x)
        elif event == cv2.EVENT_MOUSEMOVE and (flags & cv2.EVENT_FLAG_LBUTTON):
            ix = int(np.clip(x, tx0, tx0 + tw))
            if self._drag_which == "steer":
                self._cap_steer_ratio = ratio_from_x(ix)
            elif self._drag_which == "speed":
                self._cap_speed_ratio = ratio_from_x(ix)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag_which = None

    # ------------------------------------------------------------------
    #  Internal: background preparation
    # ------------------------------------------------------------------

    def _build_rotated_bg(self, center_px, rot_deg, target_world,
                          rot_angle, crop_bounds_world):
        """Build rotated background and crop to target + start region."""
        bg = self._pcl_img_obj.pcl_image.copy()
        h, w = bg.shape[:2]
        cx, cy = float(center_px[0]), float(center_px[1])
        ox = self._pcl_img_obj.info["origin"]["x"]
        oy = self._pcl_img_obj.info["origin"]["y"]
        res_x = abs(self._pcl_img_obj.info["resolution"]["x"])
        res_y = abs(self._pcl_img_obj.info["resolution"]["y"])
        cx_w, cy_w = ox + cx * res_x, oy + cy * res_y

        M = cv2.getRotationMatrix2D((cx, cy), rot_deg, 1.0)
        rad = np.radians(rot_deg)
        cos_a, sin_a = abs(np.cos(rad)), abs(np.sin(rad))
        nw = int(w * cos_a + h * sin_a) + 2
        nh = int(h * cos_a + w * sin_a) + 2
        M[0, 2] += (nw - w) / 2.0
        M[1, 2] += (nh - h) / 2.0

        self._bg_rotated = cv2.warpAffine(
            bg, M, (nw, nh),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(200, 200, 200),
        )
        self._rot_M = M

        new_cx = cx + (nw - w) / 2.0
        new_cy = cy + (nh - h) / 2.0

        # Map crop bounds (rotated world) to rotated pixel
        x_min, x_max, y_min, y_max = crop_bounds_world
        corners_rw = np.array([
            [x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]
        ], dtype=np.float64)
        corners_px_orig = np.zeros((4, 2))
        for i, (rx, ry) in enumerate(corners_rw):
            dx, dy = rx - cx_w, ry - cy_w
            c, s = np.cos(-rot_angle), np.sin(-rot_angle)
            owx = cx_w + dx * c - dy * s
            owy = cy_w + dx * s + dy * c
            px = (owx - ox) / res_x
            py = (owy - oy) / res_y
            corners_px_orig[i] = [px, py]
        corners_rot = self._transform_pts(corners_px_orig)
        crop_x1 = int(corners_rot[:, 0].min())
        crop_x2 = int(corners_rot[:, 0].max()) + 1
        crop_y1 = int(corners_rot[:, 1].min())
        crop_y2 = int(corners_rot[:, 1].max()) + 1

        crop_x1 = max(0, crop_x1)
        crop_x2 = min(nw, crop_x2)
        crop_y1 = max(0, crop_y1)
        crop_y2 = min(nh, crop_y2)

        self._crop_slice = (crop_y1, crop_y2, crop_x1, crop_x2)

        target_px = self._pcl_img_obj.world_to_pixel(target_world).astype(np.float64)
        target_rot = self._transform_pts(target_px)
        self._target_px_local = target_rot - np.array([crop_x1, crop_y1])

    # ------------------------------------------------------------------
    #  Internal: coordinate helpers
    # ------------------------------------------------------------------

    def _transform_pts(self, pts: np.ndarray) -> np.ndarray:
        """Apply the stored rotation matrix to pixel-space points."""
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        ones = np.ones((pts.shape[0], 1), dtype=np.float64)
        h = np.hstack([pts, ones])
        out = (self._rot_M @ h.T).T
        return out.astype(np.int32)

    # ------------------------------------------------------------------
    #  Internal: drawing
    # ------------------------------------------------------------------

    def _draw_target(self, frame, offset):
        if self._target_px_local is None:
            return
        pts = self._target_px_local.reshape((-1, 1, 2))
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self._target_px_local], self.COL_TARGET_FILL)
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        cv2.polylines(frame, [pts], True, self.COL_TARGET_EDGE, 3)
        # 车位方向箭头：旋转后朝向 -y（屏幕上方），从中心指向上方
        center = self._target_px_local.mean(axis=0).astype(np.int32)
        arrow_len = max(25, int(np.ptp(self._target_px_local[:, 1]) * 0.8))
        end_pt = (center[0], center[1] - arrow_len)
        cv2.arrowedLine(frame, tuple(center), end_pt,
                        self.COL_TARGET_EDGE, 2, cv2.LINE_AA, 0, 0.3)

    def _draw_vehicle(self, frame, offset):
        state = self._sim_obj.state2d

        # Body
        body_px, _ = self._occ_2d_obj.get_collision_flag_from_state2d(
            self._pcl_img_obj, state, vehicle_box_tag="normal")
        body_rot = self._transform_pts(body_px.astype(np.float64)) - offset
        overlay = frame.copy()
        cv2.fillPoly(overlay, [body_rot], self.COL_BODY)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        cv2.polylines(frame, [body_rot], True, self.COL_BODY_EDGE, 2)

        # Wheels
        steering_deg = 0.0
        if hasattr(self._sim_obj, 'exec_action') and self._sim_obj.exec_action is not None:
            steering_deg = self._sim_obj.exec_action[0] * 57.3

        for tag in ("use_tyre_rear_left", "use_tyre_rear_right",
                     "use_tyre_front_left", "use_tyre_front_right"):
            tyre_px, _ = self._occ_2d_obj.get_collision_flag_from_state2d(
                self._pcl_img_obj, state, vehicle_box_tag=tag)

            if "front" in tag and abs(steering_deg) > 0.5:
                tyre_px = self._rotate_bbox_px(tyre_px, steering_deg)

            tyre_rot = self._transform_pts(tyre_px.astype(np.float64)) - offset
            cv2.fillPoly(frame, [tyre_rot], self.COL_TYRE)

        # Heading arrow
        ego_w = np.array([state.loc.x, state.loc.y])
        arrow_len_w = 2.0
        dx = arrow_len_w * np.cos(state.heading)
        dy = arrow_len_w * np.sin(state.heading)
        end_w = ego_w + np.array([dx, dy])

        ego_px = self._pcl_img_obj.world_to_pixel(ego_w).astype(np.float64)
        end_px = self._pcl_img_obj.world_to_pixel(end_w).astype(np.float64)

        ego_rot = self._transform_pts(ego_px)[0] - offset.flatten()
        end_rot = self._transform_pts(end_px)[0] - offset.flatten()

        cv2.arrowedLine(frame, tuple(ego_rot), tuple(end_rot),
                        self.COL_ARROW, 2, cv2.LINE_AA, 0, 0.35)

    @staticmethod
    def _rotate_bbox_px(box: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate a pixel-space bounding box around its centre."""
        center = box.mean(axis=0)
        rad = np.radians(angle_deg)
        c, s = np.cos(rad), np.sin(rad)
        R = np.array([[c, -s], [s, c]])
        return ((box - center) @ R.T + center).astype(box.dtype)

    # ------------------------------------------------------------------
    #  Internal: text overlay
    # ------------------------------------------------------------------

    def _draw_overlay_text(self, display):
        step = len(self.step_types)
        lines = [
            f"Ep {self.episode_num}  Step {step}",
            f"Mode: {self.mode_label}",
        ]
        if self._training_paused:
            lines.append("[ PAUSED ]  (double-T to resume)")
        y0 = 28
        for i, line in enumerate(lines):
            y = y0 + i * 30
            cv2.putText(display, line, (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(display, line, (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    #  Internal: progress bar
    # ------------------------------------------------------------------

    def _render_bar(self, width: int = None) -> np.ndarray:
        w = width if width is not None else self.DISPLAY_W
        bar = np.full((self.BAR_HEIGHT, w, 3),
                      self.COL_BAR_BG, dtype=np.uint8)

        if not self.step_types or self.max_steps <= 0:
            return bar

        n = len(self.step_types)
        px_per_step = w / self.max_steps

        x_start = 0.0
        for stype in self.step_types:
            x_end = x_start + px_per_step
            # RL steps = green, human steps = red (same in Normal and Correction)
            col = (
                self.COL_HUMAN
                if stype in ("human", "human_corr")
                else self.COL_RL
            )
            x1 = int(x_start)
            x2 = min(int(x_end), w)
            if x2 > x1:
                cv2.rectangle(bar, (x1, 4), (x2, self.BAR_HEIGHT - 4),
                              col, -1)
            x_start = x_end

        # Tick label
        label = f"{n}/{self.max_steps}"
        cv2.putText(bar, label, (max(0, w - 120), self.BAR_HEIGHT - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
                    cv2.LINE_AA)

        return bar

    # ------------------------------------------------------------------
    #  Internal: speed & steer action bars
    # ------------------------------------------------------------------

    def _render_action_bars(self, width: int) -> np.ndarray:
        """Draw speed and steer as bidirectional progress bars: center=0, positive fills right, negative fills left."""
        h = self.ACTION_BAR_HEIGHT
        bar = np.full((h, width, 3), self.COL_BAR_BG, dtype=np.uint8)
        row_h = h // 2
        pad = 4
        bar_x0 = self.ACTION_BAR_X0
        bar_w = width - 2 * bar_x0
        center_x = bar_x0 + bar_w // 2
        half_w = bar_w // 2

        # Colors: positive = forward/right, negative = backward/left
        COL_SPEED_POS = (180, 220, 100)   # 正向速度 (BGR, green-ish)
        COL_SPEED_NEG = (100, 120, 220)   # 逆向速度 (BGR, blue-ish)
        COL_STEER_POS = (200, 245, 255)   # 正向转角 (BGR, 浅黄)
        COL_STEER_NEG = (185, 238, 252)   # 逆向转角 (BGR, 浅黄略淡)

        def draw_bidirectional_progress(img, y1, y2, val, val_max, col_pos, col_neg):
            """Draw filled bar: center=0, positive fills right, negative fills left."""
            cv2.rectangle(img, (bar_x0, y1), (bar_x0 + bar_w, y2), (70, 70, 70), -1)
            cv2.line(img, (center_x, y1), (center_x, y2), (120, 120, 120), 1)
            ratio = np.clip(abs(val) / val_max, 0.0, 1.0)
            fill_w = int(ratio * half_w)
            if fill_w > 0:
                if val > 0:
                    cv2.rectangle(img, (center_x, y1), (center_x + fill_w, y2), col_pos, -1)
                else:
                    cv2.rectangle(img, (center_x - fill_w, y1), (center_x, y2), col_neg, -1)

        # Speed bar (±phys max m/s, 与 action_space 一致)
        vmax = self._phys_max_speed
        speed = np.clip(self._last_speed, -vmax, vmax)
        draw_bidirectional_progress(bar, pad, row_h - pad, speed, vmax, COL_SPEED_POS, COL_SPEED_NEG)
        cv2.putText(bar, "Speed", (8, row_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{speed:+.2f}", (bar_x0 + bar_w + 6, row_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        # Steer bar (±phys max rad)
        smax = self._phys_max_steer
        steer_deg = np.degrees(self._last_steer)
        steer_norm = np.clip(self._last_steer / smax, -1.0, 1.0) if smax > 1e-9 else 0.0
        draw_bidirectional_progress(bar, row_h + pad, h - pad, steer_norm, 1.0, COL_STEER_POS, COL_STEER_NEG)
        cv2.putText(bar, "Steer", (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{steer_deg:+.1f}", (bar_x0 + bar_w + 6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

        return bar

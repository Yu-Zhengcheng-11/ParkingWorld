"""
HITL (Human-in-the-Loop) Episode Scheduler.

  HitlEpisodeManager  – HITL RL training loop with on-demand human intervention
                        and RLPD-style sampling (50 % Human Buffer, 50 % RL Buffer).

  Includes the "错题本" (error correction) mechanism: when the RL policy fails
  (collision / timeout / out-of-bounds), the simulator can roll back to the
  last human-intervention checkpoint and let the human demonstrate the correct
  behaviour.  The failed RL segment and the successful human correction are
  stored as a paired correction buffer for contrastive training.

Human demo collection is handled by the separate script
``src/train/collect_hitl_demo.py``.
"""

import copy
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

from src.train.scheduler import EpisodeManagerBasic, E2EModelManager
from src.reap_utils.planning_utils import EgoPlanningTask
from src.train.hitl_visualizer import HitlVisualizer
from src.interface.data_interface import DataInterface
from src.env.env import Environment
from src.reap_utils.vehicle_utils import Status

try:
    from src.train.hitl_dashboard.state_hub import hub as _dash_hub
    _HAS_DASHBOARD = True
except ImportError:
    _HAS_DASHBOARD = False


# ---------------------------------------------------------------------------
#  Smooth keyboard controller (continuous speed/steer for network learning)
# ---------------------------------------------------------------------------

class SmoothKeyboardController:
    """Smooth human control: long-press builds up speed/steer, opposite key
    cancels faster, release decays to zero. W/S and A/D mutually cancel."""

    def __init__(
        self,
        max_speed: float,
        max_steer: float,
        accel_speed: float = 8.0,   # speed change per second when key held
        accel_steer: float = 6.0,   # steer change per second when key held
        decay_release: float = 4.0, # decay rate (1/s) when no key
        decay_opposite_factor: float = 3.0,  # opposite key = N× faster decay
    ):
        self.max_speed = max_speed
        self.max_steer = max_steer
        self.accel_speed = accel_speed
        self.accel_steer = accel_steer
        self.decay_release = decay_release
        self.decay_opposite_factor = decay_opposite_factor
        self.speed = 0.0
        self.steer = 0.0
        self._last_t = None

    def reset(self):
        self.speed = 0.0
        self.steer = 0.0
        self._last_t = None

    def get_action(self, keyboard_obj) -> np.ndarray:
        import time
        t = time.time()
        dt = t - self._last_t if self._last_t is not None else 0.02
        self._last_t = t
        dt = min(dt, 0.2)  # cap dt to avoid large jumps

        keys = keyboard_obj.get_capture_key()
        w = "Front" in keys
        s = "Back" in keys
        a = "Left" in keys
        d = "Right" in keys

        # Speed: W=forward, S=backward; opposite cancels faster
        if w and s:
            decay = self.decay_opposite_factor * self.decay_release * dt
            self.speed *= max(0, 1 - decay)
        elif w:
            if self.speed >= 0:
                self.speed = min(self.max_speed, self.speed + self.accel_speed * dt)
            else:
                self.speed = min(0, self.speed + self.accel_speed * self.decay_opposite_factor * dt)
        elif s:
            if self.speed <= 0:
                self.speed = max(-self.max_speed, self.speed - self.accel_speed * dt)
            else:
                self.speed = max(0, self.speed - self.accel_speed * self.decay_opposite_factor * dt)
        else:
            self.speed *= max(0, 1 - self.decay_release * dt)

        # Steer: A=left, D=right; opposite cancels faster
        if a and d:
            decay = self.decay_opposite_factor * self.decay_release * dt
            self.steer *= max(0, 1 - decay)
        elif a:
            if self.steer <= 0:
                self.steer = max(-self.max_steer, self.steer - self.accel_steer * dt)
            else:
                self.steer = max(0, self.steer - self.accel_steer * self.decay_opposite_factor * dt)
        elif d:
            if self.steer >= 0:
                self.steer = min(self.max_steer, self.steer + self.accel_steer * dt)
            else:
                self.steer = min(0, self.steer + self.accel_steer * self.decay_opposite_factor * dt)
        else:
            self.steer *= max(0, 1 - self.decay_release * dt)

        # 数值归零，避免浮点漂移
        if abs(self.speed) < 1e-5:
            self.speed = 0.0
        if abs(self.steer) < 1e-5:
            self.steer = 0.0
        return np.array([self.steer, self.speed], dtype=np.float32)

    def set_limits(self, max_speed: float, max_steer: float):
        """运行时调节人类最大速度/转角（与动作空间一致），并钳制内部状态。"""
        self.max_speed = float(max(0.0, max_speed))
        self.max_steer = float(max(0.0, max_steer))
        self.speed = float(np.clip(self.speed, -self.max_speed, self.max_speed))
        self.steer = float(np.clip(self.steer, -self.max_steer, self.max_steer))


# ---------------------------------------------------------------------------
#  Keyboard → raw action helper (legacy, instant binary)
# ---------------------------------------------------------------------------

def keyboard_to_raw_action(keyboard_obj, steer_value: float, speed_value: float) -> np.ndarray:
    """Convert current keyboard state to a raw [steer, speed] action.

    This produces the *driving command* sent to the simulator; the action
    that is actually **stored** in the replay buffer comes from
    ``trajectory_to_action`` (inverse kinematics on the resulting trajectory).
    """
    keys = keyboard_obj.get_capture_key()
    steer, speed = 0.0, 0.0
    if "Left" in keys:
        steer -= steer_value
    if "Right" in keys:
        steer += steer_value
    if "Front" in keys:
        speed += speed_value
    if "Back" in keys:
        speed -= speed_value
    return np.array([steer, speed], dtype=np.float32)


# ---------------------------------------------------------------------------
#  Trajectory → action  (inverse kinematics, analogous to RS path → action)
# ---------------------------------------------------------------------------

def trajectory_to_action(
    state_before,
    state_after,
    wheel_base: float,
    step_length: float,
    num_step: int,
) -> np.ndarray:
    """Derive the [steer, speed] action from the actual trajectory segment.

    This mirrors how ``RsPlanner.set_rs_path`` converts a Reeds-Shepp path
    into discrete [steer, speed] pairs: given a geometric trajectory, compute
    the kinematic action that reproduces it.

    For the bicycle model (``KSModel``) executed ``num_step`` times with
    ``step_length`` per step:

        total_displacement ≈ speed × step_length × num_step
        Δθ ≈ speed × tan(steer) / wheel_base × step_length × num_step

    Inverting:

        speed = signed_displacement / (step_length × num_step)
        steer = arctan(Δθ × wheel_base / signed_displacement)
    """
    x0, y0, h0 = state_before.loc.x, state_before.loc.y, state_before.heading
    x1, y1, h1 = state_after.loc.x, state_after.loc.y, state_after.heading

    dx, dy = x1 - x0, y1 - y0
    dtheta = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi  # normalise to [-π, π]

    distance = np.hypot(dx, dy)
    L = step_length * num_step

    if distance < 1e-6:
        return np.array([0.0, 0.0], dtype=np.float32)

    # forward / backward determined by projecting displacement onto heading
    forward_proj = dx * np.cos(h0) + dy * np.sin(h0)
    sign = 1.0 if forward_proj >= 0 else -1.0

    speed = sign * distance / L
    steer = np.arctan2(dtheta * wheel_base, sign * distance)

    return np.array([steer, speed], dtype=np.float32)


# ---------------------------------------------------------------------------
#  Rollback snapshot for the error-correction mechanism
# ---------------------------------------------------------------------------

@dataclass
class RollbackSnapshot:
    """Checkpoint captured at episode start and each time human exits intervention."""
    x: float
    y: float
    yaw: float
    t: float
    obs: dict
    rl_buffer_start: int = 0
    step_num: int = 0
    episode_rewards: float = 0.0
    episode_reward_li_len: int = 0
    viz_step_types_len: int = 0


# ---------------------------------------------------------------------------
#  HitlEpisodeManager – Phase 2 + Error Correction
# ---------------------------------------------------------------------------

class HitlEpisodeManager(EpisodeManagerBasic):
    """Episode manager that supports on-demand human keyboard intervention.

    The episode loop works as follows:

    1. Every step, poll the keyboard; double-press 'p' (within ~1.5s) toggles intervention.
       Double-press 't' toggles pause (no env steps until resumed).
    2. **Human mode** – execute the human keyboard action; buffer transitions
       (do NOT record immediately, to avoid recording human mistakes).
    3. **RL mode** – execute the policy action; store the transition in
       the RL Buffer *only*.
    4. Human data is flushed to the **Human Buffer only** when:
       (a) Human double-presses 'P' to exit intervention mode (hand back to RL), or
       (b) Human successfully parks the vehicle (episode ends with success).
       RL Buffer receives only policy (RL / correction-RL) rollouts.
    5. Gradient updates use RLPD sampling (handled by
       ``OffPolicyAgent.get_batches``): 50 % Human Buffer + 50 % RL Buffer.
    6. Only episodes with *zero* human intervention contribute to the
       RL-only reward / success-rate statistics.
    """

    def __init__(self, cfg, e2e_model_obj: E2EModelManager,
                 data_interface_obj: DataInterface, env_obj: Environment,
                 step_num_init: int = 0, use_log: bool = True,
                 selected_slots=None, log_obj=None):
        super().__init__(
            cfg, e2e_model_obj, data_interface_obj, env_obj,
            step_num_init, use_log, log_obj,
        )
        self.hitl_cfg = cfg.agent.hitl
        self._selected_slots = selected_slots

        self._wheel_base = cfg.env.simulator.vehicle.wheel_base
        self._step_length = cfg.env.action.step_length
        self._num_step = cfg.env.action.num_step

        self._phys_max_steer = float(cfg.agent.action.max_steer_value)
        self._phys_max_speed = float(cfg.agent.action.max_speed_value)

        h = self.hitl_cfg
        _ms = min(h.human_speed_value, self._phys_max_speed)
        _mst = min(h.human_steer_value, self._phys_max_steer)
        self._smooth_controller = SmoothKeyboardController(
            max_speed=_ms,
            max_steer=_mst,
            accel_speed=h.accel_speed,
            accel_steer=h.accel_steer,
            decay_release=h.decay_release,
            decay_opposite_factor=h.decay_opposite_factor,
        ) if h.use_smooth_keyboard else None

        self._intervention_steps = 0
        self._had_intervention = False
        self._last_reward = 0.0
        self._human_transition_buffer: list = []
        self._rl_transition_buffer: list = []
        self._rl_steps_since_last_checkpoint: int = 0
        self._episode_discarded = False
        self._episode_correction_success = False
        self._episode_ran_correction = False

        # Error-correction ("错题本") config
        self._correction_enabled: bool = getattr(h, 'correction_enabled', True)
        self._correction_min_rl_steps: int = getattr(h, 'correction_min_rl_steps', 4)

        # Rollback snapshot stack (latest at end)
        self._snapshots: list = []

        max_steps = int(cfg.env.episode_finish.tolerant_time)
        _use_sl = getattr(self.hitl_cfg, "use_human_limit_trackbars", True)
        _show_cv = getattr(self.hitl_cfg, "show_opencv_window", False)
        self.viz = HitlVisualizer(
            max_steps=max_steps,
            window_name=HitlVisualizer.WINDOW_NAME,
            phys_max_steer=self._phys_max_steer,
            phys_max_speed=self._phys_max_speed,
            show_limit_sliders=_use_sl,
            show_opencv_window=_show_cv,
        )

    # ---- helpers -----------------------------------------------------------

    def _keyboard(self):
        return self.env_obj.sim_toolkit_obj.keyboard_thread_obj

    def _hitl_replay_root(self) -> str:
        """``replay_memory_hitl`` 根目录（与 replay / 纠错子目录一致）。"""
        root = (getattr(self.hitl_cfg, "human_buffer_path", None) or "").strip()
        if not root:
            root = (getattr(self.cfg.agent.replay_buffer, "replay_memory_path", None) or "").strip()
        return root

    def _should_run_model_update(self) -> bool:
        """步数门槛 + 偶数步；且 **磁盘扫描条数** 与 **当前内存条数** 取 max 后超过阈值才更新。

        磁盘：``count_hitl_replay_transitions_on_disk``（含历史落盘）；内存：agent 各 buffer 的 len 之和。
        二者取 max，避免仅因目录结构不一致导致磁盘为 0 时永远不更新、终端无 SAC 输出。
        """
        if self.step_num <= self.rl_update_min_steps or self.step_num % 2 != 0:
            return False
        from src.reap_utils.replay_memory_utils import count_hitl_replay_transitions_on_disk

        root = self._hitl_replay_root()
        disk_n = count_hitl_replay_transitions_on_disk(root)
        agent = self.e2e_model_obj.parking_agent.agent
        mem_n = agent.get_total_hitl_replay_transition_count()
        total = max(disk_n, mem_n)
        min_n = getattr(self.hitl_cfg, "min_total_replay_transitions_for_update", 100)
        return total > min_n

    def _human_raw_action(self) -> np.ndarray:
        """Raw keyboard command used to *drive* the simulator.

        上限与 ``ActionConfig.action_space`` 一致：滑条调节 |cmd| 上限 cap∈[0,phys_max]，指令始终在 **[-cap,+cap]**。
        """
        if getattr(self.hitl_cfg, "use_human_limit_trackbars", True):
            sc = self.viz.get_speed_cap()
            tc = self.viz.get_steer_cap()
        else:
            sc = min(self.hitl_cfg.human_speed_value, self._phys_max_speed)
            tc = min(self.hitl_cfg.human_steer_value, self._phys_max_steer)

        if self._smooth_controller is not None:
            self._smooth_controller.set_limits(sc, tc)
            return self._smooth_controller.get_action(self._keyboard())
        return keyboard_to_raw_action(self._keyboard(), tc, sc)

    def close_ui(self) -> None:
        """关闭 HITL 可视化窗口。"""
        if getattr(self, "viz", None) is not None:
            self.viz.close()

    # ---- overrides ---------------------------------------------------------

    def reset(self, episode_num, use_rs_planner=False, reset_mode="random"):
        if self._selected_slots is not None:
            # 使用选定的车位：(scene_id, slot_index)，仅车辆初始位姿随机
            scene_id, target_index = self._selected_slots[
                np.random.randint(len(self._selected_slots))
            ]
            self.episode_num = episode_num
            self.scene_id = int(scene_id)
            self.obs = self.env_obj.reset(
                self.scene_id, episode_num,
                use_rs_planner=use_rs_planner, reset_mode=reset_mode,
                target_index=int(target_index),
            )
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
            self.target_input_predict_obj = EgoPlanningTask(
                action_cfg=self.cfg.env.action,
                vehicle_cfg=self.cfg.env.simulator.vehicle,
            )
            if self.cfg.agent.replay_buffer.use_success_memory or self.cfg.agent.replay_buffer.use_success_wo_collision_memory:
                self.memory_buffer = []
        else:
            super().reset(episode_num, use_rs_planner=use_rs_planner,
                          reset_mode=reset_mode)

        # New episode always starts with RL policy; human intervenes via keypress
        kb0 = self._keyboard()
        kb0.set_human_intervention(False)
        kb0.set_training_paused(False)

        self.viz.reset(
            self.env_obj.sim_toolkit_obj,
            episode_num=episode_num,
            scene_id=int(self.scene_id),
        )

        if self._smooth_controller is not None:
            self._smooth_controller.reset()

        self._intervention_steps = 0
        self._had_intervention = False
        self._last_reward = 0.0
        self._human_transition_buffer = []
        self._rl_transition_buffer = []
        self._rl_steps_since_last_checkpoint = 0
        self._episode_discarded = False
        self._episode_correction_success = False
        self._episode_ran_correction = False

        # Save initial snapshot for rollback
        self._snapshots = []
        self._save_snapshot()

    # ---- snapshot helpers ---------------------------------------------------

    def _save_snapshot(self):
        """Capture current simulator state as a rollback checkpoint."""
        sim = self.env_obj.sim_toolkit_obj
        self._snapshots.append(RollbackSnapshot(
            x=float(sim.state2d.loc.x),
            y=float(sim.state2d.loc.y),
            yaw=float(sim.state2d.heading),
            t=float(self.env_obj.t),
            obs=copy.deepcopy(self.obs),
            rl_buffer_start=len(self._rl_transition_buffer),
            step_num=self.step_num,
            episode_rewards=float(self.episode_rewards),
            episode_reward_li_len=len(self.episode_reward_li) if self.episode_reward_li else 0,
            viz_step_types_len=len(self.viz.step_types),
        ))

    def _rollback_to_snapshot(self, snapshot: RollbackSnapshot):
        """Restore the simulator to a previously captured snapshot."""
        sim = self.env_obj.sim_toolkit_obj
        sim.sim_toolkit_interface_obj.reset_x = snapshot.x
        sim.sim_toolkit_interface_obj.reset_y = snapshot.y
        sim.sim_toolkit_interface_obj.reset_yaw = snapshot.yaw
        sim.sim_toolkit_interface_obj.reset_flag = True
        sim.set_vehicle_pose()
        self.env_obj.t = snapshot.t

        # Rollback step counter, rewards, and visualizer step history
        self.step_num = snapshot.step_num
        self.episode_rewards = snapshot.episode_rewards
        if self.episode_reward_li is not None:
            self.episode_reward_li = self.episode_reward_li[:snapshot.episode_reward_li_len]
        self.viz.step_types = self.viz.step_types[:snapshot.viz_step_types_len]

        # Reset episode-level flags so the correction attempt starts clean
        self.collision_flag = 0
        self.success_flag = 0
        self.timeout_flag = 0
        self.boundary_crossing = 0

        # Clear cached collision state in the simulator
        sim.collision_flag = False

        # Re-render one frame so self.obs matches the restored pose
        fresh_obs, _ = self.env_obj.get_obs()
        self.obs = fresh_obs
        self.done = False

        if self._smooth_controller is not None:
            self._smooth_controller.reset()

    # ---- main run loop ------------------------------------------------------

    def _spin_until_unpaused(self, correction: bool) -> None:
        """Block while double-T pause is active; no env steps, BEV shows PAUSED."""
        kb = self._keyboard()
        while kb.is_training_paused():
            is_h = kb.is_human_intervening()
            self.viz.set_training_paused(True)
            self.viz.set_human_intervention_active(is_h)
            self.viz.sync_mode_label(is_h, correction=correction)
            self.viz.refresh()
            time.sleep(0.02)
            kb.capture_keyboard()
        self.viz.set_training_paused(False)

    def run(self):
        kb = self._keyboard()
        _prev_is_human = False

        while not self.done:
            kb.capture_keyboard()
            self._spin_until_unpaused(correction=False)
            kb.capture_keyboard()
            is_human = kb.is_human_intervening()
            self.viz.set_human_intervention_active(is_human)
            self.viz.sync_mode_label(is_human, correction=False)

            if is_human:
                # Edge: RL → Human — flush RL buffer and save snapshot
                if not _prev_is_human:
                    self._flush_rl_buffer_to_main()
                    self._save_snapshot()
                _prev_is_human = True

                raw_action = self._human_raw_action()
                if np.allclose(raw_action, 0.0):
                    with self._measure_time("model_predict"):
                        _, _, _, perception_info = (
                            self.e2e_model_obj.parking_agent.get_parking_action(
                                self.obs, use_rs=False, use_random_action=False,
                                use_mean_action=True,
                            )
                        )
                    with self._measure_time("interaction"):
                        self.interaction_obj.interaction(perception_info, raw_action)
                    self.viz.refresh()
                    time.sleep(0.02)
                    continue

                self.step_num += 1
                self._run_human_step()
            else:
                # Edge: Human → RL — flush human buffer and save snapshot
                if _prev_is_human and self._human_transition_buffer:
                    with self._measure_time("push_memory"):
                        for m in self._human_transition_buffer:
                            self.e2e_model_obj.parking_agent.push_human_memory(m)
                    self._human_transition_buffer.clear()
                    self._rl_steps_since_last_checkpoint = 0
                    self._save_snapshot()
                _prev_is_human = False

                self.step_num += 1
                self._run_rl_step()

            # Gradient update
            if self._should_run_model_update():
                with self._measure_time("model_update"):
                    loss_dict = self.model_update()
                    if self.log_obj:
                        self.log_obj.record_loss(loss_dict)

            # Per-step bookkeeping
            with self._measure_time("log_record"):
                self._update_collison_flag()
                self._update_reward(self._last_reward)
                if self.done:
                    self._update_success_flag()

            # Push live status to Web dashboard
            self._push_dashboard_status(is_human)

        # ---- end of episode ------------------------------------------------
        # 折线图：Ep Reward / Success Rate 仅「纠错前」第一次 rollout；
        # Intervention 折线 = 主流程曾人机介入，或本局进入过纠错（见 had_intervention 组合）。
        pre_episode_rewards = float(self.episode_rewards)
        pre_episode_reward_li = list(self.episode_reward_li) if self.episode_reward_li else []
        pre_success = bool(self.success_flag and not self.collision_flag)
        pre_collision = bool(self.collision_flag)
        pre_had_intervention = self._had_intervention
        pre_finish_status = str(self.info.get("status", "unknown")) if self.info else "unknown"

        if pre_success:
            # Flush all pending transitions to main buffers
            self._flush_rl_buffer_to_main()
            if self._human_transition_buffer:
                with self._measure_time("push_memory"):
                    for m in self._human_transition_buffer:
                        self.e2e_model_obj.parking_agent.push_human_memory(m)
                self._human_transition_buffer.clear()
        else:
            # RL policy failed – try the error-correction flow
            self._handle_failure()

        success_final = bool(self.success_flag and not self.collision_flag)

        self.viz.refresh()

        ep_num = self.episode_num
        ep_rewards = pre_episode_rewards
        ep_reward_li = pre_episode_reward_li
        parking_agent = self.e2e_model_obj.parking_agent
        # Intervention 折线：主流程人机介入或本局进入过纠错流程均算介入
        had_intervention = pre_had_intervention or self._episode_ran_correction
        finish_status = pre_finish_status

        def _episode_end_background():
            if self.log_obj:
                self.log_obj.info_show(
                    parking_agent, None, ep_rewards, ep_reward_li,
                    episode_num_override=ep_num, quiet=True,
                )
                self.log_obj.save_model(parking_agent, episode_num_override=ep_num)
            if not had_intervention:
                log_dir = self.log_obj.save_path if self.log_obj else None
                if log_dir is not None:
                    os.makedirs(log_dir, exist_ok=True)
                    fpath = os.path.join(log_dir, "rl_only_episodes.txt")
                    with open(fpath, "a") as f:
                        f.write(f"{ep_num}\t{ep_rewards}\t{finish_status}\n")

        t = threading.Thread(target=_episode_end_background, daemon=True)
        t.start()

        self._print_average_times()

        # Push episode summary to Web dashboard
        if _HAS_DASHBOARD:
            try:
                pie_cat = self._classify_episode_pie(success_final, self._had_intervention)
                _dash_hub.push_episode_end(
                    episode=ep_num,
                    reward=float(ep_rewards),
                    success=pre_success,
                    collision=pre_collision,
                    had_intervention=had_intervention,
                    pie_category=pie_cat,
                )
            except Exception:
                pass

    # ---- dashboard helpers ---------------------------------------------------

    def _classify_episode_pie(self, success: bool, had_intervention: bool):
        """Bucket for pie chart; None = do not increment (e.g. uncategorized failure)."""
        if self._episode_discarded:
            return "discard"
        if success and self._episode_correction_success:
            return "correction_success"
        if success and had_intervention:
            return "human_success"
        if success:
            return "rl_pure_success"
        return None

    def _push_dashboard_status(self, is_human: bool):
        if not _HAS_DASHBOARD:
            return
        try:
            from src.reap_utils.replay_memory_utils import (
                disk_hitl_correction_subbuffer_totals,
                disk_normal_human_transition_count,
                disk_normal_rl_transition_count,
            )

            root = self._hitl_replay_root()
            rl_disk = disk_normal_rl_transition_count(root)
            hu_disk = disk_normal_human_transition_count(root)
            corr_fn, corr_rl, corr_hu = disk_hitl_correction_subbuffer_totals(root)
            # Buffer 面板：条数均来自 replay 根目录磁盘扫描（含历史），与内存 deque 无关
            # 不在此写入 current_scene_id / current_target_slot_index：由 HitlVisualizer 每帧推送，
            # 否则此处会用 target_index 缺省值 -1 覆盖，导致右侧车位图「当前目标」闪烁。
            _dash_hub.update_status(
                episode=self.episode_num,
                step=self.step_num,
                mode="human" if is_human else "rl",
                reward=float(self._last_reward),
                episode_reward=float(self.episode_rewards),
                success=bool(self.success_flag),
                collision=bool(self.collision_flag),
                rl_buf_size=rl_disk,
                human_buf_size=hu_disk,
                correction_rl_size=corr_rl,
                correction_failed_normal_rl_size=corr_fn,
                correction_human_size=corr_hu,
                phys_max_speed=self._phys_max_speed,
                phys_max_steer=self._phys_max_steer,
                cap_speed_ratio=self.viz._cap_speed_ratio,
                cap_steer_ratio=self.viz._cap_steer_ratio,
                training_paused=self._keyboard().is_training_paused(),
            )
        except Exception:
            pass

    # ---- buffer flush helpers -----------------------------------------------

    def _flush_rl_buffer_to_main(self):
        """Write all buffered RL transitions to the main standard_memory."""
        if not self._rl_transition_buffer:
            return
        with self._measure_time("push_memory"):
            for m in self._rl_transition_buffer:
                self.e2e_model_obj.parking_agent.push_memory(m)
        self._rl_transition_buffer.clear()
        self._rl_steps_since_last_checkpoint = 0

    def _discard_pending_rl_transitions(self):
        """Drop buffered RL transitions without writing to replay memory."""
        self._rl_transition_buffer.clear()
        self._rl_steps_since_last_checkpoint = 0

    # ---- error-correction flow ----------------------------------------------

    def _handle_failure(self):
        """Called when an episode ends in failure (collision / timeout / OOB).

        Implements the "错题本" error-correction mechanism:
        1. If correction is disabled: flush pending RL transitions to replay (unchanged).
        2. If too few RL steps since last checkpoint: discard that segment (no replay),
           mark episode as Discard for dashboard pie chart.
        3. Otherwise prompt user whether to record the failed segment.
        4. If yes: rollback, let human demonstrate, save paired correction buffers.
        5. If no: discard the failed RL segment.
        """
        if not self._correction_enabled:
            self._flush_rl_buffer_to_main()
            return

        if self._rl_steps_since_last_checkpoint <= self._correction_min_rl_steps:
            self._discard_pending_rl_transitions()
            self._episode_discarded = True
            return

        choice = self._prompt_correction_choice()

        if choice == "d":
            self._episode_discarded = True
            # Discard the failed RL segment since last checkpoint
            snapshot = self._snapshots[-1] if self._snapshots else None
            if snapshot is not None:
                trim_from = snapshot.rl_buffer_start
                self._rl_transition_buffer = self._rl_transition_buffer[:trim_from]
            else:
                self._rl_transition_buffer.clear()
            # Still flush whatever was before the failed segment
            self._flush_rl_buffer_to_main()
            return

        # choice == "r" — enter correction loop
        self._run_correction_loop()

    def _prompt_correction_choice(self) -> str:
        """Wait for Record (r) / Discard (d) on the Web dashboard only."""
        if not _HAS_DASHBOARD:
            return "d"
        fail_status = self.info.get("status", "unknown") if self.info else "unknown"
        choice = _dash_hub.request_correction(
            fail_status=str(fail_status),
            rl_steps=self._rl_steps_since_last_checkpoint,
            episode=self.episode_num,
        )
        return choice if choice in ("r", "d") else "d"

    def _run_correction_loop(self):
        """Rollback → human correction → save paired buffers.  Loops on failure."""
        snapshot = self._snapshots[-1] if self._snapshots else None
        if snapshot is None:
            self._flush_rl_buffer_to_main()
            return

        # Extract the failed RL segment
        failed_rl_transitions = list(self._rl_transition_buffer[snapshot.rl_buffer_start:])
        # Keep only the pre-checkpoint transitions in the main RL buffer
        self._rl_transition_buffer = self._rl_transition_buffer[:snapshot.rl_buffer_start]
        # Flush the pre-checkpoint RL data to main buffer
        self._flush_rl_buffer_to_main()

        while True:
            self._episode_ran_correction = True
            # Rollback simulator (restores step_num, rewards, viz.step_types)
            self._rollback_to_snapshot(snapshot)

            # Start correction in human mode, but PP switching is allowed
            kb = self._keyboard()
            kb.set_human_intervention(True)
            if self._smooth_controller is not None:
                self._smooth_controller.reset()

            correction_human_transitions = []
            correction_rl_transitions = []
            correction_success = False

            # Correction loop — Human↔RL switching allowed via PP
            while not self.done:
                kb.capture_keyboard()
                self._spin_until_unpaused(correction=True)
                kb.capture_keyboard()
                is_human = kb.is_human_intervening()
                self.viz.set_human_intervention_active(is_human)
                self.viz.sync_mode_label(is_human, correction=True)

                if is_human:
                    # --- Human Correction step ---
                    raw_act = self._human_raw_action()
                    if np.allclose(raw_act, 0.0):
                        with self._measure_time("model_predict"):
                            _, _, _, perception_info = (
                                self.e2e_model_obj.parking_agent.get_parking_action(
                                    self.obs, use_rs=False, use_random_action=False,
                                    use_mean_action=True,
                                )
                            )
                        with self._measure_time("interaction"):
                            self.interaction_obj.interaction(perception_info, raw_act)
                        self.viz.refresh()
                        time.sleep(0.02)
                        continue

                    self.step_num += 1
                    self._had_intervention = True
                    self._intervention_steps += 1

                    with self._measure_time("model_predict"):
                        _, _, _, perception_info = (
                            self.e2e_model_obj.parking_agent.get_parking_action(
                                self.obs, use_rs=False, use_random_action=False,
                                use_mean_action=True,
                            )
                        )
                    with self._measure_time("interaction"):
                        self.interaction_obj.interaction(perception_info, raw_act)
                    with self._measure_time("env_update"):
                        next_obs, reward, self.done, self.info = self.env_obj.step(
                            raw_act, target_predict_from_action=None, use_rs=False,
                        )

                    self.viz.update(step_type="human_corr", steer=raw_act[0], speed=raw_act[1])

                    state_list = self.info["state_list"]
                    derived_action = trajectory_to_action(
                        state_list[0], state_list[-1],
                        self._wheel_base, self._step_length, self._num_step,
                    )
                    memory = (self.obs, derived_action, reward, self.done, next_obs, False)
                    correction_human_transitions.append(memory)
                    self.obs = next_obs
                    self._last_reward = reward

                else:
                    # --- RL Correction step ---
                    self.step_num += 1

                    with self._measure_time("model_predict"):
                        memory_size = len(
                            self.e2e_model_obj.parking_agent.agent.standard_memory
                        )
                        use_random = memory_size < self.memory_size
                        action, log_prob, action_source, perception_info = (
                            self.model_predict(use_random_action=use_random, use_rs=False)
                        )
                    with self._measure_time("interaction"):
                        self.interaction_obj.interaction(perception_info, action)
                    with self._measure_time("env_update"):
                        next_obs, reward, self.done, self.info = self.env_obj.step(
                            action, target_predict_from_action=None, use_rs=False,
                        )

                    self.viz.update(step_type="rl_corr", steer=action[0], speed=action[1])

                    memory = (self.obs, action, reward, self.done, next_obs, False)
                    correction_rl_transitions.append(memory)
                    self.obs = next_obs
                    self._last_reward = reward

                # Common bookkeeping for both correction modes
                with self._measure_time("log_record"):
                    self._update_collison_flag()
                    self._update_reward(self._last_reward)
                    if self.done:
                        self._update_success_flag()

                self._push_dashboard_status(is_human)

                if self._should_run_model_update():
                    with self._measure_time("model_update"):
                        loss_dict = self.model_update()
                        if self.log_obj:
                            self.log_obj.record_loss(loss_dict)

            # Check if correction succeeded
            corr_status = self.info.get("status", None) if self.info else None
            if corr_status == Status.ARRIVED:
                correction_success = True

            corr_transitions = correction_human_transitions + correction_rl_transitions
            if correction_success and corr_transitions:
                self._episode_correction_success = True
                # 磁盘目录 episode_{k}_correction 的 k 与当前训练回合号一致（非单独累加计数器）
                ek = int(self.episode_num)
                agent = self.e2e_model_obj.parking_agent.agent
                buf_entry = agent.register_correction_buffer(ek)

                # Normal 阶段失败 RL → episode_{ek}_correction/normal/rl_replay_buffer
                for m in failed_rl_transitions:
                    agent.push_correction_failed_normal_rl(buf_entry, m)
                # 纠错阶段 Human / RL → episode_{ek}_correction/correction/{human,rl}_replay_buffer
                for m in correction_human_transitions:
                    agent.push_correction_human(buf_entry, m)
                for m in correction_rl_transitions:
                    agent.push_correction_rl(buf_entry, m)

                return

            # Correction failed — offer choice again
            choice = self._prompt_correction_choice()
            if choice == "d":
                self._episode_discarded = True
                return
            # choice == "r" — loop again (rollback and retry)

    # ---- step implementations ----------------------------------------------

    def _run_human_step(self):
        """One environment step under human keyboard control."""
        self._had_intervention = True
        self._intervention_steps += 1

        with self._measure_time("model_predict"):
            _, _, _, perception_info = (
                self.e2e_model_obj.parking_agent.get_parking_action(
                    self.obs, use_rs=False, use_random_action=False,
                    use_mean_action=True,
                )
            )

        with self._measure_time("interaction"):
            raw_action = self._human_raw_action()
            self.interaction_obj.interaction(perception_info, raw_action)

        with self._measure_time("env_update"):
            next_obs, reward, self.done, self.info = self.env_obj.step(
                raw_action, target_predict_from_action=None, use_rs=False,
            )

        self.viz.update(step_type="human", steer=raw_action[0], speed=raw_action[1])

        state_list = self.info["state_list"]
        derived_action = trajectory_to_action(
            state_list[0], state_list[-1],
            self._wheel_base, self._step_length, self._num_step,
        )
        memory = (self.obs, derived_action, reward, self.done, next_obs, False)
        self._human_transition_buffer.append(memory)
        self.obs = next_obs

        self._last_reward = reward

    def _run_rl_step(self):
        """One environment step under the RL policy.

        Transitions are buffered (NOT immediately pushed to replay memory).
        They are flushed to the main buffer at episode end or on successful
        completion; on failure, the error-correction mechanism decides
        whether to keep or discard them.
        """
        with self._measure_time("model_predict"):
            memory_size = len(
                self.e2e_model_obj.parking_agent.agent.standard_memory
            )
            use_random_action = memory_size < self.memory_size
            action, log_prob, action_source, perception_info = (
                self.model_predict(use_random_action=use_random_action,
                                   use_rs=False)
            )

        with self._measure_time("interaction"):
            self.interaction_obj.interaction(perception_info, action)

        with self._measure_time("env_update"):
            next_obs, reward, self.done, self.info = self.env_obj.step(
                action, target_predict_from_action=None, use_rs=False,
            )

        self.viz.update(step_type="rl", steer=action[0], speed=action[1])

        # Buffer RL transition instead of pushing to replay memory
        memory = (self.obs, action, reward, self.done, next_obs, False)
        self._rl_transition_buffer.append(memory)
        self._rl_steps_since_last_checkpoint += 1
        self.obs = next_obs

        self._last_reward = reward

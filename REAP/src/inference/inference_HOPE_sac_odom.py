import sys
import os
import argparse
import time
from dataclasses import dataclass
import re
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# 必须在任何 from src... 之前，保证从工程根运行或 python path/to/file.py 均可
_REAP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REAP_ROOT not in sys.path:
    sys.path.insert(0, _REAP_ROOT)

import numpy as np
import torch

from src.config.config_utils import BEVConfig, VehicleConfig
from src.reap_utils.heatmap_utils import HeatmapUtils

from src.agent.rl_agent.sac_agent import SACAgent
from src.agent.parking_agent import ParkingAgent
from src.reap_utils.camera_utils import CameraInfoParser
from src.reap_utils.camera_utils import process_images
from src.reap_utils.planning_utils import EgoPlanningTask
from src.interface.interaction_interface import InteractionManager
from src.interface.data_interface import DataInterface
from src.inference.target_selection import PointExtractor
from sensor_msgs.msg import Image
from PIL import Image as PILImage
from message_filters import ApproximateTimeSynchronizer, Subscriber as MFSubscriber

import rospy
import yaml
import cv2
from cv_bridge import CvBridge

from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion
from std_msgs.msg import Bool
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Pose
import tf.transformations
import math
import threading
from cyber_msgs.msg import SpeedFeedback, SteerFeedback, speedcmd, brakecmd, steercmd

import torchvision

from src.config.configs import AgentConfig, EnvConfig
from src.config.configs_hitl import HitlTrainConfig

# from src.inference.target_map import TargetMap

_SPIN_THREAD_STARTED = False


def _start_rospy_spin_background():
    """主线程做 OpenCV/推理循环时，需后台处理 rospy 的 master/订阅端握手与 I/O，否则 rostopic echo 常连不上。"""

    def _run():
        try:
            rospy.spin()
        except rospy.ROSInterruptException:
            pass

    global _SPIN_THREAD_STARTED
    if _SPIN_THREAD_STARTED:
        return
    if not rospy.core.is_initialized():
        rospy.logwarn("_start_rospy_spin_background: rospy 未 init，跳过 spin 线程。")
        return
    t = threading.Thread(target=_run, name="rospy_spinner", daemon=True)
    t.start()
    _SPIN_THREAD_STARTED = True
    rospy.loginfo("rospy.spin 已在后台线程运行（与 OpenCV 主循环并行）。")

E2E_MODEL_PATH = "/path/to/ParkingWorld/pretrained_model/e2e/SAC_11699_disturb.pt"
# E2E_MODEL_PATH = "/path/to/ParkingWorld/pretrained_model/e2e/SAC_11699_disturb.pt"  # TODO
# GRID_MAP_PATH = "/path/to/ParkingWorld/scene/real_vehicle/2025-01-11-12-20-22/ret/grid_map.yaml"
PUB_BEV_GT = False # 是否发布BEV_GT

# 与 inference/camera_para_four.json 内参分辨率一致（480×270）。
VEHICLE_CALIB_PIL_W, VEHICLE_CALIB_PIL_H = 480, 270

# 实车针孔虚拟相机（顺序对应 CAM_FRONT, CAM_BACK, CAM_LEFT, CAM_RIGHT），与 inference_HOPE_sac.py 一致
VEHICLE_PINHOLE_IMAGE_TOPICS = (
    "/driver/pinhole_vitual/front",
    "/driver/pinhole_vitual/back",
    "/driver/pinhole_vitual/left",
    "/driver/pinhole_vitual/right",
)

SIM_CAMERA_TOPICS = (
    "/CAM_FRONT",
    "/CAM_BACK",
    "/CAM_LEFT",
    "/CAM_RIGHT",
)
CAMERA_TAGS = ("CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT")

GEAR_CMD_D = 1
GEAR_CMD_R = 2
GEAR_FB_R = 9
GEAR_FB_D = 11


@dataclass
class SimVehicleParams:
    """Low-speed CS55 approximation used only by --run_mode sim.

    CS55 public specs are approximately length 4.50 m, width 1.855 m,
    wheelbase 2.65 m, curb mass 1.46--1.52 t.  The controller already uses
    wheelbase 2.65 m and steering ratio 15.58, so the simulator mirrors that
    interface and only approximates longitudinal actuation.
    """

    rate_hz: float = 50.0
    wheel_base: float = 2.65
    mass_kg: float = 1490.0
    steer_ratio: float = 15.58
    steer_time_constant: float = 0.18
    steer_rate_limit_deg_s: float = 260.0
    max_steer_wheel_deg: float = 500.0
    torque_max: float = 3000.0
    torque_response_scale: float = 900.0
    max_drive_accel: float = 2.0
    drive_deadband_torque: float = 15.0
    launch_accel: float = 0.12
    rolling_drag: float = 0.08
    viscous_drag: float = 0.03
    max_forward_speed: float = 2.5
    max_reverse_speed: float = 2.5
    max_brake_decel: float = 3.5
    pose_command_rate_hz: float = 2.0


class SimVehicleBridge:
    """Bridge control.cc CAN-like commands to the existing 3DGS simulator API.

    The simulator interface is left untouched: the bridge drives the vehicle
    only through /relative_pose_set, while simulator-owned /localization remains
    the pose source for inference and parking_control.
    """

    def __init__(self, params: SimVehicleParams):
        self.params = params
        self.lock = threading.Lock()
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.v = 0.0
        self.steer_wheel_deg = 0.0
        self.target_steer_wheel_deg = 0.0
        self.last_torque_cmd = 0.0
        self.last_brake_decel = 0.0
        self.last_gear_cmd = GEAR_CMD_D
        self.drive_mode = "idle"
        self.direct_speed_cmd = 0.0
        self.direct_front_steer_cmd = 0.0
        self.direct_eval_increments = []
        self.direct_eval_index = 0
        self.direct_eval_active = False
        self.direct_eval_start_time = rospy.Time(0)
        self.direct_eval_step_dt = 0.05
        self.last_update_time = rospy.Time.now()
        self.pose_ready = False
        self.accum_dx = 0.0
        self.accum_dy = 0.0
        self.accum_dyaw = 0.0
        self.history = []

        self.pub_relative_pose = rospy.Publisher("/relative_pose_set", Pose, queue_size=1)
        self.pub_speed_feedback = rospy.Publisher(
            "/rock_can/speed_feedback", SpeedFeedback, queue_size=1
        )
        self.pub_steer_feedback = rospy.Publisher(
            "/rock_can/steer_feedback", SteerFeedback, queue_size=1
        )
        self.pub_start = rospy.Publisher("/e2e_parking/start", Bool, queue_size=1)

        rospy.Subscriber("/localization", Odometry, self._localization_cb, queue_size=1)
        rospy.Subscriber("/rock_can/speed_command", speedcmd, self._speed_cmd_cb, queue_size=1)
        rospy.Subscriber("/rock_can/brake_command", brakecmd, self._brake_cmd_cb, queue_size=1)
        rospy.Subscriber("/rock_can/steer_command", steercmd, self._steer_cmd_cb, queue_size=1)

        self.timer = rospy.Timer(rospy.Duration(1.0 / self.params.rate_hz), self._on_timer)
        self.pose_timer = rospy.Timer(
            rospy.Duration(1.0 / self.params.pose_command_rate_hz),
            self._publish_relative_pose,
        )
        rospy.loginfo(
            "SIM rock_can bridge enabled: feedback %.1f Hz, relative pose %.1f Hz, wheelbase %.2f m, mass %.0f kg",
            self.params.rate_hz,
            self.params.pose_command_rate_hz,
            self.params.wheel_base,
            self.params.mass_kg,
        )

    def publish_start(self):
        self.pub_start.publish(Bool(data=True))

    def pose(self):
        with self.lock:
            return self.x, self.y, self.yaw, self.v, self.steer_wheel_deg

    def trajectory_history(self):
        with self.lock:
            return list(self.history)

    def direct_eval_running(self):
        with self.lock:
            return self.drive_mode == "direct" and self.direct_eval_active

    def set_drive_mode(self, mode):
        if mode not in ("idle", "human", "direct", "control"):
            return
        with self.lock:
            self.drive_mode = mode
            if mode in ("idle", "control"):
                self.direct_speed_cmd = 0.0
                self.direct_front_steer_cmd = 0.0
                self.direct_eval_increments = []
                self.direct_eval_index = 0
                self.direct_eval_active = False
                self.direct_eval_start_time = rospy.Time(0)
            if mode == "idle":
                self.last_torque_cmd = 0.0
                self.last_brake_decel = 0.0
                self.target_steer_wheel_deg = 0.0

    def set_direct_action(self, steer_rad, speed_mps):
        with self.lock:
            prev_speed_cmd = self.direct_speed_cmd
            self.direct_eval_increments = []
            self.direct_eval_index = 0
            self.direct_eval_active = False
            self.direct_eval_start_time = rospy.Time(0)
            self.direct_front_steer_cmd = float(
                np.clip(steer_rad, -math.radians(25.0), math.radians(25.0))
            )
            self.direct_speed_cmd = float(
                np.clip(speed_mps, -self.params.max_reverse_speed, self.params.max_forward_speed)
            )
            if self.drive_mode in ("human", "direct") and (
                abs(self.direct_speed_cmd) < 1e-6
                or prev_speed_cmd * self.direct_speed_cmd < 0.0
            ):
                self.accum_dx = 0.0
                self.accum_dy = 0.0
                self.accum_dyaw = 0.0

    def start_direct_eval_action(self, steer_rad, speed_mps, world_increments, step_dt):
        with self.lock:
            self.drive_mode = "direct"
            self.direct_front_steer_cmd = float(
                np.clip(steer_rad, -math.radians(25.0), math.radians(25.0))
            )
            self.direct_speed_cmd = float(
                np.clip(speed_mps, -self.params.max_reverse_speed, self.params.max_forward_speed)
            )
            self.steer_wheel_deg = math.degrees(self.direct_front_steer_cmd) * self.params.steer_ratio
            self.v = self.direct_speed_cmd
            self.direct_eval_increments = list(world_increments or [])
            self.direct_eval_index = 0
            self.direct_eval_active = bool(self.direct_eval_increments)
            self.direct_eval_start_time = rospy.Time.now()
            self.direct_eval_step_dt = max(1e-3, float(step_dt))
            self.accum_dx = 0.0
            self.accum_dy = 0.0
            self.accum_dyaw = 0.0

    def stop(self, clear_history=False):
        with self.lock:
            self.v = 0.0
            self.steer_wheel_deg = 0.0
            self.last_torque_cmd = 0.0
            self.last_brake_decel = 0.0
            self.target_steer_wheel_deg = 0.0
            self.direct_speed_cmd = 0.0
            self.direct_front_steer_cmd = 0.0
            self.direct_eval_increments = []
            self.direct_eval_index = 0
            self.direct_eval_active = False
            self.direct_eval_start_time = rospy.Time(0)
            self.accum_dx = 0.0
            self.accum_dy = 0.0
            self.accum_dyaw = 0.0
            if clear_history:
                self.history = []

    def _localization_cb(self, msg):
        orientation_q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion(
            [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        )
        with self.lock:
            self.x = float(msg.pose.pose.position.x)
            self.y = float(msg.pose.pose.position.y)
            self.yaw = float(yaw)
            self.pose_ready = True
            self.history.append((self.x, self.y, self.yaw))
            if len(self.history) > 5000:
                self.history = self.history[-5000:]

    def _speed_cmd_cb(self, msg):
        with self.lock:
            if self.drive_mode != "control":
                return
            if msg.enable_auto_speed:
                self.last_torque_cmd = float(msg.speed_cmd)
            self.last_gear_cmd = int(msg.gear) if int(msg.gear) in (GEAR_CMD_D, GEAR_CMD_R) else self.last_gear_cmd

    def _brake_cmd_cb(self, msg):
        with self.lock:
            if self.drive_mode != "control":
                return
            self.last_brake_decel = float(msg.deceleration) if msg.enable_auto_brake else 0.0

    def _steer_cmd_cb(self, msg):
        with self.lock:
            if self.drive_mode != "control":
                return
            if msg.enable_auto_steer:
                self.target_steer_wheel_deg = float(
                    np.clip(
                        msg.steer_cmd,
                        -self.params.max_steer_wheel_deg,
                        self.params.max_steer_wheel_deg,
                    )
                )

    def _on_timer(self, _evt):
        now = rospy.Time.now()
        dt = max(1e-3, min(0.1, (now - self.last_update_time).to_sec()))
        self.last_update_time = now

        with self.lock:
            p = self.params
            if self.drive_mode in ("human", "direct"):
                self.steer_wheel_deg = math.degrees(self.direct_front_steer_cmd) * p.steer_ratio
                target_steer_wheel_deg = self.steer_wheel_deg
            elif self.drive_mode == "idle":
                target_steer_wheel_deg = 0.0
            else:
                target_steer_wheel_deg = self.target_steer_wheel_deg

            if self.drive_mode not in ("human", "direct"):
                steer_err = target_steer_wheel_deg - self.steer_wheel_deg
                max_delta = p.steer_rate_limit_deg_s * dt
                steer_step = np.clip(steer_err * min(1.0, dt / p.steer_time_constant), -max_delta, max_delta)
                self.steer_wheel_deg += float(steer_step)

            if self.drive_mode == "direct" and self.direct_eval_active:
                self.v = self.direct_speed_cmd
                drive_accel = 0.0
                brake_accel = 0.0
            elif self.drive_mode in ("human", "direct"):
                self.v = self.direct_speed_cmd
                drive_accel = 0.0
                brake_accel = 0.0
            elif self.drive_mode == "idle":
                drive_accel = 0.0
                brake_accel = -math.copysign(min(abs(self.v) / max(dt, 1e-3), p.max_brake_decel), self.v) if abs(self.v) > 0.01 else 0.0
            else:
                drive_sign = 1.0 if self.last_gear_cmd != GEAR_CMD_R else -1.0
                torque = max(0.0, self.last_torque_cmd)
                if torque > p.drive_deadband_torque:
                    torque_ratio = np.clip(
                        (torque - p.drive_deadband_torque)
                        / max(1.0, p.torque_response_scale - p.drive_deadband_torque),
                        0.0,
                        1.0,
                    )
                    drive_accel = drive_sign * (
                        p.launch_accel + p.max_drive_accel * torque_ratio
                    )
                else:
                    drive_accel = 0.0

                brake_accel = 0.0
                if self.last_brake_decel < -1e-3:
                    if abs(self.v) > 0.03:
                        brake = min(abs(self.last_brake_decel), p.max_brake_decel)
                        brake_accel = -math.copysign(brake, self.v)
                    else:
                        brake_accel = 0.0

            if self.drive_mode not in ("human", "direct"):
                drag_accel = -p.rolling_drag * math.tanh(self.v / 0.25) - p.viscous_drag * self.v
                accel = drive_accel + brake_accel + drag_accel
                self.v += accel * dt
                self.v = float(np.clip(self.v, -p.max_reverse_speed, p.max_forward_speed))
                if abs(self.v) < 0.015 and abs(drive_accel) < 0.02:
                    self.v = 0.0

            if not (self.drive_mode == "direct" and self.direct_eval_active):
                front_steer = math.radians(self.steer_wheel_deg) / p.steer_ratio
                dx = self.v * math.cos(self.yaw) * dt
                dy = self.v * math.sin(self.yaw) * dt
                dyaw = self.v * math.tan(front_steer) / p.wheel_base * dt
                if self.pose_ready:
                    self.accum_dx += dx
                    self.accum_dy += dy
                    self.accum_dyaw += dyaw
                self.x += dx
                self.y += dy
                self.yaw += dyaw
                self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))

            v, steer_wheel = self.v, self.steer_wheel_deg
            if self.drive_mode in ("human", "direct"):
                gear_feedback = GEAR_FB_R if self.v < -0.03 else GEAR_FB_D
            else:
                gear_feedback = GEAR_FB_R if self.last_gear_cmd == GEAR_CMD_R else GEAR_FB_D

        self._publish_feedback(now, v, steer_wheel, gear_feedback)

    def _publish_relative_pose(self, _evt):
        with self.lock:
            if not self.pose_ready:
                return
            if self.drive_mode == "direct" and self.direct_eval_active:
                if self.direct_eval_index >= len(self.direct_eval_increments):
                    self.direct_eval_active = False
                    self.direct_speed_cmd = 0.0
                    self.v = 0.0
                    return
                elapsed = max(0.0, (rospy.Time.now() - self.direct_eval_start_time).to_sec())
                target_index = int(math.floor(elapsed / self.direct_eval_step_dt + 1e-9))
                target_index = min(target_index, len(self.direct_eval_increments))
                if target_index <= self.direct_eval_index:
                    return
                increments = self.direct_eval_increments[self.direct_eval_index:target_index]
                dx = sum(item[0] for item in increments)
                dy = sum(item[1] for item in increments)
                dyaw = sum(item[2] for item in increments)
                self.direct_eval_index = target_index
                self.x += dx
                self.y += dy
                self.yaw = math.atan2(math.sin(self.yaw + dyaw), math.cos(self.yaw + dyaw))
                self.history.append((self.x, self.y, self.yaw))
                if len(self.history) > 5000:
                    self.history = self.history[-5000:]
                if self.direct_eval_index >= len(self.direct_eval_increments):
                    self.direct_eval_active = False
                    self.direct_speed_cmd = 0.0
                    self.v = 0.0
            else:
                dx, dy, dyaw = self.accum_dx, self.accum_dy, self.accum_dyaw
                self.accum_dx = 0.0
                self.accum_dy = 0.0
                self.accum_dyaw = 0.0

        if abs(dx) < 1e-5 and abs(dy) < 1e-5 and abs(dyaw) < 1e-5:
            return
        pose = Pose()
        pose.position.x = dx
        pose.position.y = dy
        pose.position.z = dyaw
        pose.orientation.w = 1.0
        self.pub_relative_pose.publish(pose)

    def _publish_feedback(self, stamp, v, steer_wheel_deg, gear_feedback):
        spd = SpeedFeedback()
        spd.header.stamp = stamp
        spd.header.frame_id = "base_link"
        spd.IsValid = True
        spd.speed_cms = abs(v) * 100.0
        spd.speed_kmh = abs(v) * 3.6
        spd.gear = gear_feedback
        self.pub_speed_feedback.publish(spd)

        st = SteerFeedback()
        st.header.stamp = stamp
        st.header.frame_id = "base_link"
        st.SteerAngle = steer_wheel_deg
        st.SteerAngulaSpeed = 0
        self.pub_steer_feedback.publish(st)

class ROSInterface:
    def __init__(
        self,
        run_mode="vehicle",
        sim_bridge=None,
        camera_topics=None,
    ):
        self.run_mode = run_mode
        self.sim_bridge = sim_bridge

        self.gt_occ = None
        self.ego_pos_2d = None
        self.dest_pos_2d = None
        self.ego_pos_3d = None
        self.dest_pos_3d = None
        self.current_speed_mps = None

        self.cv_bev_image = None

        self.bridge = CvBridge()
        self.image_topics = ()
        self.image_subscribers = []
        self.image_sync = None

        self.pil_images = {
            "CAM_FRONT": None,  # PIL Image 480 * 270
            "CAM_BACK": None,
            "CAM_LEFT": None,
            "CAM_RIGHT": None
        }

        if self.run_mode == "sim":
            image_topics = self._discover_sim_camera_topics(tuple(camera_topics or SIM_CAMERA_TOPICS))
            self._subscribe_sim_cameras(image_topics)
            rospy.loginfo("SIM cameras use independent subscribers; ROS time synchronization is skipped.")
        else:
            image_topics = VEHICLE_PINHOLE_IMAGE_TOPICS
            self.image_topics = image_topics
            self.image_subscribers = [MFSubscriber(tp, Image) for tp in image_topics]
            self.image_sync = ApproximateTimeSynchronizer(self.image_subscribers, queue_size=10, slop=0.1)
            self.image_sync.registerCallback(self.set_images)
        rospy.loginfo(
            "inference_HOPE_sac_odom mode=%s cameras: %s",
            self.run_mode,
            str(self.image_topics),
        )

        # rospy.Subscriber('/Odometry', Odometry, self.set_ego)
        rospy.Subscriber('/localization', Odometry, self.localization_callback)
        rospy.Subscriber('/rock_can/speed_feedback', SpeedFeedback, self.speed_feedback_callback)


        rospy.Subscriber('/e2e_parking/set_target_point', Bool, self.set_target)

        rospy.Subscriber(f'/bev_gt', Image, self.set_bev_gt)

        # latch=True：晚连上的 rostopic echo / RViz 仍能收到最后一次 Path
        self.traj_pub = rospy.Publisher("/e2e_traj_pred_topic", Path, queue_size=10, latch=True)
        self.traj_map_pub = rospy.Publisher(
            "/e2e_traj_pred_topic_in_map", Path, queue_size=10, latch=True
        )
        # 给 Master/订阅端一点时间完成握手（对“刚起节点立刻发”也稍有帮助）
        rospy.sleep(0.2)
        rospy.loginfo(
            "轨迹话题(解析后，含命名空间): ego=%s map=%s",
            rospy.resolve_name("/e2e_traj_pred_topic"),
            rospy.resolve_name("/e2e_traj_pred_topic_in_map"),
        )

        self.bev_publisher = rospy.Publisher(f'/bev_gt', Image, queue_size=1)
        # Latch start so late subscribers and `rostopic echo -n 1` can see the
        # latest parking enable state after the one-shot vehicle publish.
        self.start_pub = rospy.Publisher("/e2e_parking/start", Bool, queue_size=1, latch=True)
        self._sim_control_started = False


        # BEV地图加载
        # self.occupied_map, self.origin, self.resolution = self.load_grid_map(GRID_MAP_PATH)

        # 针孔虚拟图无需鱼眼去畸变节点

        # self.target_map_obj = TargetMap()

    def _discover_sim_camera_topics(self, preferred_topics):
        try:
            published = rospy.get_published_topics()
        except Exception as exc:
            rospy.logwarn("SIM camera discovery failed, using configured topics %s: %s", preferred_topics, exc)
            return preferred_topics

        image_topics = {
            topic for topic, msg_type in published if msg_type == "sensor_msgs/Image"
        }
        if not image_topics:
            return preferred_topics

        discovered = []
        for tag in CAMERA_TAGS:
            exact = f"/{tag}"
            if exact in image_topics:
                discovered.append(exact)
                continue
            pattern = re.compile(rf"^/{re.escape(tag)}(_\d+)?$")
            candidates = sorted(topic for topic in image_topics if pattern.match(topic))
            if candidates:
                discovered.append(candidates[0])

        if len(discovered) == len(CAMERA_TAGS):
            discovered = tuple(discovered)
            if discovered != tuple(preferred_topics):
                rospy.loginfo("Auto-discovered SIM camera topics: %s", discovered)
            return discovered
        return preferred_topics

    def _subscribe_sim_cameras(self, image_topics):
        for sub in self.image_subscribers:
            try:
                sub.unregister()
            except Exception:
                pass
        self.image_subscribers = []
        self.image_topics = tuple(image_topics)
        for topic, tag in zip(self.image_topics, CAMERA_TAGS):
            sub = rospy.Subscriber(
                topic,
                Image,
                self.set_single_image,
                callback_args=tag,
                queue_size=1,
                buff_size=2**24,
            )
            self.image_subscribers.append(sub)

    def maybe_resubscribe_sim_cameras(self):
        if self.run_mode != "sim" or self.images_ready():
            return
        discovered = self._discover_sim_camera_topics(self.image_topics or SIM_CAMERA_TOPICS)
        if tuple(discovered) != tuple(self.image_topics):
            rospy.logwarn(
                "SIM camera topics changed from %s to %s; resubscribing.",
                self.image_topics,
                discovered,
            )
            self._subscribe_sim_cameras(discovered)

    def sim_image_topic_snapshot(self):
        try:
            topics = rospy.get_published_topics()
        except Exception:
            return []
        return sorted(
            topic for topic, msg_type in topics
            if msg_type == "sensor_msgs/Image" and "CAM" in topic
        )



    def load_grid_map(self, grid_map_yaml):
        """加载grid_map.yaml以及占据图"""
        with open(grid_map_yaml, 'r') as f:
            grid_map_data = yaml.safe_load(f)

        image_path = grid_map_data['image']
        map_image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

        origin = grid_map_data['origin']
        resolution = grid_map_data['resolution']
        occupied_thresh = grid_map_data['occupied_thresh']
        free_thresh = grid_map_data['free_thresh']

        # 转化为二值化占据图
        occupied_map = (map_image >= (occupied_thresh * 255)).astype(np.uint8) * 255
        return occupied_map, origin, resolution


    def set_bev_gt(self, msg):
        self.cv_bev_image = self.bridge.imgmsg_to_cv2(msg, "mono8")

    def get_bev_gt(self):
        return self.cv_bev_image

    def set_target(self, msg):
        if not msg.data:
            return
        self.dest_pos_2d = self.ego_pos_2d.copy()
        self.dest_pos_3d = self.ego_pos_3d.copy()
        rospy.loginfo(f'Dest Position X: "{self.dest_pos_2d[0]}", Y: "{self.dest_pos_2d[1]}", Yaw: "{self.dest_pos_2d[2] * 57.3}"')

    def localization_callback(self, msg):
        self.set_ego(msg)
        twist = msg.twist.twist
        odom_speed = math.hypot(twist.linear.x, twist.linear.y)
        if odom_speed > 1e-3:
            self.current_speed_mps = odom_speed
        if PUB_BEV_GT:
            self.odometry_callback(msg)

    def speed_feedback_callback(self, msg):
        if hasattr(msg, "speed_cms") and msg.speed_cms is not None:
            self.current_speed_mps = abs(float(msg.speed_cms)) / 100.0
        elif hasattr(msg, "speed_kmh") and msg.speed_kmh is not None:
            self.current_speed_mps = abs(float(msg.speed_kmh)) / 3.6


    def set_ego(self, msg):
        # Extract the position (x, y) from the message
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z
        # Extract the orientation quaternion and convert it to Euler angles
        orientation_q = msg.pose.pose.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        (roll, pitch, yaw) = euler_from_quaternion(orientation_list)

        self.ego_pos_2d = [x, y, yaw]
        self.ego_pos_3d = [x, y, z, orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]

        # rospy.loginfo(f'Ego Position X: "{x}", Y: "{y}", Yaw: "{yaw * 57.3}"')

    def odometry_callback(self, msg):
        # 提取位置信息
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # 提取四元数并转换为欧拉角
        orientation_q = msg.pose.pose.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        (_, _, yaw) = euler_from_quaternion(orientation_list)

        # 打印 x, y, yaw
        # rospy.loginfo(f"x: {x:.2f}, y: {y:.2f}, yaw: {math.degrees(yaw):.2f} degrees")

        vehicle_pose = [-x, y, np.pi + yaw]
        # bev_map = self.get_bev_map(self.occupied_map, self.origin, self.resolution, vehicle_pose, bev_range=10.0)

        # bev_map_msg = self.bridge.cv2_to_imgmsg(bev_map, encoding="mono8")
        # self.bev_publisher.publish(bev_map_msg)

    # def get_bev_map(self, occupied_map, origin, resolution, vehicle_pose, bev_range=20.0):
    #     """
    #     生成以车辆为中心的鸟瞰视图，车辆朝向右侧
    #     :param occupied_map: 全局占据图
    #     :param origin: 地图左下角的原点坐标
    #     :param resolution: 地图分辨率 (米/像素)
    #     :param vehicle_pose: 车辆位姿 [x, y, yaw]，yaw 以弧度表示
    #     :param bev_range: BEV 范围（米）
    #     :return: BEV 图像
    #     """
    #     x, y, yaw = vehicle_pose

    #     # 计算车辆在地图中的像素坐标
    #     dx = x - origin[0]
    #     dy = y - origin[1]
    #     cx = int(dx / resolution)
    #     cy = int(dy / resolution)

    #     # 计算裁剪区域（以车辆为中心的正方形区域）
    #     bev_range_pixels = int(bev_range / resolution)
    #     crop_x_min = max(0, cx - bev_range_pixels)
    #     crop_x_max = min(occupied_map.shape[1], cx + bev_range_pixels)
    #     crop_y_min = max(0, cy - bev_range_pixels)
    #     crop_y_max = min(occupied_map.shape[0], cy + bev_range_pixels)

    #     cropped_map = occupied_map[crop_y_min:crop_y_max, crop_x_min:crop_x_max]

    #     # 将裁剪区域中心平移到车辆中心
    #     translation_x = bev_range_pixels - (cx - crop_x_min)
    #     translation_y = bev_range_pixels - (cy - crop_y_min)

    #     # 生成一个更大的临时图像以便旋转操作
    #     padded_map = np.full((bev_range_pixels * 2, bev_range_pixels * 2), 255, dtype=np.uint8)
    #     start_x = max(0, translation_x - cropped_map.shape[1] // 2)
    #     start_y = max(0, translation_y - cropped_map.shape[0] // 2)

    #     padded_map[start_y:start_y + cropped_map.shape[0], start_x:start_x + cropped_map.shape[1]] = cropped_map

    #     # 旋转地图，使车辆朝向右侧
    #     angle = -np.degrees(yaw)  # 偏航角转换为旋转角度（负号表示顺时针旋转）
    #     rotated_map = self.rotate_map(padded_map, (bev_range_pixels, bev_range_pixels), angle)

    #     # 裁剪到最终的 BEV 范围
    #     final_bev_map = rotated_map[
    #                     bev_range_pixels - bev_range_pixels:bev_range_pixels + bev_range_pixels,
    #                     bev_range_pixels - bev_range_pixels:bev_range_pixels + bev_range_pixels
    #                     ]

    #     return final_bev_map

    def rotate_map(self, map_image, center, angle):
        """
        对地图进行旋转
        :param map_image: 原始地图图像
        :param center: 旋转中心 (cx, cy)
        :param angle: 旋转角度（度数）
        :return: 旋转后的地图图像
        """
        h, w = map_image.shape
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)
        rotated_map = cv2.warpAffine(map_image, rotation_matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
        return rotated_map

    def _store_image(self, msg, tag):
        cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")

        cv_image = cv2.resize(
            cv_image,
            (VEHICLE_CALIB_PIL_W, VEHICLE_CALIB_PIL_H),
            interpolation=cv2.INTER_AREA,
        )

        cv_image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

        self.pil_images[tag] = PILImage.fromarray(cv_image_rgb)

    def set_single_image(self, msg, tag):
        self._store_image(msg, tag)

    def set_images(self, *msgs):
        for idx, tag in enumerate(CAMERA_TAGS):
            self._store_image(msgs[idx], tag)


    def get_pil_image(self):
        return self.pil_images

    def images_ready(self):
        return all(self.pil_images[k] is not None for k in self.pil_images)

    def missing_images(self):
        return [k for k, v in self.pil_images.items() if v is None]

    def get_ego_pos_2d(self):
        # [x, y, yaw]
        return self.ego_pos_2d

    def get_dest_pos_2d(self):
        # [x, y, yaw]
        return self.dest_pos_2d

    def get_ego_pos_3d(self):
        # [x, y, z, qx, qy, qz, qw]
        return self.ego_pos_3d

    def get_dest_pos_3d(self):
        # [x, y, z, qx, qy, qz, qw]
        return self.dest_pos_3d

    def get_current_speed_mps(self):
        return self.current_speed_mps


    def trajectory_to_path(self, trajectory, frame_id="base_link"):
        """
        Convert a trajectory to a ROS Path message.

        Args:
            trajectory (list of tuple): [(x, y, heading), ...], heading in radians.
            frame_id (str): Frame ID for the Path message.

        Returns:
            Path: ROS Path message.
        """
        path = Path()
        path.header.stamp = rospy.Time.now()
        path.header.frame_id = frame_id

        for point in trajectory:
            x, y, heading = point
            pose = PoseStamped()
            pose.header.stamp = path.header.stamp
            pose.header.frame_id = frame_id

            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.position.z = 0.0

            quaternion = tf.transformations.quaternion_from_euler(0, 0, heading)
            pose.pose.orientation.x = quaternion[0]
            pose.pose.orientation.y = quaternion[1]
            pose.pose.orientation.z = quaternion[2]
            pose.pose.orientation.w = quaternion[3]

            path.poses.append(pose)

        return path

    def transform_to_world(self, trajectory, ego_pose):
        """
        Transform trajectory points from ego frame to world frame.

        Args:
            trajectory (list of tuple): [(x, y, heading), ...], heading in radians.
            ego_pose (tuple): (x, y, heading) of the ego vehicle in world coordinates.

        Returns:
            list of tuple: Transformed trajectory [(x, y, heading), ...] in world coordinates.
        """
        ego_x, ego_y, ego_heading = ego_pose
        transformed_trajectory = []

        for point in trajectory:
            x, y, heading = point

            # Transform position
            world_x = x * math.cos(ego_heading) - y * math.sin(ego_heading) + ego_x
            world_y = x * math.sin(ego_heading) + y * math.cos(ego_heading) + ego_y

            # Transform heading
            world_heading = heading + ego_heading

            transformed_trajectory.append((world_x, world_y, world_heading))

        return transformed_trajectory

    def publish_trajectory(self, trajectory, ego_pose, publish_vehicle_start=False):
        """
        Publish trajectory in ego and world coordinates.

        Args:
            trajectory (list of tuple): [(x, y, heading), ...], heading in radians.
            ego_pose (tuple): (x, y, heading) of the ego vehicle in world coordinates.
        """
        # Convert to Path in ego coordinates
        traj_path = self.trajectory_to_path(trajectory, frame_id="base_link")
        print("type of traj_path: ", type(traj_path))
        # print("length of traj_path: ", len(traj_path.poses))
        # print("first poses in traj_path: ", traj_path.poses[:1])
        print("last poses in traj_path: ", traj_path.poses[-1:])

        if rospy.is_shutdown():
            rospy.logwarn("rospy 已关闭，不应再 publish")
            return

        if self.run_mode == "sim":
            if self.sim_bridge is not None:
                self.sim_bridge.publish_start()
            else:
                self.start_pub.publish(Bool(data=True))
            rospy.sleep(0.05)
            if not self._sim_control_started:
                self._sim_control_started = True
                rospy.loginfo("SIM mode: published /e2e_parking/start before trajectory.")
        elif self.run_mode == "vehicle":
            self.start_pub.publish(Bool(data=True))
            rospy.sleep(0.05)
            if publish_vehicle_start:
                rospy.loginfo("Vehicle mode: published /e2e_parking/start before trajectory.")

        self.traj_pub.publish(traj_path)

        # Transform to world coordinates
        world_trajectory = self.transform_to_world(trajectory, ego_pose)
        # Convert to Path in world coordinates
        world_path = self.trajectory_to_path(world_trajectory, frame_id="map")
        self.traj_map_pub.publish(world_path)


WEB_UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Parking Inference Console</title>
  <style>
    :root {
      --bg: #101316;
      --panel: #171c20;
      --panel-2: #1f262b;
      --text: #ecf1f4;
      --muted: #98a5ad;
      --line: #2f3940;
      --green: #49b26b;
      --red: #d85f5f;
      --yellow: #d7b24a;
      --blue: #5a9fe8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .app {
      display: grid;
      grid-template-columns: minmax(560px, 1.65fr) minmax(340px, 0.75fr);
      gap: 18px;
      padding: 18px;
      height: 100vh;
      min-height: 0;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
    }
    .left, .right { display: flex; flex-direction: column; min-height: 0; }
    .left {
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      min-height: 0;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      background: #14191d;
    }
    h1, h2, h3 { margin: 0; letter-spacing: 0; }
    h1 { font-size: 18px; font-weight: 650; }
    h2 { font-size: 15px; font-weight: 650; }
    h3 { font-size: 13px; color: var(--muted); font-weight: 600; text-transform: uppercase; }
    .status-pill {
      padding: 6px 10px;
      border-radius: 999px;
      background: var(--panel-2);
      border: 1px solid var(--line);
      font-size: 12px;
      color: var(--muted);
      white-space: nowrap;
    }
    .bev-wrap {
      position: relative;
      flex: initial;
      min-height: 0;
      display: grid;
      place-items: center;
      padding: 6px;
      height: 100%;
      max-height: 100%;
      aspect-ratio: auto;
      align-self: center;
      width: 100%;
      overflow: hidden;
      background:
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        #0d1012;
      background-size: 28px 28px;
    }
    #bev {
      display: block;
      width: auto;
      height: 96%;
      max-width: 96%;
      max-height: 96%;
      object-fit: contain;
      border-radius: 6px;
      image-rendering: auto;
      border: 1px solid #2a3339;
      background: #0b0d0f;
    }
    .click-dot {
      position: absolute;
      width: 12px;
      height: 12px;
      margin: -6px 0 0 -6px;
      border-radius: 50%;
      border: 2px solid white;
      background: var(--red);
      pointer-events: none;
      display: none;
    }
    .meters {
      padding: 12px 16px 14px;
      border-top: 1px solid var(--line);
      background: #14191d;
      flex: 0 0 auto;
    }
    .meter-row {
      display: grid;
      grid-template-columns: 84px 1fr 82px;
      gap: 12px;
      align-items: center;
      margin-top: 10px;
      font-size: 13px;
    }
    .track {
      height: 12px;
      border-radius: 999px;
      background: #2c353b;
      overflow: hidden;
      border: 1px solid #39444b;
      position: relative;
    }
    .track::after {
      content: "";
      position: absolute;
      top: -4px;
      bottom: -4px;
      left: 50%;
      width: 1px;
      background: rgba(255,255,255,0.42);
      z-index: 2;
    }
    .fill {
      position: absolute;
      top: 0;
      height: 100%;
      left: 50%;
      width: 0%;
      background: var(--green);
      transition: left 120ms linear, width 120ms linear;
    }
    .fill.steer { background: var(--blue); }
    .fill.neg { background: var(--red); }
    .limit-fill {
      position: absolute;
      top: 0;
      height: 100%;
      left: 0%;
      width: 100%;
      border-radius: 999px;
      background: rgba(255,255,255,0.42);
    }
    .limit-fill::before,
    .limit-fill::after {
      content: "";
      position: absolute;
      top: 50%;
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: #fff;
      transform: translate(-50%, -50%);
      box-shadow: 0 0 4px rgba(255,255,255,0.45);
    }
    .limit-fill::before { left: 0; }
    .limit-fill::after { left: 100%; }
    .limit-input {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      opacity: 0;
      cursor: pointer;
      z-index: 3;
      margin: 0;
    }
    .meter-row.disabled { opacity: 0.35; }
    .meter-row.disabled .limit-input { pointer-events: none; }
    .value { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
    .right { padding: 0; }
    .section { padding: 16px; border-bottom: 1px solid var(--line); }
    .section:last-child { border-bottom: 0; }
    .target-section { padding: 22px 16px 26px; }
    .target-section button { width: 100%; margin-top: 14px; text-align: center; }
    .target-section .desc { margin-top: 10px; }
    .mode-grid { display: grid; grid-template-columns: 1fr; gap: 10px; margin-top: 12px; }
    button {
      border: 1px solid var(--line);
      color: var(--text);
      background: var(--panel-2);
      padding: 11px 12px;
      border-radius: 7px;
      font-size: 14px;
      font-weight: 620;
      text-align: left;
      cursor: pointer;
      transition: border-color 120ms ease, background 120ms ease, transform 80ms ease;
    }
    button:hover { border-color: #51616a; background: #253038; }
    button:active { transform: translateY(1px); }
    button.active { border-color: var(--green); background: rgba(73,178,107,0.16); }
    button.danger { border-color: rgba(216,95,95,0.35); color: #ffd7d7; }
    button.danger:hover { background: rgba(216,95,95,0.12); }
    .desc { margin-top: 4px; color: var(--muted); font-weight: 450; font-size: 12px; line-height: 1.35; }
    .toggle-row { display: flex; gap: 10px; margin-top: 12px; }
    .toggle-row button { flex: 1; text-align: center; }
    .kv {
      display: grid;
      grid-template-columns: 116px 1fr;
      gap: 8px 12px;
      margin-top: 12px;
      font-size: 13px;
      color: var(--muted);
    }
    .kv strong { color: var(--text); font-weight: 600; }
    @media (max-width: 940px) {
      .app { grid-template-columns: 1fr; height: auto; min-height: 100vh; }
      .left { min-height: 72vh; }
    }
  </style>
</head>
<body>
  <main class="app">
    <section class="panel left">
      <div class="header">
        <div>
          <h1>Parking Inference Console</h1>
          <div class="desc">Click two points on the BEV image: slot position first, heading second.</div>
        </div>
        <div id="statePill" class="status-pill">Connecting</div>
      </div>
      <div class="bev-wrap" id="bevWrap">
        <img id="bev" alt="Predicted BEV" />
        <div id="dot1" class="click-dot"></div>
        <div id="dot2" class="click-dot"></div>
      </div>
      <div class="meters">
        <h2>Vehicle Feedback</h2>
        <div class="meter-row">
          <div>Speed</div>
          <div class="track"><div id="speedFill" class="fill"></div></div>
          <div id="speedValue" class="value">0.00 m/s</div>
        </div>
        <div class="meter-row">
          <div>Steer</div>
          <div class="track"><div id="steerFill" class="fill steer"></div></div>
          <div id="steerValue" class="value">0.0 deg</div>
        </div>
        <div class="meter-row disabled" id="speedLimitRow">
          <div>Spe Lim</div>
          <div class="track">
            <div id="speedLimitFill" class="limit-fill"></div>
            <input id="speedLimitInput" class="limit-input" type="range" min="0" max="100" value="100" />
          </div>
          <div id="speedLimitValue" class="value">±1.20</div>
        </div>
        <div class="meter-row disabled" id="steerLimitRow">
          <div>Ste Lim</div>
          <div class="track">
            <div id="steerLimitFill" class="limit-fill"></div>
            <input id="steerLimitInput" class="limit-input" type="range" min="0" max="100" value="100" />
          </div>
          <div id="steerLimitValue" class="value">±25.0°</div>
        </div>
      </div>
    </section>

    <aside class="panel right">
      <div class="header">
        <h2>Mode Control</h2>
        <div id="targetPill" class="status-pill">No target</div>
      </div>

      <div class="section">
        <h3>Driving Mode</h3>
        <div class="mode-grid">
          <button id="humanBtn" onclick="setMode('human')">
            Human Operation
            <div class="desc">Human fully drives the simulator with W/A/S/D. Spe Lim and Ste Lim are active only in this mode.</div>
          </button>
          <button id="directBtn" onclick="setMode('direct')">
            Pure Inference Simulation
            <div class="desc">Execute the inferred speed and front-wheel steer directly in the simulator.</div>
          </button>
          <button id="controlBtn" onclick="setMode('control')">
            Closed-Loop Control
            <div class="desc">Publish inferred trajectory, then let control.cc compute speed, brake, steer, and gear.</div>
          </button>
        </div>
      </div>

      <div class="section">
        <h3>Control Scheduling</h3>
        <div class="toggle-row">
          <button id="contBtn" onclick="setContinuous(true)">Continuous</button>
          <button id="seqBtn" onclick="setContinuous(false)">Sequential</button>
        </div>
        <div class="desc">Continuous mode refreshes start → trajectory periodically. Sequential mode waits for segment completion.</div>
      </div>

      <div class="section target-section">
        <h3>Target Slot</h3>
        <button class="danger" onclick="resetTarget()">Change Target</button>
        <div class="desc">Pauses autonomous execution, clears trajectory history, and re-enables BEV point selection.</div>
      </div>

    </aside>
  </main>

  <script>
    const bev = document.getElementById('bev');
    const wrap = document.getElementById('bevWrap');
    const dots = [document.getElementById('dot1'), document.getElementById('dot2')];
    const keys = new Set();
    let clicks = [];
    let targetReady = false;
    let mode = "control";
    let speedLimitRatio = 1.0;
    let steerLimitRatio = 1.0;
    let maxHumanSpeed = 1.2;
    let maxHumanSteerRad = 0.43;
    const speedLimitInput = document.getElementById('speedLimitInput');
    const steerLimitInput = document.getElementById('steerLimitInput');

    function log(msg) {
      void msg;
    }

    async function postJSON(url, payload) {
      const res = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload || {})
      });
      return res.json();
    }

    function setActive(id, active) {
      document.getElementById(id).classList.toggle('active', !!active);
    }

    async function setMode(next) {
      const out = await postJSON('/api/mode', {mode: next});
      log(out.message || `Mode set to ${next}`);
      updateState(out);
    }

    async function setContinuous(value) {
      const out = await postJSON('/api/continuous', {continuous: value});
      log(out.message || 'Control scheduling updated');
      updateState(out);
    }

    async function setLimits() {
      speedLimitRatio = Number(speedLimitInput.value) / 100.0;
      steerLimitRatio = Number(steerLimitInput.value) / 100.0;
      updateLimitUI();
      const out = await postJSON('/api/limits', {
        speed_ratio: speedLimitRatio,
        steer_ratio: steerLimitRatio
      });
      updateState(out);
    }

    async function resetTarget() {
      clicks = [];
      dots.forEach(d => d.style.display = 'none');
      const out = await postJSON('/api/reset_target', {});
      log(out.message || 'Target cleared');
      updateState(out);
    }

    function updateDots() {
      const rect = bev.getBoundingClientRect();
      clicks.forEach((p, i) => {
        dots[i].style.left = `${rect.left - wrap.getBoundingClientRect().left + p.displayX}px`;
        dots[i].style.top = `${rect.top - wrap.getBoundingClientRect().top + p.displayY}px`;
        dots[i].style.display = 'block';
      });
      for (let i = clicks.length; i < dots.length; i++) dots[i].style.display = 'none';
    }

    bev.addEventListener('click', async (evt) => {
      if (targetReady) {
        log('Press Change Target before selecting another slot.');
        return;
      }
      const rect = bev.getBoundingClientRect();
      const displayX = evt.clientX - rect.left;
      const displayY = evt.clientY - rect.top;
      const x = displayX * bev.naturalWidth / Math.max(1, rect.width);
      const y = displayY * bev.naturalHeight / Math.max(1, rect.height);
      if (clicks.length >= 2) clicks = [];
      clicks.push({x, y, displayX, displayY});
      updateDots();
      if (clicks.length === 1) log('Target position selected. Click a second point for slot heading.');
      if (clicks.length === 2) {
        const out = await postJSON('/api/target', {points: clicks.map(p => [p.x, p.y])});
        clicks = [];
        dots.forEach(d => d.style.display = 'none');
        log(out.message || 'Target selected');
        updateState(out);
      }
    });

    window.addEventListener('resize', updateDots);

    function keyName(evt) {
      const k = evt.key.toLowerCase();
      return ['w','a','s','d'].includes(k) ? k : null;
    }
    async function sendKeys() {
      await postJSON('/api/keys', {keys: Array.from(keys)});
    }
    window.addEventListener('keydown', (evt) => {
      const k = keyName(evt);
      if (!k || keys.has(k)) return;
      keys.add(k);
      sendKeys();
      evt.preventDefault();
    });
    window.addEventListener('keyup', (evt) => {
      const k = keyName(evt);
      if (!k) return;
      keys.delete(k);
      sendKeys();
      evt.preventDefault();
    });

    function setCenterFill(el, value, maxAbs, baseClass) {
      const norm = Math.max(-1, Math.min(1, maxAbs > 1e-6 ? value / maxAbs : 0));
      const pct = Math.abs(norm) * 50;
      el.className = `${baseClass}${norm < 0 ? ' neg' : ''}`;
      if (norm >= 0) {
        el.style.left = '50%';
        el.style.width = `${pct.toFixed(1)}%`;
      } else {
        el.style.left = `${(50 - pct).toFixed(1)}%`;
        el.style.width = `${pct.toFixed(1)}%`;
      }
    }

    function updateLimitUI() {
      const speedPct = Math.max(0, Math.min(100, speedLimitRatio * 100));
      const steerPct = Math.max(0, Math.min(100, steerLimitRatio * 100));
      const spdFill = document.getElementById('speedLimitFill');
      const strFill = document.getElementById('steerLimitFill');
      spdFill.style.left = `${50 - speedPct / 2}%`;
      spdFill.style.width = `${speedPct}%`;
      strFill.style.left = `${50 - steerPct / 2}%`;
      strFill.style.width = `${steerPct}%`;
      document.getElementById('speedLimitValue').textContent = `±${(maxHumanSpeed * speedLimitRatio).toFixed(3)}`;
      document.getElementById('steerLimitValue').textContent = `±${(maxHumanSteerRad * steerLimitRatio * 57.2958).toFixed(1)}°`;
      document.getElementById('speedLimitRow').classList.toggle('disabled', mode !== 'human');
      document.getElementById('steerLimitRow').classList.toggle('disabled', mode !== 'human');
    }

    function updateState(s) {
      if (!s || !s.mode) return;
      mode = s.mode;
      targetReady = !!s.target_ready;
      if (targetReady && clicks.length) {
        clicks = [];
        dots.forEach(d => d.style.display = 'none');
      }
      if (typeof s.speed_limit_ratio === 'number') speedLimitRatio = s.speed_limit_ratio;
      if (typeof s.steer_limit_ratio === 'number') steerLimitRatio = s.steer_limit_ratio;
      if (typeof s.phys_max_speed === 'number') maxHumanSpeed = s.phys_max_speed;
      if (typeof s.phys_max_steer === 'number') maxHumanSteerRad = s.phys_max_steer;
      speedLimitInput.value = Math.round(speedLimitRatio * 100);
      steerLimitInput.value = Math.round(steerLimitRatio * 100);
      setActive('humanBtn', s.mode === 'human');
      setActive('directBtn', s.mode === 'direct');
      setActive('controlBtn', s.mode === 'control');
      setActive('contBtn', !!s.continuous);
      setActive('seqBtn', !s.continuous);
      document.getElementById('statePill').textContent = `${s.mode_label || s.mode} · ${s.paused ? 'Paused' : 'Running'}`;
      document.getElementById('targetPill').textContent = targetReady ? 'Target locked' : 'Select target';
      const speed = Number(s.speed || 0);
      const steer = Number(s.steer_deg || 0);
      document.getElementById('speedValue').textContent = `${speed.toFixed(2)} m/s`;
      document.getElementById('steerValue').textContent = `${steer.toFixed(1)} deg`;
      setCenterFill(document.getElementById('speedFill'), speed, maxHumanSpeed, 'fill');
      setCenterFill(document.getElementById('steerFill'), steer, maxHumanSteerRad * 57.2958, 'fill steer');
      updateLimitUI();
    }

    speedLimitInput.addEventListener('input', () => {
      if (mode === 'human') setLimits();
    });
    steerLimitInput.addEventListener('input', () => {
      if (mode === 'human') setLimits();
    });

    async function pollState() {
      try {
        const res = await fetch('/api/state');
        updateState(await res.json());
      } catch (e) {}
      setTimeout(pollState, 160);
    }

    function refreshImage() {
      bev.src = `/api/bev.jpg?t=${Date.now()}`;
      setTimeout(refreshImage, 120);
    }

    bev.onload = updateDots;
    pollState();
    refreshImage();
  </script>
</body>
</html>
"""


class WebParkingConsole:
    PORT_RETRY_COUNT = 20

    def __init__(self, planner, host="0.0.0.0", port=8877, open_browser=True):
        self.planner = planner
        self.host = host
        self.port = int(port)
        self.open_browser = bool(open_browser)
        self.mode = "control"
        self.continuous = bool(planner.sim_continuous_replan)
        self.keys = set()
        self.speed_limit_ratio = 1.0
        self.steer_limit_ratio = 1.0
        self.latest_bev = None
        self.latest_jpeg = None
        self.paused_for_target = True
        self.last_message = "Select a target slot to begin."
        self.lock = threading.Lock()
        self.server = None
        self.thread = None

    def start(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _send_json(self, data, status=200):
                raw = json.dumps(data).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8"))

            def do_GET(self):
                path = urlparse(self.path).path
                if path == "/":
                    raw = WEB_UI_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if path == "/api/state":
                    self._send_json(owner.state_payload())
                    return
                if path == "/api/bev.jpg":
                    jpg = owner.get_jpeg()
                    if jpg is None:
                        self.send_response(204)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return
                self.send_error(404)

            def do_POST(self):
                path = urlparse(self.path).path
                try:
                    payload = self._read_json()
                    if path == "/api/mode":
                        self._send_json(owner.set_mode(payload.get("mode", "control")))
                    elif path == "/api/continuous":
                        self._send_json(owner.set_continuous(bool(payload.get("continuous", True))))
                    elif path == "/api/target":
                        self._send_json(owner.set_target_from_points(payload.get("points", [])))
                    elif path == "/api/reset_target":
                        self._send_json(owner.reset_target())
                    elif path == "/api/keys":
                        self._send_json(owner.set_keys(payload.get("keys", [])))
                    elif path == "/api/limits":
                        self._send_json(owner.set_limits(payload))
                    else:
                        self.send_error(404)
                except Exception as exc:
                    self._send_json({"ok": False, "message": str(exc)}, status=500)

        last_exc = None
        for candidate_port in range(self.port, self.port + self.PORT_RETRY_COUNT):
            try:
                self.server = ThreadingHTTPServer((self.host, candidate_port), Handler)
                self.port = candidate_port
                break
            except OSError as exc:
                last_exc = exc
        if self.server is None:
            raise RuntimeError(
                f"Failed to start web parking console on ports "
                f"{self.port}-{self.port + self.PORT_RETRY_COUNT - 1}: {last_exc}"
            )
        self.thread = threading.Thread(target=self.server.serve_forever, name="web_parking_console", daemon=True)
        self.thread.start()
        open_host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        url = f"http://{open_host}:{self.port}/"
        rospy.loginfo(
            "Web parking console is running at %s (bind=%s:%d)",
            url,
            self.host,
            self.port,
        )
        if self.open_browser:
            threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
        return url

    def shutdown(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()

    def update_bev(self, image_bgr):
        if image_bgr is None:
            return
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if not ok:
            return
        with self.lock:
            self.latest_bev = image_bgr.copy()
            self.latest_jpeg = buf.tobytes()

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def state_payload(self):
        speed = 0.0
        steer_deg = 0.0
        if self.planner.dest_point is not None and self.planner.sim_bridge is not None:
            _, _, _, speed, steer_wheel_deg = self.planner.sim_bridge.pose()
            steer_deg = steer_wheel_deg / self.planner.sim_bridge.params.steer_ratio
        with self.lock:
            mode = self.mode
            continuous = self.continuous
            paused = self.paused_for_target
            message = self.last_message
            speed_limit_ratio = self.speed_limit_ratio
            steer_limit_ratio = self.steer_limit_ratio
        return {
            "ok": True,
            "mode": mode,
            "mode_label": {
                "human": "Human",
                "direct": "Pure Inference",
                "control": "Closed-Loop Control",
            }.get(mode, mode),
            "continuous": continuous,
            "paused": paused,
            "target_ready": self.planner.dest_point is not None,
            "speed": speed,
            "steer_deg": steer_deg,
            "phys_max_speed": self.planner._web_human_max_speed,
            "phys_max_steer": self.planner._web_human_max_steer,
            "speed_limit_ratio": speed_limit_ratio,
            "steer_limit_ratio": steer_limit_ratio,
            "message": message,
        }

    def set_mode(self, mode):
        if mode not in ("human", "direct", "control"):
            raise ValueError("mode must be human, direct, or control")
        with self.lock:
            self.mode = mode
            if mode != "human":
                self.keys = set()
            self.last_message = f"Mode switched to {mode}."
        self.planner._reset_direct_eval_action()
        if self.planner.sim_bridge is not None:
            self.planner.sim_bridge.set_drive_mode(mode)
            if mode in ("human", "direct"):
                self.planner.sim_bridge.stop(clear_history=False)
        return self.state_payload()

    def set_continuous(self, continuous):
        with self.lock:
            self.continuous = bool(continuous)
            self.last_message = "Continuous control enabled." if continuous else "Sequential control enabled."
        self.planner.sim_continuous_replan = bool(continuous)
        return self.state_payload()

    def set_target_from_points(self, points):
        if len(points) < 2:
            raise ValueError("target selection needs two points")
        self.planner.set_web_target(points[0], points[1])
        with self.lock:
            self.paused_for_target = self.planner.dest_point is None
            self.last_message = "Target slot selected. Parking may start." if self.planner.dest_point is not None else "Target rejected; waiting for localization."
        return self.state_payload()

    def reset_target(self):
        self.planner.clear_web_target()
        with self.lock:
            self.paused_for_target = True
            self.keys = set()
            self.last_message = "Target cleared. Select a new slot on the BEV image."
        return self.state_payload()

    def set_keys(self, keys):
        allowed = {"w", "a", "s", "d"}
        with self.lock:
            mode = self.mode
            self.keys = (
                {str(k).lower() for k in keys if str(k).lower() in allowed}
                if mode == "human"
                else set()
            )
        if mode == "human":
            self.planner._apply_web_human_control()
        return self.state_payload()

    def set_limits(self, payload):
        speed_ratio = float(payload.get("speed_ratio", self.speed_limit_ratio))
        steer_ratio = float(payload.get("steer_ratio", self.steer_limit_ratio))
        with self.lock:
            self.speed_limit_ratio = float(np.clip(speed_ratio, 0.0, 1.0))
            self.steer_limit_ratio = float(np.clip(steer_ratio, 0.0, 1.0))
            self.last_message = (
                "Human limits updated: "
                f"Spe Lim={self.speed_limit_ratio:.2f}, Ste Lim={self.steer_limit_ratio:.2f}."
            )
        return self.state_payload()

    def get_keys(self):
        with self.lock:
            return set(self.keys)

    def get_limits(self):
        with self.lock:
            return self.speed_limit_ratio, self.steer_limit_ratio

    def current_mode(self):
        with self.lock:
            return self.mode

    def is_target_paused(self):
        with self.lock:
            return self.paused_for_target

    def mark_running(self):
        with self.lock:
            self.paused_for_target = False




class PlannerNode:
    def __init__(
        self,
        agent_config: AgentConfig,
        env_config: EnvConfig,
        e2e_model_path,
        use_dropout=False,
        run_mode="vehicle",
        sim_bridge=None,
        sim_camera_topics=None,
        sim_continuous_replan=True,
        vehicle_trajectory_period=1.0,
        web_ui=False,
        web_host="0.0.0.0",
        web_port=8877,
        web_open_browser=True,
    ):
        np.random.seed(agent_config.seed)
        torch.manual_seed(agent_config.seed)

        self.e2e_model_path = e2e_model_path
        self.use_dropout = use_dropout
        self.run_mode = run_mode
        self.sim_bridge = sim_bridge
        self.sim_continuous_replan = sim_continuous_replan
        self.web_ui = bool(web_ui)
        self.web_console = None
        self._sim_trajectory_published = False
        self._last_sim_trajectory_publish_time = rospy.Time(0)
        self._sim_trajectory_republish_period = rospy.Duration(1.0)
        self._vehicle_trajectory_published = False
        self._last_vehicle_trajectory_publish_time = rospy.Time(0)
        self._vehicle_trajectory_republish_period = rospy.Duration(float(vehicle_trajectory_period))
        self._active_sim_segment = False
        self._active_segment_start_time = rospy.Time(0)
        self._active_segment_timeout = rospy.Duration(8.0)
        self._active_segment_goal_world = None
        self._active_segment_goal_yaw = None
        self._segment_goal_distance_thresh = 0.35
        self._segment_goal_yaw_thresh = math.radians(25.0)
        self._planned_trajectory_ego = None
        self._planned_trajectory_world = None
        self._planned_reference_pose = None
        self._reference_ipm = None
        self._latest_image_counts_log_time = rospy.Time.now()

        self.agent_config = agent_config
        self.env_config = env_config
        self._direct_eval_action_active = False
        self._direct_eval_action_end_time = rospy.Time(0)
        self._direct_eval_action_duration = rospy.Duration(
            float(self.env_config.action.num_step) * float(self.env_config.action.step_length)
        )

        self.ros_interface = ROSInterface(
            run_mode=run_mode,
            sim_bridge=sim_bridge,
            camera_topics=sim_camera_topics,
        )

        self.camera_info_obj = CameraInfoParser(os.path.join(self.agent_config.project_dir, "src", "inference"), "camera_para_four.json")
        self.parking_agent = self.get_parking_agent() # TODO

        self.old_obs = {
                # "target": None,
                "target_gt": None,
                "img_e2e": None,
                "intrinsics": None,
                "extrinsics": None
        }



        self.ego_planning_agent = EgoPlanningTask(action_cfg=self.env_config.action,
                                                  vehicle_cfg=self.env_config.simulator.vehicle)

        self.dest_point = None

        self.data_interface_obj = DataInterface(agent_cfg=agent_config)

        self.interaction_obj = InteractionManager(vehicle_cfg=agent_config.vehicle, bev_cfg=agent_config.bev, data_interface_obj=self.data_interface_obj)

        self.target_interface = PointExtractor(bev_cfg=self.agent_config.bev, set_mode="odom")

        self.heatmap_utils = HeatmapUtils(bev_cfg=self.agent_config.bev)

        hitl_human_cfg = HitlTrainConfig().agent.hitl
        self._web_human_max_speed = float(hitl_human_cfg.human_speed_value)
        self._web_human_max_steer = float(hitl_human_cfg.human_steer_value)

        if self.web_ui:
            self.web_console = WebParkingConsole(
                self,
                host=web_host,
                port=web_port,
                open_browser=web_open_browser,
            )
            self.web_console.start()


        self.LUT_BLUE = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            self.LUT_BLUE[i, :, :] = [255, i, i]  # BGR 格式
        self.LUT_GREEN = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            self.LUT_GREEN[i, :, :] = [i, 255, i]  # BGR 格式
        self.LUT_RED = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            self.LUT_RED[i, :, :] = [i, i, 255]  # BGR 格式

    def get_parking_agent(self):

        rl_agent = SACAgent(self.agent_config, use_dropout=self.use_dropout)


        rl_agent.load(self.e2e_model_path)
        parking_agent = ParkingAgent(rl_agent)
        return parking_agent

    def get_targt_repr(self, ego_pos, dest_pos):
        """
        ego_pos: [x, y, heading],
        dest_pos: [x, y, heading]
        """
        rel_distance = math.sqrt((dest_pos[0] - ego_pos[0]) ** 2 + (dest_pos[1] - ego_pos[1]) ** 2)
        rel_angle = math.atan2(dest_pos[1] - ego_pos[1], dest_pos[0] - ego_pos[0]) - ego_pos[2]
        rel_dest_heading = dest_pos[2] - ego_pos[2]
        tgt_repr = np.array([rel_distance, math.cos(rel_angle), math.sin(rel_angle), \
                             math.cos(rel_dest_heading), math.sin(rel_dest_heading)])
        return tgt_repr

    def _parser_predict_occ_image(self, pred_occ_2d):
        predict_bev_image = None
        if pred_occ_2d is not None:
            predict_bev_image = torch.argmax(pred_occ_2d[0:1], dim=1).cpu().numpy().squeeze() * 255
            predict_bev_image = predict_bev_image.astype(np.uint8)
            predict_bev_image = cv2.cvtColor(predict_bev_image, cv2.COLOR_GRAY2BGR)
        return predict_bev_image

    def get_ego_image(self, bev_cfg: BEVConfig, vehicle_cfg: VehicleConfig):

        image_height, image_width = bev_cfg.bev_image_size, bev_cfg.bev_image_size  # 图像的高度和宽度
        L, W = int(vehicle_cfg.length / bev_cfg.bev_resolution), int(vehicle_cfg.width / bev_cfg.bev_resolution)  # 矩形沿X轴和Y轴的长度


        image = np.ones((image_height, image_width, 3), dtype=np.uint8) * 255
        top_left_x = (image_width - L) // 2 + int(vehicle_cfg.rear_hang / bev_cfg.bev_resolution)
        top_left_y = (image_height - W) // 2
        bottom_right_x = top_left_x + L
        bottom_right_y = top_left_y + W
        cv2.rectangle(image, (top_left_x, top_left_y), (bottom_right_x, bottom_right_y), (0, 0, 0), -1)

        return image

    def set_web_target(self, p1, p2=None):
        ego_pos_2d = self.ros_interface.get_ego_pos_2d()
        if ego_pos_2d is None:
            rospy.logwarn("Web target ignored: /localization is not ready.")
            return
        x1, y1 = float(p1[0]), float(p1[1])
        if p2 is None:
            yaw_img = 0.0
            clicks = [(int(round(x1)), int(round(y1)))]
        else:
            x2, y2 = float(p2[0]), float(p2[1])
            yaw_img = math.atan2(y2 - y1, x2 - x1)
            clicks = [(int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))]
        self.target_interface.world_ego_pose = list(ego_pos_2d)
        self.target_interface.clicks = clicks
        self.target_interface.point = (int(round(x1)), int(round(y1)))
        self.target_interface.point_info = (int(round(x1)), int(round(y1)), float(yaw_img))
        self.target_interface.img_dist = [int(round(x1)), int(round(y1)), float(yaw_img)]
        self.target_interface.image_to_ego()
        self.target_interface.ego_to_world()
        self.dest_point = self.target_interface.get_target_world_coor()
        self._active_sim_segment = False
        self._sim_trajectory_published = False
        self._vehicle_trajectory_published = False
        self._reset_direct_eval_action()
        if self.web_console is not None:
            self.web_console.mark_running()
        if self.run_mode == "vehicle":
            self.ros_interface.start_pub.publish(Bool(data=True))
            rospy.loginfo("Vehicle mode: published latched /e2e_parking/start after web target selection.")
        rospy.loginfo("Web target selected: %s", self.dest_point)

    def clear_web_target(self):
        self.dest_point = None
        self._active_sim_segment = False
        self._active_segment_goal_world = None
        self._active_segment_goal_yaw = None
        self._sim_trajectory_published = False
        self._vehicle_trajectory_published = False
        self._planned_trajectory_ego = None
        self._planned_trajectory_world = None
        self._planned_reference_pose = None
        self._reference_ipm = None
        self.target_interface.clicks = []
        self.target_interface.point = None
        self.target_interface.point_info = None
        self.target_interface.world_dist = None
        self.target_interface.ego_dist = None
        self.target_interface.img_dist = None
        self._reset_direct_eval_action()
        if self.sim_bridge is not None:
            self.sim_bridge.stop(clear_history=True)
        rospy.loginfo("Web target cleared; autonomous execution paused until a new target is selected.")

    def _apply_web_human_control(self):
        if self.web_console is None or self.sim_bridge is None:
            return
        keys = self.web_console.get_keys()
        speed_ratio, steer_ratio = self.web_console.get_limits()
        max_speed = self._web_human_max_speed * speed_ratio
        max_steer = self._web_human_max_steer * steer_ratio
        speed = 0.0
        steer = 0.0
        if "w" in keys and "s" not in keys:
            speed = max_speed
        elif "s" in keys and "w" not in keys:
            speed = -max_speed
        if "a" in keys and "d" not in keys:
            steer = -max_steer
        elif "d" in keys and "a" not in keys:
            steer = max_steer
        self.sim_bridge.set_drive_mode("human")
        self.sim_bridge.set_direct_action(steer, speed)

    def _reset_direct_eval_action(self):
        self._direct_eval_action_active = False
        self._direct_eval_action_end_time = rospy.Time(0)
        self._planned_trajectory_ego = None
        self._planned_trajectory_world = None
        self._planned_reference_pose = None
        self._reference_ipm = None

    def _direct_eval_action_waiting(self):
        if not self._direct_eval_action_active:
            return False
        if self.sim_bridge is not None and self.sim_bridge.direct_eval_running():
            return True
        self._direct_eval_action_active = False
        self._planned_trajectory_ego = None
        self._planned_trajectory_world = None
        self._planned_reference_pose = None
        self._reference_ipm = None
        return False

    def _trajectory_to_eval_world_increments(self, trajectory, ego_pos_2d):
        if trajectory is None or len(trajectory) < 2:
            return []
        num_step = int(self.env_config.action.num_step)
        samples_per_step = max(1, (len(trajectory) - 1) // max(1, num_step))
        ex, ey, eyaw = ego_pos_2d
        cos_yaw = math.cos(eyaw)
        sin_yaw = math.sin(eyaw)

        def to_world(p):
            x, y, yaw = p
            return (
                ex + x * cos_yaw - y * sin_yaw,
                ey + x * sin_yaw + y * cos_yaw,
                eyaw + yaw,
            )

        prev = (ex, ey, eyaw)
        increments = []
        for step_idx in range(1, num_step + 1):
            traj_idx = min(step_idx * samples_per_step, len(trajectory) - 1)
            cur = to_world(trajectory[traj_idx])
            increments.append((
                cur[0] - prev[0],
                cur[1] - prev[1],
                self._angle_diff(cur[2], prev[2]),
            ))
            prev = cur
        return increments

    def _start_direct_eval_action(self, action, trajectory, ego_pos_2d, reference_ipm):
        if self.sim_bridge is None:
            return
        if abs(float(action[1])) < 1e-4:
            self._reset_direct_eval_action()
            self.sim_bridge.set_drive_mode("direct")
            self.sim_bridge.set_direct_action(float(action[0]), 0.0)
            return
        world_increments = self._trajectory_to_eval_world_increments(trajectory, ego_pos_2d)
        self.sim_bridge.start_direct_eval_action(
            float(action[0]),
            float(action[1]),
            world_increments,
            step_dt=float(self.env_config.action.step_length),
        )
        self._record_sim_planned_trajectory(trajectory, ego_pos_2d, reference_ipm=reference_ipm)
        self._direct_eval_action_active = True
        self._direct_eval_action_end_time = rospy.Time.now() + self._direct_eval_action_duration
        rospy.loginfo_throttle(
            2.0,
            "Pure inference simulation: executing one evaluate-style action for %.3f s.",
            self._direct_eval_action_duration.to_sec(),
        )

    def _world_to_reference_ego(self, point, ref_pose):
        x, y, yaw = point
        rx, ry, ryaw = ref_pose
        dx = x - rx
        dy = y - ry
        c = math.cos(-ryaw)
        s = math.sin(-ryaw)
        ex = dx * c - dy * s
        ey = dx * s + dy * c
        return ex, ey, yaw - ryaw

    def _ego_to_ipm_pixel(self, x_ego, y_ego):
        size = self.agent_config.bev.bev_image_size
        res = self.agent_config.bev.bev_resolution
        return int(round(size / 2 + x_ego / res)), int(round(size / 2 + y_ego / res))

    def _draw_polyline_ego(self, image, trajectory_ego, color, thickness=2, start_color=None):
        if not trajectory_ego or len(trajectory_ego) < 2:
            return
        pts = []
        h, w = image.shape[:2]
        for x, y, _ in trajectory_ego:
            px, py = self._ego_to_ipm_pixel(x, y)
            if -100 <= px < w + 100 and -100 <= py < h + 100:
                pts.append((px, py))
        if len(pts) >= 2:
            cv2.polylines(image, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)
            if start_color is not None:
                cv2.circle(image, pts[0], 4, start_color, -1, cv2.LINE_AA)

    def _draw_trajectory_start_ego(self, image, trajectory_ego, color=(255, 0, 0), radius=4):
        if not trajectory_ego:
            return
        x, y, _ = trajectory_ego[0]
        px, py = self._ego_to_ipm_pixel(x, y)
        h, w = image.shape[:2]
        if -100 <= px < w + 100 and -100 <= py < h + 100:
            cv2.circle(image, (px, py), radius, color, -1, cv2.LINE_AA)

    @staticmethod
    def _angle_diff(a, b):
        return math.atan2(math.sin(a - b), math.cos(a - b))

    @staticmethod
    def _trajectory_length(trajectory):
        if trajectory is None or len(trajectory) < 2:
            return 0.0
        total = 0.0
        for p0, p1 in zip(trajectory[:-1], trajectory[1:]):
            total += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        return total

    def _record_sim_planned_trajectory(self, trajectory, ego_pos_2d, reference_ipm=None):
        world_trajectory = self.ros_interface.transform_to_world(trajectory, ego_pos_2d)
        self._planned_trajectory_ego = list(trajectory)
        self._planned_reference_pose = tuple(ego_pos_2d)
        self._planned_trajectory_world = world_trajectory
        if reference_ipm is not None:
            self._reference_ipm = reference_ipm.copy()
        return world_trajectory

    def _begin_sim_segment(self, trajectory, ego_pos_2d, reference_ipm=None):
        world_trajectory = self._record_sim_planned_trajectory(
            trajectory, ego_pos_2d, reference_ipm=reference_ipm
        )
        goal_x, goal_y, goal_yaw = world_trajectory[-1]
        path_length = self._trajectory_length(trajectory)
        self._active_sim_segment = True
        self._active_segment_start_time = rospy.Time.now()
        self._active_segment_timeout = rospy.Duration(max(5.0, path_length / 0.35 + 3.0))
        self._active_segment_goal_world = (goal_x, goal_y)
        self._active_segment_goal_yaw = goal_yaw
        rospy.loginfo(
            "SIM segment started: length=%.2f m timeout=%.1f s goal=(%.2f, %.2f, %.1f deg)",
            path_length,
            self._active_segment_timeout.to_sec(),
            goal_x,
            goal_y,
            math.degrees(goal_yaw),
        )

    def _complete_sim_segment(self, reason):
        self._active_sim_segment = False
        self._active_segment_goal_world = None
        self._active_segment_goal_yaw = None
        self._sim_trajectory_published = False
        rospy.loginfo("SIM segment completed: %s. Next policy action will be inferred.", reason)

    def _handle_active_sim_segment(self, ego_pos_2d):
        if not self._active_sim_segment:
            return True
        if self._active_segment_goal_world is None:
            self._complete_sim_segment("missing goal")
            return True

        goal_x, goal_y = self._active_segment_goal_world
        dist = math.hypot(goal_x - ego_pos_2d[0], goal_y - ego_pos_2d[1])
        yaw_err = abs(self._angle_diff(self._active_segment_goal_yaw, ego_pos_2d[2]))
        elapsed = rospy.Time.now() - self._active_segment_start_time

        if dist <= self._segment_goal_distance_thresh and yaw_err <= self._segment_goal_yaw_thresh:
            self._complete_sim_segment(
                "goal reached, dist=%.2f m yaw_err=%.1f deg"
                % (dist, math.degrees(yaw_err))
            )
            return True

        if elapsed >= self._active_segment_timeout:
            self._complete_sim_segment(
                "timeout, dist=%.2f m yaw_err=%.1f deg"
                % (dist, math.degrees(yaw_err))
            )
            return True

        rospy.loginfo_throttle(
            2.0,
            "SIM segment executing: dist_to_segment_goal=%.2f m yaw_err=%.1f deg elapsed=%.1f/%.1f s",
            dist,
            math.degrees(yaw_err),
            elapsed.to_sec(),
            self._active_segment_timeout.to_sec(),
        )
        return False

    def _show_sim_ipm_comparison(self, current_ipm=None):
        if self.run_mode != "sim" or self._planned_reference_pose is None:
            return
        if current_ipm is None and self._reference_ipm is None:
            return
        canvas = current_ipm.copy() if current_ipm is not None else self._reference_ipm.copy()
        ref_pose = self.ros_interface.get_ego_pos_2d() if current_ipm is not None else self._planned_reference_pose
        if ref_pose is None:
            return
        if current_ipm is not None and self._planned_trajectory_world is not None:
            planned_ego = [
                self._world_to_reference_ego(p, ref_pose)
                for p in self._planned_trajectory_world
            ]
        else:
            planned_ego = self._planned_trajectory_ego
        self._draw_polyline_ego(canvas, planned_ego, (0, 0, 255), 2, start_color=(255, 0, 0))

        actual_world = self.sim_bridge.trajectory_history() if self.sim_bridge is not None else []
        actual_ego = [
            self._world_to_reference_ego(p, ref_pose)
            for p in actual_world
        ]
        self._draw_polyline_ego(canvas, actual_ego, (255, 80, 0), 2)
        cv2.putText(canvas, "planned", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(canvas, "actual", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 80, 0), 2)
        cv2.imshow("SIM IPM planned_vs_actual", canvas)
        cv2.waitKey(1)

    def run(self):
        while not rospy.is_shutdown():

            if not self.ros_interface.images_ready():
                if self.run_mode == "sim":
                    self.ros_interface.maybe_resubscribe_sim_cameras()
                    rospy.loginfo_throttle(
                        5.0,
                        "等待仿真相机首帧: subscribed=%s missing=%s available_cam_topics=%s",
                        self.ros_interface.image_topics,
                        self.ros_interface.missing_images(),
                        self.ros_interface.sim_image_topic_snapshot(),
                    )
                else:
                    rospy.loginfo_throttle(
                        5.0,
                        "等待四路图像时间同步: mode=%s",
                        self.run_mode,
                    )
                rospy.sleep(0.02)
                continue

            web_mode = self.web_console.current_mode() if self.web_ui else "control"
            if (
                self.run_mode == "sim"
                and self.web_ui
                and web_mode == "direct"
                and self.dest_point is not None
                and self._direct_eval_action_waiting()
            ):
                if self.sim_bridge is not None:
                    self.sim_bridge.set_drive_mode("direct")
                rospy.sleep(0.02)
                continue

            process_camera = process_images(self.camera_info_obj, self.ros_interface.get_pil_image(), self.env_config.simulator.camera_list)
            ego_pos_2d = self.ros_interface.get_ego_pos_2d()
            if ego_pos_2d is None:
                rospy.loginfo_throttle(5.0, "等待 /localization 里程计反馈...")
                rospy.sleep(0.02)
                continue

            if (
                self.run_mode == "sim"
                and (not self.web_ui or self.web_console.current_mode() == "control")
                and not self.sim_continuous_replan
                and self.dest_point is not None
                and self._active_sim_segment
            ):
                if not self._handle_active_sim_segment(ego_pos_2d):
                    if not self.web_ui:
                        self._show_sim_ipm_comparison()
                        cv2.waitKey(1)
                    rospy.sleep(0.02)
                    continue
                rospy.sleep(0.02)
                continue

            if self.dest_point is not None:
                target_heatmap = self.heatmap_utils.get_circle_target_heatmap(
                    self.dest_point, ego_pos_2d, image_size=self.agent_config.bev.bev_image_size, z_direction="down"
                )
                target_input_heatmap_cv = np.uint8(255 * target_heatmap)
                if not self.web_ui:
                    cv2.imshow("target_input_heatmap", target_input_heatmap_cv)
                    cv2.waitKey(1)

            else:
                target_heatmap = np.ones((self.agent_config.bev.bev_image_size,
                                                self.agent_config.bev.bev_image_size), dtype=np.float32) * 255
            target_input_heatmap_pil = PILImage.fromarray(target_heatmap)
            target_input_torch_image = torchvision.transforms.ToTensor()(target_input_heatmap_pil)


            # 与 e2e forward、训练管线一致：actor 路径使用键名 target_disturb（不可用 target_input_torch_image）
            obs = {
                "img_e2e": process_camera["images"].unsqueeze(0),
                "intrinsics": process_camera["intrinsics"].unsqueeze(0),
                "extrinsics": process_camera["extrinsics"].unsqueeze(0),
                "target_disturb": target_input_torch_image.unsqueeze(0) if target_input_torch_image is not None else None,
            }

            use_mean_action = (
                bool(self.agent_config.action.use_experience_mean_action)
                if self.run_mode == "sim" and self.web_ui and web_mode == "direct"
                else False
            )
            action, log_prob, action_source, perception_info = self.parking_agent.get_parking_action(
                obs,
                use_rs=False,
                use_mean_action=use_mean_action,
            )

            target_ready = self.dest_point is not None
            action_for_visualization = action if target_ready else np.zeros_like(action)
            if target_ready:
                print("action: ", action)


            self.interaction_obj.interaction(perception_info, action_for_visualization)


            predict_occ_image = self.data_interface_obj.get_vis_predict_occ_image()
            predict_psd_image = self.data_interface_obj.get_vis_predict_psd_image()

            # cv2.imshow('predict_occ_image', predict_occ_image)
            # cv2.waitKey(1)
            # cv2.imshow('predict_psd_image', predict_psd_image)
            # cv2.waitKey(1)

            green_mapped_psd_image = cv2.LUT(predict_psd_image, self.LUT_GREEN)
            merged_image = cv2.addWeighted(predict_occ_image, 0.5, green_mapped_psd_image, 0.5, 0)
            ego_image = self.get_ego_image(bev_cfg=self.agent_config.bev, vehicle_cfg=self.agent_config.vehicle)

            merged_image = cv2.addWeighted(ego_image, 0.5, merged_image, 0.5, 0)


            if self.dest_point is None:
                if self.web_ui:
                    self.web_console.update_bev(merged_image)
                    if self.sim_bridge is not None:
                        self.sim_bridge.set_drive_mode("idle")
                        self.sim_bridge.stop(clear_history=False)
                    rospy.sleep(0.005)
                    continue
                else:
                    if self.target_interface.update(merged_image, window_name="target_selection"):
                        self.dest_point = self.target_interface.get_target_world_coor()
                        if self.dest_point is not None:
                            rospy.loginfo("目标车位已选择: %s", self.dest_point)
                    cv2.imshow('Merged Image', merged_image)
                    cv2.waitKey(1)
                rospy.sleep(0.005)
                continue

            if PUB_BEV_GT:
                bev_gt = self.ros_interface.get_bev_gt()
                if bev_gt is not None:
                    cv2.imshow('bev_gt', bev_gt)
                    cv2.waitKey(1)

            if self.dest_point is not None:
                trajectory = self.ego_planning_agent.get_trajectory(action)

                # print("trajectory: ", trajectory)
                # print("ego_pos_2d: ", ego_pos_2d)

                if self.web_ui and self.run_mode == "sim" and web_mode == "human":
                    self._apply_web_human_control()
                    self._record_sim_planned_trajectory(trajectory, ego_pos_2d, reference_ipm=merged_image)
                elif self.web_ui and self.run_mode == "sim" and web_mode == "direct":
                    self._start_direct_eval_action(action, trajectory, ego_pos_2d, reference_ipm=merged_image)
                else:
                    if self.run_mode == "sim" and self.sim_bridge is not None:
                        self.sim_bridge.set_drive_mode("control")

                    should_publish = True
                    if self.run_mode == "sim":
                        if self.sim_continuous_replan:
                            elapsed = rospy.Time.now() - self._last_sim_trajectory_publish_time
                            should_publish = (
                                not self._sim_trajectory_published
                                or elapsed >= self._sim_trajectory_republish_period
                            )
                        else:
                            should_publish = not self._active_sim_segment
                    elif self.run_mode == "vehicle":
                        elapsed = rospy.Time.now() - self._last_vehicle_trajectory_publish_time
                        should_publish = (
                            not self._vehicle_trajectory_published
                            or elapsed >= self._vehicle_trajectory_republish_period
                        )

                    if should_publish:
                        self.ros_interface.publish_trajectory(
                            trajectory,
                            ego_pos_2d,
                            publish_vehicle_start=(
                                self.run_mode == "vehicle"
                                and not self._vehicle_trajectory_published
                            ),
                        )
                        if self.run_mode == "sim":
                            self._sim_trajectory_published = True
                            self._last_sim_trajectory_publish_time = rospy.Time.now()
                            if self.sim_continuous_replan:
                                self._record_sim_planned_trajectory(
                                    trajectory, ego_pos_2d, reference_ipm=merged_image
                                )
                                rospy.loginfo_throttle(
                                    3.0,
                                    "SIM continuous replan: refreshed start -> trajectory; next refresh in %.1f s.",
                                    self._sim_trajectory_republish_period.to_sec(),
                                )
                            else:
                                self._begin_sim_segment(
                                    trajectory, ego_pos_2d, reference_ipm=merged_image
                                )
                                rospy.loginfo("SIM sequential mode: one policy action trajectory published; waiting for execution completion.")
                        elif self.run_mode == "vehicle":
                            self._planned_trajectory_ego = list(trajectory)
                            self._planned_reference_pose = tuple(ego_pos_2d)
                            self._planned_trajectory_world = self.ros_interface.transform_to_world(
                                trajectory, ego_pos_2d
                            )
                            self._vehicle_trajectory_published = True
                            self._last_vehicle_trajectory_publish_time = rospy.Time.now()
                            rospy.loginfo_throttle(
                                3.0,
                                "Vehicle mode: refreshed trajectory for parking_nmpc_control; next refresh in %.2f s.",
                                self._vehicle_trajectory_republish_period.to_sec(),
                            )

                predict_target_image = self.data_interface_obj.get_vis_predict_target_image()
                # cv2.imshow('predict_target_image', predict_target_image)
                # cv2.waitKey(1)

                red_mapped_target_image = cv2.LUT(predict_target_image, self.LUT_RED)
                merged_image = cv2.addWeighted(merged_image, 0.5, red_mapped_target_image, 0.5, 0)

            if self.run_mode == "sim":
                if self.web_ui:
                    display_image = merged_image.copy()
                    if web_mode == "control":
                        self._draw_polyline_ego(
                            display_image,
                            self._planned_trajectory_ego,
                            (0, 0, 255),
                            2,
                            start_color=(255, 0, 0),
                        )
                    elif web_mode in ("human", "direct"):
                        self._draw_trajectory_start_ego(display_image, self._planned_trajectory_ego)
                    self.web_console.update_bev(display_image)
                else:
                    self._show_sim_ipm_comparison(current_ipm=merged_image)
            elif self.web_ui:
                display_image = merged_image.copy()
                self._draw_polyline_ego(
                    display_image,
                    self._planned_trajectory_ego,
                    (0, 0, 255),
                    2,
                    start_color=(255, 0, 0),
                )
                self.web_console.update_bev(display_image)

            if not self.web_ui:
                cv2.imshow('Merged Image', merged_image)
                cv2.waitKey(1)


            # bev_predict = self._parser_predict_occ_image(occ_head)
            # if bev_predict is not None:
            #     cv2.imshow('bev_predict', bev_predict)
            #     cv2.waitKey(1)

            # OpenCV + 推理主循环会占满 GIL，后台 rospy.spin 难以及时完成与 rostopic echo 的 TCP 握手；
            # 每圈让出一点时间，话题才能在 rostopic list / echo 上正常出现且 get_num_connections>0。
            rospy.sleep(0.005)

def _parse_args():
    parser = argparse.ArgumentParser(
        description="HOPE SAC odom inference for real vehicle or control.cc closed-loop simulation."
    )
    parser.add_argument(
        "--run_mode",
        choices=("vehicle", "sim"),
        default="vehicle",
        help="vehicle keeps the original real-car topics; sim enables local feedback simulation for parking_control.",
    )
    parser.add_argument(
        "--sim_feedback_rate",
        type=float,
        default=50.0,
        help="Effective feedback/action update rate in sim mode. 50 Hz matches the existing closed-loop sim and common CAN feedback rates.",
    )
    parser.add_argument(
        "--sim_camera_topics",
        type=str,
        default=",".join(SIM_CAMERA_TOPICS),
        help="Comma-separated image topics used only in sim mode, ordered front,back,left,right.",
    )
    parser.add_argument(
        "--sim_continuous_replan",
        dest="sim_continuous_replan",
        action="store_true",
        help="In sim mode, continuously infer actions and refresh start -> trajectory at 1 Hz. This is the default.",
    )
    parser.add_argument(
        "--no_sim_continuous_replan",
        dest="sim_continuous_replan",
        action="store_false",
        help="In sim mode, wait until the current action trajectory finishes before inferring and publishing the next one.",
    )
    parser.add_argument(
        "--web_ui",
        action="store_true",
        help="Use the browser-based simulation test console instead of OpenCV target interaction.",
    )
    parser.add_argument(
        "--vehicle_trajectory_period",
        type=float,
        default=1.0,
        help="Trajectory refresh period in vehicle mode. The first trajectory is preceded by /e2e_parking/start.",
    )
    parser.add_argument(
        "--trajectory_num_step",
        type=int,
        default=None,
        help="Override EnvConfig.action.num_step. 10 gives 201 points/0.5 s; 20 gives 401 points/1.0 s.",
    )
    parser.add_argument(
        "--web_host",
        type=str,
        default="0.0.0.0",
        help="Bind host for --web_ui. Use 0.0.0.0 for remote access or 127.0.0.1 for local-only.",
    )
    parser.add_argument(
        "--web_port",
        type=int,
        default=8877,
        help="Local HTTP port for --web_ui.",
    )
    parser.add_argument(
        "--no_open_browser",
        action="store_true",
        help="Start --web_ui without opening the browser automatically.",
    )
    parser.set_defaults(sim_continuous_replan=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    rospy.init_node("inference_HOPE_sac_odom", anonymous=False)
    rospy.loginfo("ROS_MASTER_URI=%s", os.environ.get("ROS_MASTER_URI", ""))
    rospy.loginfo(
        "命名空间: get_name=%s get_namespace=%s ROS_NAMESPACE=%r | "
        "以'/'开头的话题为全局名，不随节点 ns 前缀；轨迹见后续 resolve_name 日志。",
        rospy.get_name(),
        rospy.get_namespace(),
        os.environ.get("ROS_NAMESPACE", ""),
    )
    _start_rospy_spin_background()
    rospy.sleep(0.1)

    use_dropout = False
    agent_cfg = AgentConfig()
    env_cfg = EnvConfig()
    if args.trajectory_num_step is not None:
        env_cfg.action.num_step = max(1, int(args.trajectory_num_step))
    rospy.loginfo(
        "Trajectory rollout: num_step=%d step_length=%.3f s points=%d duration=%.3f s",
        env_cfg.action.num_step,
        env_cfg.action.step_length,
        1 + int(env_cfg.action.num_step) * 20,
        float(env_cfg.action.num_step) * float(env_cfg.action.step_length),
    )

    sim_bridge = None
    sim_camera_topics = tuple(
        item.strip() for item in args.sim_camera_topics.split(",") if item.strip()
    )
    if args.run_mode == "sim":
        if len(sim_camera_topics) != 4:
            raise ValueError("--sim_camera_topics must contain exactly 4 topics: front,back,left,right")
        sim_bridge = SimVehicleBridge(SimVehicleParams(rate_hz=args.sim_feedback_rate))
        rospy.loginfo(
            "SIM mode uses camera topics %s. Real-car mode remains unchanged when --run_mode vehicle.",
            str(sim_camera_topics),
        )
        rospy.loginfo(
            "SIM trajectory policy: %s",
            "continuous replan, 1 Hz start -> trajectory refresh"
            if args.sim_continuous_replan
            else "sequential, wait for current trajectory completion",
        )
        if args.web_ui:
            display_host = "127.0.0.1" if args.web_host in ("0.0.0.0", "::") else args.web_host
            rospy.loginfo(
                "Web UI enabled: target selection and mode switching will request http://%s:%d/ (bind=%s). "
                "The final URL is printed after the web server starts.",
                display_host,
                args.web_port,
                args.web_host,
            )
    else:
        rospy.loginfo("Vehicle mode: original real-car topics and behavior are unchanged.")

    planner_obj = PlannerNode(
        agent_cfg,
        env_cfg,
        E2E_MODEL_PATH,
        use_dropout=use_dropout,
        run_mode=args.run_mode,
        sim_bridge=sim_bridge,
        sim_camera_topics=sim_camera_topics,
        sim_continuous_replan=args.sim_continuous_replan,
        vehicle_trajectory_period=args.vehicle_trajectory_period,
        web_ui=args.web_ui,
        web_host=args.web_host,
        web_port=args.web_port,
        web_open_browser=not args.no_open_browser,
    )
    planner_obj.run()

#!/usr/bin/env python3
"""Drop-in sampled NMPC controller for the parking stack.

The node keeps the same ROS I/O contract as parking_control:

Inputs:
  /e2e_parking/start, /e2e_parking/finish
  /e2e_traj_pred_topic
  /localization
  /rock_can/speed_feedback, /rock_can/steer_feedback

Outputs:
  /rock_can/speed_command
  /rock_can/brake_command
  /rock_can/steer_command

It replaces the tracking principle with a low-speed sampled NMPC: candidate
speed/steer controls are rolled out through a kinematic bicycle model and scored
against the incoming trajectory, then the first control is sent to the vehicle
interface.
"""

import math
import threading
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import rospy
from cyber_msgs.msg import SpeedFeedback, SteerFeedback, brakecmd, speedcmd, steercmd
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool
from tf.transformations import euler_from_quaternion


GEAR_CMD_D = 1
GEAR_CMD_R = 2
GEAR_FB_R = 9


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def angle_norm(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q) -> float:
    return euler_from_quaternion([q.x, q.y, q.z, q.w])[2]


@dataclass
class PathPoint:
    x: float
    y: float
    yaw: float
    s: float
    kappa: float
    direction: int


class ParkingNMPCControl:
    def __init__(self) -> None:
        self.lock = threading.RLock()

        self.wheel_base = rospy.get_param("~wheel_base", 2.65)
        self.steer_ratio = rospy.get_param("~steer_ratio", 15.58)
        self.steer_cmd_sign = rospy.get_param("~steer_cmd_sign", 1.0)
        self.max_front_steer = math.radians(rospy.get_param("~max_front_steer_deg", 25.0))
        self.max_steer_wheel_deg = rospy.get_param("~max_steer_wheel_deg", 500.0)
        self.expect_speed = abs(rospy.get_param("~expect_speed", 0.35))
        self.min_track_speed = abs(rospy.get_param("~min_track_speed", 0.08))
        self.stop_distance = rospy.get_param("~stop_distance", 0.12)
        self.goal_yaw_tolerance = math.radians(rospy.get_param("~goal_yaw_tolerance_deg", 14.0))
        self.control_rate = rospy.get_param("~control_rate", 50.0)

        self.horizon = int(rospy.get_param("~nmpc_horizon", 12))
        self.dt = rospy.get_param("~nmpc_dt", 0.10)
        self.decel_limit = rospy.get_param("~decel_limit", 0.65)
        self.nearest_window = int(rospy.get_param("~nearest_window", 35))
        self.speed_candidate_count = max(2, int(rospy.get_param("~speed_candidate_count", 40)))
        self.steer_candidate_count = max(2, int(rospy.get_param("~steer_candidate_count", 40)))
        self.steer_sample_half_width = rospy.get_param("~steer_sample_half_width", 0.24)

        self.q_lat = rospy.get_param("~q_lat", 8.0)
        self.q_yaw = rospy.get_param("~q_yaw", 3.5)
        self.q_speed = rospy.get_param("~q_speed", 0.7)
        self.q_terminal = rospy.get_param("~q_terminal", 10.0)
        self.r_steer = rospy.get_param("~r_steer", 0.25)
        self.r_steer_rate = rospy.get_param("~r_steer_rate", 0.8)
        self.r_reverse_shift = rospy.get_param("~r_reverse_shift", 2.0)

        self.kp_speed = rospy.get_param("~kp_speed", 650.0)
        self.ki_speed = rospy.get_param("~ki_speed", 2.5)
        self.integral_limit = rospy.get_param("~integral_speed_max", 45.0)
        self.torque_min = rospy.get_param("~torque_min", 0.0)
        self.torque_max = rospy.get_param("~torque_max", 3000.0)
        self.stop_brake = rospy.get_param("~stop_brake_cmd", -1.0)
        self.slow_brake = rospy.get_param("~slow_brake_cmd", -2.0)
        self.emergency_brake = rospy.get_param("~emergency_brake_cmd", -4.0)
        self.brake_min = rospy.get_param("~brake_min", -4.0)
        self.brake_max = rospy.get_param("~brake_max", 0.0)
        self.require_start = rospy.get_param("~require_start", True)
        self.require_feedback = rospy.get_param("~require_feedback", True)
        self.localization_timeout = rospy.get_param("~localization_timeout", 0.5)
        self.feedback_timeout = rospy.get_param("~feedback_timeout", 0.5)

        self.active = False
        self.stopped = True
        self.path: List[PathPoint] = []
        self.nearest_idx = 0
        self.initial_pose_world: Optional[Tuple[float, float, float]] = None
        self.pose_rel: Optional[Tuple[float, float, float]] = None
        self.feedback_speed = 0.0
        self.feedback_steer_front = 0.0
        self.last_speed_cmd = 0.0
        self.last_steer_cmd = 0.0
        self.integral_speed = 0.0
        self.last_gear_cmd = GEAR_CMD_D
        self.last_odom_time = rospy.Time(0)
        self.last_speed_feedback_time = rospy.Time(0)
        self.last_steer_feedback_time = rospy.Time(0)

        self.pub_speed = rospy.Publisher("/rock_can/speed_command", speedcmd, queue_size=5)
        self.pub_brake = rospy.Publisher("/rock_can/brake_command", brakecmd, queue_size=5)
        self.pub_steer = rospy.Publisher("/rock_can/steer_command", steercmd, queue_size=5)

        rospy.Subscriber("/e2e_parking/start", Bool, self.start_cb, queue_size=5)
        rospy.Subscriber("/e2e_parking/finish", Bool, self.finish_cb, queue_size=5)
        rospy.Subscriber("/e2e_traj_pred_topic", Path, self.path_cb, queue_size=5)
        rospy.Subscriber("/localization", Odometry, self.odom_cb, queue_size=5)
        rospy.Subscriber("/rock_can/speed_feedback", SpeedFeedback, self.speed_cb, queue_size=5)
        rospy.Subscriber("/rock_can/steer_feedback", SteerFeedback, self.steer_cb, queue_size=5)

        self.timer = rospy.Timer(rospy.Duration(1.0 / self.control_rate), self.control_timer)
        rospy.loginfo(
            "parking_nmpc_control ready: same I/O as parking_control, rate=%.1f Hz, horizon=%d, dt=%.2f",
            self.control_rate,
            self.horizon,
            self.dt,
        )

    def reset(self, clear_path: bool = True) -> None:
        self.stopped = True
        self.initial_pose_world = None
        self.pose_rel = None
        self.nearest_idx = 0
        self.integral_speed = 0.0
        self.last_speed_cmd = 0.0
        self.last_steer_cmd = 0.0
        if clear_path:
            self.path = []

    def start_cb(self, msg: Bool) -> None:
        with self.lock:
            self.reset(clear_path=True)
            self.active = bool(msg.data)
        rospy.loginfo("parking_nmpc_control start=%s", msg.data)

    def finish_cb(self, _msg: Bool) -> None:
        with self.lock:
            self.active = False
            self.reset(clear_path=True)
        self.publish_stop()
        rospy.loginfo("parking_nmpc_control finish")

    def path_cb(self, msg: Path) -> None:
        if len(msg.poses) < 3:
            rospy.logwarn("parking_nmpc_control ignored short path: %d", len(msg.poses))
            return
        points = []
        total_s = 0.0
        raw = []
        for pose_stamped in msg.poses:
            p = pose_stamped.pose.position
            yaw = yaw_from_quat(pose_stamped.pose.orientation)
            raw.append((float(p.x), float(p.y), yaw))
        for i, (x, y, yaw) in enumerate(raw):
            if i > 0:
                total_s += math.hypot(x - raw[i - 1][0], y - raw[i - 1][1])
            if i == 0:
                seg_yaw = math.atan2(raw[1][1] - y, raw[1][0] - x)
            else:
                seg_yaw = math.atan2(y - raw[i - 1][1], x - raw[i - 1][0])
            direction = 1 if math.cos(angle_norm(seg_yaw - yaw)) >= 0.0 else -1
            kappa = 0.0
            if 0 < i < len(raw) - 1:
                ds = math.hypot(raw[i + 1][0] - raw[i - 1][0], raw[i + 1][1] - raw[i - 1][1])
                kappa = angle_norm(raw[i + 1][2] - raw[i - 1][2]) / max(ds, 1e-3)
                kappa = clamp(kappa, -1.0, 1.0)
            points.append(PathPoint(x=x, y=y, yaw=yaw, s=total_s, kappa=kappa, direction=direction))
        with self.lock:
            self.reset(clear_path=True)
            self.path = points
            self.stopped = bool(self.require_start and not self.active)
            if not self.require_start and not self.active:
                self.active = True
                self.stopped = False
        rospy.loginfo("parking_nmpc_control received path: %d poses, %.2f m", len(points), total_s)

    def odom_cb(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        yaw = yaw_from_quat(msg.pose.pose.orientation)
        with self.lock:
            self.last_odom_time = rospy.Time.now()
            if self.stopped or not self.path:
                return
            if self.initial_pose_world is None:
                self.initial_pose_world = (x, y, yaw)
            ix, iy, iyaw = self.initial_pose_world
            dx = x - ix
            dy = y - iy
            c = math.cos(-iyaw)
            s = math.sin(-iyaw)
            self.pose_rel = (dx * c - dy * s, dx * s + dy * c, angle_norm(yaw - iyaw))

    def speed_cb(self, msg: SpeedFeedback) -> None:
        speed = float(msg.speed_cms) / 100.0
        if int(msg.gear) == GEAR_FB_R:
            speed = -speed
        with self.lock:
            self.last_speed_feedback_time = rospy.Time.now()
            self.feedback_speed = speed

    def steer_cb(self, msg: SteerFeedback) -> None:
        with self.lock:
            self.last_steer_feedback_time = rospy.Time.now()
            self.feedback_steer_front = math.radians(float(msg.SteerAngle)) / self.steer_ratio

    def find_nearest(self, pose: Tuple[float, float, float]) -> int:
        if not self.path:
            return 0
        start = max(0, self.nearest_idx - 5)
        end = min(len(self.path), self.nearest_idx + self.nearest_window)
        best_i = self.nearest_idx
        best_d = float("inf")
        for i in range(start, end):
            p = self.path[i]
            d = (pose[0] - p.x) ** 2 + (pose[1] - p.y) ** 2
            if d < best_d:
                best_d = d
                best_i = i
        self.nearest_idx = max(self.nearest_idx, best_i)
        return self.nearest_idx

    def ref_at_s(self, s_query: float) -> PathPoint:
        if s_query <= self.path[0].s:
            return self.path[0]
        if s_query >= self.path[-1].s:
            return self.path[-1]
        lo = 0
        hi = len(self.path) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.path[mid].s < s_query:
                lo = mid
            else:
                hi = mid
        p0 = self.path[lo]
        p1 = self.path[hi]
        r = (s_query - p0.s) / max(p1.s - p0.s, 1e-6)
        yaw = p0.yaw + angle_norm(p1.yaw - p0.yaw) * r
        return PathPoint(
            x=p0.x + (p1.x - p0.x) * r,
            y=p0.y + (p1.y - p0.y) * r,
            yaw=angle_norm(yaw),
            s=s_query,
            kappa=p0.kappa + (p1.kappa - p0.kappa) * r,
            direction=p0.direction if r < 0.5 else p1.direction,
        )

    def tracking_error(self, x: float, y: float, yaw: float, ref: PathPoint) -> Tuple[float, float, float]:
        dx = x - ref.x
        dy = y - ref.y
        lat = -math.sin(ref.yaw) * dx + math.cos(ref.yaw) * dy
        lon = math.cos(ref.yaw) * dx + math.sin(ref.yaw) * dy
        yaw_err = angle_norm(yaw - ref.yaw)
        return lat, lon, yaw_err

    def compute_speed_ref(self, idx: int) -> float:
        if not self.path:
            return 0.0
        ref = self.path[idx]
        remaining = max(0.0, self.path[-1].s - ref.s)
        if remaining < self.stop_distance:
            return 0.0
        v_abs = min(self.expect_speed, math.sqrt(max(0.0, 2.0 * self.decel_limit * remaining)))
        if remaining > 0.4:
            v_abs = max(v_abs, self.min_track_speed)
        return ref.direction * v_abs

    def sampled_nmpc(self, pose: Tuple[float, float, float], idx: int) -> Tuple[float, float]:
        ref_now = self.path[idx]
        v_ref = self.compute_speed_ref(idx)
        direction = 1 if v_ref >= 0.0 else -1
        ff_delta = math.atan(self.wheel_base * ref_now.kappa)
        lat, _lon, yaw_err = self.tracking_error(pose[0], pose[1], pose[2], ref_now)
        seed_delta = ff_delta - direction * (0.75 * yaw_err + 0.95 * math.atan2(lat, 0.7 + abs(v_ref)))
        seed_delta = clamp(seed_delta, -self.max_front_steer, self.max_front_steer)

        if abs(v_ref) < 1e-4:
            v_candidates = [0.0]
        else:
            v_candidates = [
                direction * min(
                    self.expect_speed,
                    abs(v_ref) * 1.15 * i / max(1, self.speed_candidate_count - 1),
                )
                for i in range(self.speed_candidate_count)
            ]
        steer_count_denom = max(1, self.steer_candidate_count - 1)
        delta_candidates = [
            clamp(
                seed_delta
                - self.steer_sample_half_width
                + 2.0 * self.steer_sample_half_width * i / steer_count_denom,
                -self.max_front_steer,
                self.max_front_steer,
            )
            for i in range(self.steer_candidate_count)
        ]

        best_cost = float("inf")
        best = (0.0, 0.0)
        for v in v_candidates:
            for delta in delta_candidates:
                x, y, yaw = pose
                cost = 0.0
                for step in range(1, self.horizon + 1):
                    x += v * math.cos(yaw) * self.dt
                    y += v * math.sin(yaw) * self.dt
                    yaw = angle_norm(yaw + v * math.tan(delta) / self.wheel_base * self.dt)
                    s_pred = ref_now.s + abs(v) * self.dt * step
                    ref = self.ref_at_s(min(self.path[-1].s, s_pred))
                    e_lat, e_lon, e_yaw = self.tracking_error(x, y, yaw, ref)
                    terminal_w = self.q_terminal if step == self.horizon else 1.0
                    cost += terminal_w * (self.q_lat * e_lat * e_lat + 0.6 * e_lon * e_lon + self.q_yaw * e_yaw * e_yaw)
                    cost += self.q_speed * (v - self.compute_speed_ref(min(idx + step, len(self.path) - 1))) ** 2
                cost += self.r_steer * delta * delta
                cost += self.r_steer_rate * (delta - self.last_steer_cmd) ** 2
                if self.last_speed_cmd * v < -1e-4:
                    cost += self.r_reverse_shift
                if cost < best_cost:
                    best_cost = cost
                    best = (delta, v)
        return best

    def publish_speed(self, target_speed: float) -> None:
        gear = GEAR_CMD_D if target_speed >= 0.0 else GEAR_CMD_R
        if abs(self.feedback_speed) < 0.08:
            self.last_gear_cmd = gear
        else:
            gear = self.last_gear_cmd

        spd = speedcmd()
        brk = brakecmd()
        spd.header.stamp = rospy.Time.now()
        brk.header.stamp = spd.header.stamp
        spd.is_updated = True
        spd.enable_auto_speed = True
        spd.gear = gear

        error = target_speed - self.feedback_speed
        if abs(error) < max(0.15, 0.7 * abs(target_speed)):
            self.integral_speed = clamp(self.integral_speed + error, -self.integral_limit, self.integral_limit)
        torque = self.kp_speed * error + self.ki_speed * self.integral_speed

        if abs(target_speed) < 1e-3:
            spd.speed_cmd = 0.0
            brk.enable_auto_brake = True
            brk.deceleration = self.stop_brake
            self.integral_speed = 0.0
        elif target_speed * self.feedback_speed < -0.02:
            spd.speed_cmd = 0.0
            brk.enable_auto_brake = True
            brk.deceleration = self.emergency_brake
            self.integral_speed = 0.0
        elif abs(self.feedback_speed) > abs(target_speed) + 0.35:
            spd.speed_cmd = 0.0
            brk.enable_auto_brake = True
            brk.deceleration = self.slow_brake
            self.integral_speed = 0.0
        elif target_speed * torque < 0.0:
            spd.speed_cmd = 0.0
            brk.enable_auto_brake = True
            brk.deceleration = clamp(-0.015 * abs(torque), self.brake_min, self.brake_max)
        else:
            spd.speed_cmd = clamp(abs(torque), self.torque_min, self.torque_max)
            brk.enable_auto_brake = False
            brk.deceleration = 0.0
        self.pub_speed.publish(spd)
        self.pub_brake.publish(brk)

    def publish_steer(self, front_steer: float) -> None:
        msg = steercmd()
        msg.header.stamp = rospy.Time.now()
        msg.is_updated = True
        msg.enable_auto_steer = True
        wheel_deg = math.degrees(clamp(front_steer, -self.max_front_steer, self.max_front_steer)) * self.steer_ratio
        msg.steer_cmd = self.steer_cmd_sign * clamp(
            wheel_deg, -self.max_steer_wheel_deg, self.max_steer_wheel_deg
        )
        self.pub_steer.publish(msg)

    def publish_stop(self) -> None:
        self.publish_speed(0.0)
        self.publish_steer(0.0)

    def control_timer(self, _evt) -> None:
        with self.lock:
            now = rospy.Time.now()
            odom_stale = (
                self.last_odom_time == rospy.Time(0)
                or (now - self.last_odom_time).to_sec() > self.localization_timeout
            )
            feedback_stale = self.require_feedback and (
                self.last_speed_feedback_time == rospy.Time(0)
                or self.last_steer_feedback_time == rospy.Time(0)
                or (now - self.last_speed_feedback_time).to_sec() > self.feedback_timeout
                or (now - self.last_steer_feedback_time).to_sec() > self.feedback_timeout
            )
            if self.active and not self.stopped and (odom_stale or feedback_stale):
                rospy.logwarn_throttle(
                    1.0,
                    "parking_nmpc_control watchdog stop: odom_stale=%s feedback_stale=%s",
                    odom_stale,
                    feedback_stale,
                )
                self.publish_stop()
                return
            if not self.active or self.stopped or not self.path or self.pose_rel is None:
                self.publish_stop()
                return
            pose = self.pose_rel
            idx = self.find_nearest(pose)
            ref = self.path[idx]
            dist_to_goal = math.hypot(pose[0] - self.path[-1].x, pose[1] - self.path[-1].y)
            yaw_to_goal = abs(angle_norm(pose[2] - self.path[-1].yaw))
            if idx >= len(self.path) - 2 or (dist_to_goal < self.stop_distance and yaw_to_goal < self.goal_yaw_tolerance):
                self.stopped = True
                self.publish_stop()
                rospy.loginfo("parking_nmpc_control complete: idx=%d dist=%.2f yaw=%.1fdeg", idx, dist_to_goal, math.degrees(yaw_to_goal))
                return
            steer, speed = self.sampled_nmpc(pose, idx)
            self.last_speed_cmd = speed
            self.last_steer_cmd = steer
            self.publish_speed(speed)
            self.publish_steer(steer)
            if rospy.get_time() % 1.0 < 1.0 / max(1.0, self.control_rate):
                e_lat, _e_lon, e_yaw = self.tracking_error(pose[0], pose[1], pose[2], ref)
                rospy.loginfo(
                    "NMPC idx=%d/%d v=%.2f steer=%.1fdeg e_lat=%.2f e_yaw=%.1fdeg",
                    idx,
                    len(self.path) - 1,
                    speed,
                    math.degrees(steer),
                    e_lat,
                    math.degrees(e_yaw),
                )


def main() -> None:
    rospy.init_node("parking_nmpc_control")
    ParkingNMPCControl()
    rospy.spin()


if __name__ == "__main__":
    main()

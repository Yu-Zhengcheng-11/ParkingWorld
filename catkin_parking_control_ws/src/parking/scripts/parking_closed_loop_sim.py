#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
闭环仿真：配合 parking_control 在纯软件环境跑通控制回路（无真车）。

约定（与 control.cc 一致）：
  1) 先发 /e2e_parking/start，再发 /e2e_traj_pred_topic；start 内会 Reset 清空旧轨迹。
  2) 不要高频重复发同一条 Path（每次 NewTrajReset 会重置首帧定位原点）；本脚本默认只发一次。

用法：
  source /opt/ros/noetic/setup.bash
  source <ws>/devel/setup.bash
  # 可选：另开终端看 RViz（绿线=轨迹，箭头=车位姿）
  roslaunch parking parking_closed_loop_viz.launch
  rosrun parking parking_control _expect_speed:=0.2
  rosrun parking parking_closed_loop_sim.py
"""

from __future__ import print_function

import math
import sys

import rospy
from cyber_msgs.msg import SpeedFeedback, SteerFeedback, brakecmd, speedcmd, steercmd
from geometry_msgs.msg import PoseStamped, Quaternion, Twist
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool
from tf.transformations import euler_from_quaternion, quaternion_from_euler

GEAR_FB_D = 11
GEAR_FB_R = 9


def make_path(frame_id, n_points=50, step=0.4, curvature=0.015):
    """相对路径：起点 (0,0)，与首帧 /localization 对齐。"""
    path = Path()
    path.header.frame_id = frame_id
    path.header.stamp = rospy.Time.now()
    theta = 0.0
    x, y = 0.0, 0.0
    for _ in range(n_points):
        ps = PoseStamped()
        ps.header = path.header
        ps.pose.position.x = x
        ps.pose.position.y = y
        ps.pose.position.z = 0.0
        q = quaternion_from_euler(0.0, 0.0, theta)
        ps.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
        path.poses.append(ps)
        theta += curvature * step
        x += step * math.cos(theta)
        y += step * math.sin(theta)
    return path


class ClosedLoopSim(object):
    def __init__(self):
        self.frame_id = rospy.get_param("~frame_id", "map")
        self.timer_rate = float(rospy.get_param("~timer_rate", 50.0))

        self.pub_path = rospy.Publisher(
            "/e2e_traj_pred_topic", Path, queue_size=1, latch=True
        )
        self.pub_start = rospy.Publisher(
            "/e2e_parking/start", Bool, queue_size=1, latch=True
        )
        self.pub_odom = rospy.Publisher("/localization", Odometry, queue_size=1)
        self.pub_spd_fb = rospy.Publisher(
            "/rock_can/speed_feedback", SpeedFeedback, queue_size=1
        )
        self.pub_str_fb = rospy.Publisher(
            "/rock_can/steer_feedback", SteerFeedback, queue_size=1
        )

        rospy.Subscriber("/rock_can/speed_command", speedcmd, self._cb_speed_cmd)
        rospy.Subscriber("/rock_can/brake_command", brakecmd, self._cb_brake)
        rospy.Subscriber("/rock_can/steer_command", steercmd, self._cb_steer_cmd)

        self.s = 0.0
        self.v = 0.0
        self.steer_fb_deg = 0.0
        self.last_torque = 0.0
        self.last_brake_decel = 0.0

        self.path = make_path(self.frame_id)
        self.path_total_len = self._path_length(self.path)
        self._path_points = self._cache_path(self.path)

        rospy.sleep(0.3)
        rospy.loginfo("start=True -> 一条 Path（latched）")
        self.pub_start.publish(Bool(data=True))
        rospy.sleep(0.15)
        self._stamp_path(self.path)
        self.pub_path.publish(self.path)

        rospy.Timer(rospy.Duration(1.0 / self.timer_rate), self._on_timer)

    def _cb_steer_cmd(self, msg):
        alpha = 0.2
        self.steer_fb_deg += alpha * (float(msg.steer_cmd) - self.steer_fb_deg)

    def _cb_speed_cmd(self, msg):
        if msg.enable_auto_speed:
            self.last_torque = float(msg.speed_cmd)

    def _cb_brake(self, msg):
        if msg.enable_auto_brake:
            self.last_brake_decel = float(msg.deceleration)
        else:
            self.last_brake_decel = 0.0

    @staticmethod
    def _path_length(path):
        pts = path.poses
        L = 0.0
        for i in range(1, len(pts)):
            dx = pts[i].pose.position.x - pts[i - 1].pose.position.x
            dy = pts[i].pose.position.y - pts[i - 1].pose.position.y
            L += math.hypot(dx, dy)
        return L

    @staticmethod
    def _cache_path(path):
        out = []
        for ps in path.poses:
            q = ps.pose.orientation
            yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
            out.append((ps.pose.position.x, ps.pose.position.y, yaw))
        return out

    @staticmethod
    def _stamp_path(path):
        now = rospy.Time.now()
        path.header.stamp = now
        for p in path.poses:
            p.header.stamp = now

    def _pose_at_s(self, s):
        pts = self._path_points
        if not pts:
            return 0.0, 0.0, 0.0
        if s <= 0.0:
            return pts[0]
        acc = 0.0
        for i in range(1, len(pts)):
            x0, y0, th0 = pts[i - 1]
            x1, y1, th1 = pts[i]
            seg = math.hypot(x1 - x0, y1 - y0)
            if acc + seg >= s:
                t = (s - acc) / seg if seg > 1e-6 else 0.0
                x = x0 + t * (x1 - x0)
                y = y0 + t * (y1 - y0)
                dth = math.atan2(math.sin(th1 - th0), math.cos(th1 - th0))
                th = th0 + t * dth
                return x, y, th
            acc += seg
        return pts[-1]

    def _on_timer(self, _evt):
        dt = 1.0 / self.timer_rate
        a_t = (self.last_torque / 2000.0) * 0.8
        a_b = 0.0
        if self.last_brake_decel < -0.05:
            a_b = self.last_brake_decel * 0.4
        self.v = max(-1.5, min(3.0, self.v + (a_t + a_b) * dt))
        self.s += self.v * dt
        self.s = max(0.0, min(self.s, self.path_total_len))

        x, y, yaw = self._pose_at_s(self.s)
        now = rospy.Time.now()

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = self.frame_id
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0.0, 0.0, yaw)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        odom.twist.twist = Twist()
        odom.twist.twist.linear.x = self.v
        self.pub_odom.publish(odom)

        spd = SpeedFeedback()
        spd.header.stamp = now
        spd.header.frame_id = self.frame_id
        spd.IsValid = True
        spd.speed_kmh = abs(self.v) * 3.6
        spd.speed_cms = self.v * 100.0
        spd.gear = GEAR_FB_D if self.v >= -0.05 else GEAR_FB_R
        self.pub_spd_fb.publish(spd)

        st = SteerFeedback()
        st.header.stamp = now
        st.header.frame_id = self.frame_id
        st.SteerAngle = self.steer_fb_deg
        st.SteerAngulaSpeed = 0
        self.pub_str_fb.publish(st)


def main():
    rospy.init_node("parking_closed_loop_sim")
    ClosedLoopSim()
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        sys.exit(0)

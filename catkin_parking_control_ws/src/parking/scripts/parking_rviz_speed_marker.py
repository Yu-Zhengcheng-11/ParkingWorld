#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Subscribe to nav_msgs/Odometry and publish a floating TEXT marker with planar speed (for RViz)."""
from __future__ import print_function

import math
import sys

import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker


def _planar_speed(msg):
    v = msg.twist.twist.linear
    return math.hypot(v.x, v.y) if (abs(v.x) + abs(v.y)) > 1e-9 else abs(v.z)


def main():
    rospy.init_node("parking_rviz_speed_marker")
    odom_topic = rospy.get_param("~odom_topic", "/localization")
    out_topic = rospy.get_param("~marker_topic", "/parking_viz/vehicle_speed")
    z_offset = float(rospy.get_param("~z_offset", 0.6))
    text_size = float(rospy.get_param("~text_size", 0.4))
    pub = rospy.Publisher(out_topic, Marker, queue_size=1, latch=True)

    def cb(msg):
        m = Marker()
        m.header = msg.header
        m.ns = "vehicle_speed"
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose = msg.pose.pose
        m.pose.position.z += z_offset
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        v2 = _planar_speed(msg)
        m.text = u"v = {:+.2f} m/s  (|v| = {:.1f} km/h)".format(vx, v2 * 3.6)
        if abs(vy) > 0.01:
            m.text += u"  vy={:+.2f}".format(vy)
        m.scale.z = text_size
        m.color = ColorRGBA(1.0, 1.0, 0.85, 1.0)
        m.lifetime = rospy.Duration(0)
        pub.publish(m)

    rospy.Subscriber(odom_topic, Odometry, cb, queue_size=1)
    rospy.loginfo("parking_rviz_speed_marker: %s -> %s", odom_topic, out_topic)
    rospy.spin()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        sys.exit(0)

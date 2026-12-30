#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish a simple nav_msgs/Path to /e2e_traj_pred_topic for testing parking_control."""

import math
import sys

import rospy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import Path
from tf.transformations import quaternion_from_euler


def make_path(frame_id, n_points=40, length_m=15.0, curvature=0.0):
    """Polyline in XY; curvature>0 gives a gentle left arc (approx)."""
    path = Path()
    path.header.frame_id = frame_id
    path.header.stamp = rospy.Time.now()
    ds = length_m / max(n_points - 1, 1)
    theta = 0.0
    x, y = 0.0, 0.0
    for i in range(n_points):
        ps = PoseStamped()
        ps.header = path.header
        ps.pose.position.x = x
        ps.pose.position.y = y
        ps.pose.position.z = 0.0
        q = quaternion_from_euler(0.0, 0.0, theta)
        ps.pose.orientation = Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])
        path.poses.append(ps)
        theta += curvature * ds
        x += ds * math.cos(theta)
        y += ds * math.sin(theta)
    return path


def main():
    rospy.init_node("publish_fake_traj", anonymous=True)
    topic = rospy.get_param("~topic", "/e2e_traj_pred_topic")
    frame_id = rospy.get_param("~frame_id", "map")
    rate_hz = rospy.get_param("~rate", 10.0)
    n_points = int(rospy.get_param("~n_points", 40))
    length_m = float(rospy.get_param("~length", 15.0))
    curvature = float(rospy.get_param("~curvature", 0.02))

    pub = rospy.Publisher(topic, Path, queue_size=1, latch=True)
    rospy.loginfo(
        "Publishing fake Path to %s frame_id=%s n=%d L=%.1fm k'=%.3f",
        topic,
        frame_id,
        n_points,
        length_m,
        curvature,
    )
    r = rospy.Rate(rate_hz)
    # Wait for subscribers (optional)
    rospy.sleep(0.5)
    while not rospy.is_shutdown():
        path = make_path(frame_id, n_points, length_m, curvature)
        path.header.stamp = rospy.Time.now()
        for p in path.poses:
            p.header.stamp = path.header.stamp
        pub.publish(path)
        r.sleep()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        sys.exit(0)

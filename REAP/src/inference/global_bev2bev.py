import yaml
import cv2
import numpy as np

#!/usr/bin/env python

import rospy
import math
from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion
from cv_bridge import CvBridge

from sensor_msgs.msg import Image
import os

WORK_DIR = "/path/to/ParkingWorld/scene/real_vehicle/2025-01-11-12-20-22"

grid_map_path = os.path.join(WORK_DIR, "ret", "grid_map.yaml")  # 替换为你的路径

def load_grid_map(grid_map_yaml):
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

occupied_map, origin, resolution = load_grid_map(grid_map_path)

bev_publisher = rospy.Publisher(f'/bev_gt', Image, queue_size=1)
bridge = CvBridge()


def rotate_map(map_image, center, angle):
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


def get_bev_map(occupied_map, origin, resolution, vehicle_pose, bev_range=20.0):
    """
    生成以车辆为中心的鸟瞰视图，车辆朝向右侧
    :param occupied_map: 全局占据图
    :param origin: 地图左下角的原点坐标
    :param resolution: 地图分辨率 (米/像素)
    :param vehicle_pose: 车辆位姿 [x, y, yaw]，yaw 以弧度表示
    :param bev_range: BEV 范围（米）
    :return: BEV 图像
    """
    x, y, yaw = vehicle_pose

    # 计算车辆在地图中的像素坐标
    dx = x - origin[0]
    dy = y - origin[1]
    cx = int(dx / resolution)
    cy = int(dy / resolution)

    # 计算裁剪区域（以车辆为中心的正方形区域）
    bev_range_pixels = int(bev_range / resolution)
    crop_x_min = max(0, cx - bev_range_pixels)
    crop_x_max = min(occupied_map.shape[1], cx + bev_range_pixels)
    crop_y_min = max(0, cy - bev_range_pixels)
    crop_y_max = min(occupied_map.shape[0], cy + bev_range_pixels)

    cropped_map = occupied_map[crop_y_min:crop_y_max, crop_x_min:crop_x_max]

    # 将裁剪区域中心平移到车辆中心
    translation_x = bev_range_pixels - (cx - crop_x_min)
    translation_y = bev_range_pixels - (cy - crop_y_min)

    # 生成一个更大的临时图像以便旋转操作
    padded_map = np.full((bev_range_pixels * 2, bev_range_pixels * 2), 255, dtype=np.uint8)
    start_x = max(0, translation_x - cropped_map.shape[1] // 2)
    start_y = max(0, translation_y - cropped_map.shape[0] // 2)

    padded_map[start_y:start_y + cropped_map.shape[0], start_x:start_x + cropped_map.shape[1]] = cropped_map

    # 旋转地图，使车辆朝向右侧
    angle = -np.degrees(yaw)  # 偏航角转换为旋转角度（负号表示顺时针旋转）
    rotated_map = rotate_map(padded_map, (bev_range_pixels, bev_range_pixels), angle)

    # 裁剪到最终的 BEV 范围
    final_bev_map = rotated_map[
                    bev_range_pixels - bev_range_pixels:bev_range_pixels + bev_range_pixels,
                    bev_range_pixels - bev_range_pixels:bev_range_pixels + bev_range_pixels
                    ]

    return final_bev_map



def odometry_callback(msg):
    global occupied_map, origin, resolution, bev_publisher, bridge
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
    bev_map = get_bev_map(occupied_map, origin, resolution, vehicle_pose, bev_range=10.0)

    bev_map_msg = bridge.cv2_to_imgmsg(bev_map, encoding="mono8")
    bev_publisher.publish(bev_map_msg)





def main():
    rospy.init_node("grid_map_node", anonymous=True)

    rospy.Subscriber("/localization", Odometry, odometry_callback)

    rospy.spin()


if __name__ == "__main__":
    main()


cv2.destroyAllWindows()

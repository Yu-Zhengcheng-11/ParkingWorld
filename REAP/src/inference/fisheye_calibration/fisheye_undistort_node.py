#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge, CvBridgeError
import cv2
import json
import numpy as np
import os

class FisheyeUndistortROS:
    def __init__(self, camera_tag, calibration_file, target_intrinsics_file=None, image_downsampler=1):
        self.camera_tag = camera_tag
        self.calibration_data = self.load_calibration(calibration_file)
        self.image_downsampler = image_downsampler
        self.map1, self.map2 = None, None
        self.bridge = CvBridge()

        # Load target intrinsics from file if provided; otherwise use the original camera matrix and image size.
        if target_intrinsics_file is not None:
            with open(target_intrinsics_file, 'r') as f:
                target_intrinsics_data = json.load(f)
            self.target_intrinsics = {
                "K": np.array(target_intrinsics_data["K"], dtype=np.float32),
                "imageSize": [dim // image_downsampler for dim in target_intrinsics_data["imageSize"]]
            }
        else:
            self.target_intrinsics = {
                "K": np.array(self.calibration_data["K"], dtype=np.float32),
                "imageSize": [dim // image_downsampler for dim in self.calibration_data["imageSize"]]
            }

        self.create_undistorted_mapping()
        self.publisher = rospy.Publisher(f'/driver/fisheye/{camera_tag}/undistorted/compressed', CompressedImage,
                                         queue_size=1)

    def undistort(self, image):
        if image is None:
            print(f"Error: Image not found or unable to read for {self.camera_tag}.")
            return None
        undistorted_image = cv2.remap(image, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        return undistorted_image

    def load_calibration(self, file_path):
        with open(file_path, 'r') as f:
            data = json.load(f)
        return data

    def create_undistorted_mapping(self):
        K = np.array(self.calibration_data["K"], dtype=np.float32)
        D = np.array(self.calibration_data["D"], dtype=np.float32).flatten()
        img_width, img_height = self.calibration_data["imageSize"]

        # Adjust the camera matrix for downsampling if necessary
        K_adjusted = K.copy()
        K_adjusted[:2, :] /= self.image_downsampler

        target_K = self.target_intrinsics["K"]
        target_width, target_height = self.target_intrinsics["imageSize"]

        # Ensure R (rotation matrix) is float32
        R = np.eye(3, dtype=np.float32)

        # Create mapping for undistortion
        self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(
            K_adjusted, D, R, target_K,
            (target_width, target_height), cv2.CV_32FC1
        )

    def image_callback(self, msg):
        try:
            # Convert ROS CompressedImage message to CV2 image
            cv_image = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as e:
            print(e)
            return

        # Undistort the image
        undistorted_image = self.undistort(cv_image)
        if undistorted_image is None:
            return

        try:
            # Convert the undistorted CV2 image back to a ROS CompressedImage message
            compressed_msg = self.bridge.cv2_to_compressed_imgmsg(undistorted_image)
            self.publisher.publish(compressed_msg)
        except CvBridgeError as e:
            print(e)


def setup_fisheye_undistorters():
    cameras = ['front', 'left', 'right', 'back']
    fisheye_undistorters = []

    current_dir = os.path.dirname(__file__)


    for camera_tag in cameras:
        calibration_file = os.path.join(current_dir, 'calibration1', f'calibration_results_{camera_tag}.json')
        target_intrinsics_file = os.path.join(current_dir, 'intrinsics', f'{camera_tag}.json')
        input_topic = f'/driver/fisheye/{camera_tag}/compressed'

        # 初始化鱼眼去畸变对象
        fisheye_undistorter = FisheyeUndistortROS(camera_tag, calibration_file,
                                                  target_intrinsics_file=target_intrinsics_file)

        # 订阅原始图像话题，并设置回调函数
        rospy.Subscriber(input_topic, CompressedImage, fisheye_undistorter.image_callback, queue_size=1)

        fisheye_undistorters.append(fisheye_undistorter)

    return fisheye_undistorters


if __name__ == "__main__":
    rospy.init_node('fisheye_undistort_all', anonymous=True)
    fisheye_undistorters = setup_fisheye_undistorters()

    print("Subscribing to all four fisheye cameras and publishing undistorted images.")

    # Keep the node running
    rospy.spin()
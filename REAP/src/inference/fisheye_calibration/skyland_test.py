#!/usr/bin/env python

import os
import cv2
import rosbag
from cv_bridge import CvBridge


def extract_images_from_rosbag(bag_file, topics, output_dirs):
    """Extract images from a ROS bag file on specified topics and save them to the respective output directories."""

    if not all(os.path.exists(output_dir) for output_dir in output_dirs.values()):
        for output_dir in output_dirs.values():
            os.makedirs(output_dir, exist_ok=True)

    bridge = CvBridge()
    bag = rosbag.Bag(bag_file, "r")
    counts = {topic: 0 for topic in topics}

    for topic, msg, t in bag.read_messages(topics=list(topics)):
        # Convert ROS CompressedImage message to OpenCV image
        cv_image = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')

        count = counts[topic]
        image_filename = os.path.join(output_dirs[topic], f"frame_{count:05d}.jpg")
        cv2.imwrite(image_filename, cv_image)
        print(f"Saved {image_filename}")
        counts[topic] += 1

    bag.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Extract images from two topics in a ROS bag file.')
    parser.add_argument('bag_file', type=str, help='Path to the ROS bag file')
    parser.add_argument('--left_topic', type=str, default='/camera/left/jpeg', help='Left camera topic')
    parser.add_argument('--right_topic', type=str, default='/camera/right/jpeg', help='Right camera topic')
    parser.add_argument('--left_output_dir', type=str, default='./extracted_images_left',
                        help='Directory to save left camera images')
    parser.add_argument('--right_output_dir', type=str, default='./extracted_images_right',
                        help='Directory to save right camera images')

    args = parser.parse_args()

    topics = [args.left_topic, args.right_topic]
    output_dirs = {
        args.left_topic: args.left_output_dir,
        args.right_topic: args.right_output_dir
    }

    try:
        extract_images_from_rosbag(args.bag_file, topics, output_dirs)
    except Exception as e:
        print(f"Error processing the bag file: {e}")
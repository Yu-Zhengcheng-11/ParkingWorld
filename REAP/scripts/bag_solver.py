import rosbag
import cv2
from cv_bridge import CvBridge
import os

# 配置你的bag文件路径和输出图片目录
bag_file = '/path/to/media/instinsics.bag'  # 替换为你的bag文件路径
output_dir = '/path/to/research/3D_GS_data/calibration/intrinsics/images'  # 替换为图片保存路径
image_topic = '/left_camera/image'  # 替换为你bag文件中的图像话题

# 创建输出目录（如果不存在）
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 初始化CvBridge
bridge = CvBridge()

# 读取bag文件
with rosbag.Bag(bag_file, 'r') as bag:
    for topic, msg, t in bag.read_messages(topics=[image_topic]):
        try:
            # 将ROS图像消息转换为OpenCV格式
            cv_image = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            # 生成文件名
            timestamp = str(t.to_nsec())  # 使用时间戳作为文件名
            filename = os.path.join(output_dir, f"{timestamp}.png")

            # 保存图片
            cv2.imwrite(filename, cv_image)
            print(f"Saved image: {filename}")

        except Exception as e:
            print(f"Failed to save image: {e}")

# import time
#
# import cv2
# import numpy as np
# import rospy
# from nav_msgs.msg import Odometry
# from src.config.config_utils import BEVConfig
# from tf.transformations import euler_from_quaternion
# from datetime import datetime
# import os
#
#
# class PointExtractor:
#     def __init__(self, bev_cfg: BEVConfig, set_mode: str):
#         self.bev_cfg = bev_cfg
#         self.set_mode = set_mode
#
#         # 初始化 ROS 节点
#         # rospy.init_node('target_generator', anonymous=True)
#         self.world_ego_pose = None
#         if set_mode == "odom":
#             rospy.Subscriber('/localization', Odometry, self.localization_callback, queue_size=1)
#         self.point = None
#         self.point_info = None
#         self.ego_dist = None
#         self.world_dist = None
#         self.ego_img_pose = [self.bev_cfg.bev_image_size // 2, self.bev_cfg.bev_image_size // 2, 0]
#         self.resolution = self.bev_cfg.bev_resolution
#
#         self.img_dist = None
#         self.target_img = None
#
#     def localization_callback(self, msg):
#         """
#         回调函数用于处理来自 '/localization' 主题的 Odometry 消息。
#         提取位置 (x, y) 和朝向角 (yaw)，并更新 self.world_ego_pose。
#         """
#         # 获取位置信息
#         position_x = msg.pose.pose.position.x
#         position_y = msg.pose.pose.position.y
#
#         # 获取朝向四元数并转换为欧拉角(yaw)
#         orientation_q = msg.pose.pose.orientation
#         orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
#         _, _, yaw = euler_from_quaternion(orientation_list)
#
#         # 更新 self.world_ego_pose
#         self.world_ego_pose = [position_x, position_y, yaw]
#         self.new_image_coor_update()
#
#     def draw_gaussian_distribution(self, img, center, sigma=10, radius=30):
#         """
#         在图像上绘制以指定中心为中心的圆形高斯分布。
#         """
#         height, width = img.shape[:2]
#         x_center, y_center = center
#
#         for y in range(max(0, y_center - radius), min(height, y_center + radius)):
#             for x in range(max(0, x_center - radius), min(width, x_center + radius)):
#                 dx = x - x_center
#                 dy = y - y_center
#                 distance = np.sqrt(dx * dx + dy * dy)
#
#                 if distance <= radius:
#                     # 计算高斯值
#                     gaussian_value = np.exp(-((distance ** 2) / (2 * (sigma ** 2))))
#                     # 将高斯值映射到灰度范围 [0, 255]
#                     gray_value = int(255 * gaussian_value)
#                     img[y, x] = gray_value  # 直接设置灰度值
#
#     def create_and_draw_image(self):
#         # 创建一个400x400的空白图像，黑色背景
#         blank_image = np.zeros((400, 400), dtype=np.uint8)
#
#         if self.img_dist:
#             # 绘制点
#             cv2.circle(blank_image, self.img_dist, 1, 255, -1)
#
#             # 在该点周围生成圆形高斯分布
#             self.draw_gaussian_distribution(blank_image, self.img_dist)
#
#         # 显示图像
#         # cv2.imwrite('1.png', blank_image)
#         self.target_img = blank_image
#         print('Target_img generated')
#         cv2.imshow('1', blank_image)
#         cv2.waitKey(1)
#         # cv2.destroyAllWindows()  # 添加这一行确保窗口可以关闭
#
#
#
#     def ego_to_image(self):
#         ego_img_x, ego_img_y, ego_img_yaw = self.ego_img_pose
#         ego_dist_x, ego_dist_y, ego_dist_yaw = self.ego_dist
#         img_dist_x = ego_dist_x/self.resolution + ego_img_x
#         img_dist_y = ego_dist_y/self.resolution + ego_img_y
#         self.img_dist = [int(img_dist_x), int(img_dist_y)]
#         # print(f'ego_to_image result:{self.img_dist}')
#
#
#     def world_to_ego(self):
#         world_dist_x, world_dist_y, world_dist_yaw = self.world_dist
#         ego_world_x, ego_world_y, ego_world_yaw = self.world_ego_pose
#         x_translated = world_dist_x - ego_world_x
#         y_translated = world_dist_y - ego_world_y
#         # 旋转矩阵计算
#         cos_yaw_pose = np.cos(-ego_world_yaw)
#         sin_yaw_pose = np.sin(-ego_world_yaw)
#         ego_dist_x = x_translated * cos_yaw_pose - y_translated * sin_yaw_pose
#         ego_dist_y = x_translated * sin_yaw_pose + y_translated * cos_yaw_pose
#         ego_dist_yaw = world_dist_yaw - ego_world_yaw
#
#         self.ego_dist = [ego_dist_x, ego_dist_y, ego_dist_yaw]
#         # print(f'world_to_ego result:{self.ego_dist}')
#
#
#     def ego_to_world(self):
#         ego_dist_x, ego_dist_y, ego_dist_yaw = self.ego_dist
#         ego_world_x, ego_world_y, ego_world_yaw = self.world_ego_pose
#         world_dist_x = ego_world_x + ego_dist_x * np.cos(ego_world_yaw) - ego_dist_y * np.sin(ego_world_yaw)
#         world_dist_y = ego_world_y + ego_dist_x * np.sin(ego_world_yaw) + ego_dist_y * np.cos(ego_world_yaw)
#         world_dist_yaw = ego_dist_yaw + ego_world_yaw
#         self.world_dist = [world_dist_x, world_dist_y, world_dist_yaw] #TODO
#         print(f'ego_to_world result:{self.world_dist}')
#
#     def image_to_ego(self):
#         if self.point_info is None:
#             print("Warning: No point info available. Did you call 'extract_point_and_yaw'?")
#             return None
#
#         x_img, y_img, yaw = self.point_info
#         ego_img_x, ego_img_y, ego_img_yaw = self.ego_img_pose
#         x_ego = (x_img - ego_img_x) * self.resolution
#         y_ego = (y_img - ego_img_y) * self.resolution
#         self.ego_dist = [x_ego, y_ego, yaw]
#         print(f'image_to_ego result:{self.ego_dist}')
#
#
#     def new_image_coor_update(self):
#         if self.world_dist is not None:
#             self.world_to_ego() #target point from world to ego
#             self.ego_to_image()
#
#
#     def generate_target_map(self):
#         if self.world_dist is not None and self.set_mode == 'odom':
#             self.world_to_ego() # target point from world to ego
#             self.ego_to_image()
#             self.create_and_draw_image()
#         elif self.set_mode == 'tracking':
#             self.img_dist = self.point_info[:2]
#             self.create_and_draw_image()
#
#
#     def select_point_callback(self, event, x, y, flags, param):
#         if event == cv2.EVENT_LBUTTONDOWN:
#             self.point = (x, y)
#             print(f"Selected Point: {self.point}")
#             self.point_info = (x, y, 0)
#             if self.set_mode == 'odom':
#                 self.image_to_ego()
#                 self.ego_to_world()
#                 self.generate_target_map()
#
#     def get_target_heatmap(self):
#         self.generate_target_map()
#         return self.target_img
#
#     def get_target_world_coor(self):
#         return self.world_dist
#
#
#
#
#     def run(self, img):
#         cv2.namedWindow('image')
#         cv2.setMouseCallback('image', self.select_point_callback)
#
#         while True:
#             temp_img = img.copy()
#             cv2.imshow('image', temp_img)
#             if self.point is not None:
#                 break
#             if cv2.waitKey(20) & 0xFF == 27:  # 按ESC退出
#                 break
#
#         cv2.destroyAllWindows()
#
#
# def img_reader(img_path):
#     img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
#     return img
#
# def save_test(img):
#     root_dir = '/path/to/ParkingWorld/HOPE_GS_0317/HOPE_GS/src/inference/test'
#     if not os.path.exists(root_dir):
#         os.makedirs(root_dir)
#     while True:
#         now = datetime.now()
#         timestamp = now.strftime("%Y%m%d_%H%M%S")
#         save_path = os.path.join(root_dir, f'{timestamp}.png')
#         cv2.imwrite(save_path, img)
#         time.sleep(1)
#
#


import time
import cv2
import numpy as np
import rospy
from nav_msgs.msg import Odometry
from src.config.config_utils import BEVConfig, VehicleConfig
from tf.transformations import euler_from_quaternion
from datetime import datetime
import os
from PIL import Image, ImageDraw

SLOT_POINTS = [[-(VehicleConfig.rear_hang + VehicleConfig.wheel_base + VehicleConfig.front_hang) / 2, VehicleConfig.width / 2],
               [-(VehicleConfig.rear_hang + VehicleConfig.wheel_base + VehicleConfig.front_hang) / 2, -VehicleConfig.width / 2],
               [(VehicleConfig.rear_hang + VehicleConfig.wheel_base + VehicleConfig.front_hang) / 2, -VehicleConfig.width / 2],
               [(VehicleConfig.rear_hang + VehicleConfig.wheel_base + VehicleConfig.front_hang) / 2, VehicleConfig.width / 2]]

class PointExtractor:
    def __init__(self, bev_cfg: BEVConfig, set_mode: str):
        self.bev_cfg = bev_cfg
        self.set_mode = set_mode

        # self.world_ego_pose: [x, y, yaw] in world frame
        self.world_ego_pose = None
        if set_mode == "odom":
            rospy.Subscriber('/localization', Odometry, self.localization_callback, queue_size=1)

        # --- 新增：点击选择状态 ---
        self.clicks = []              # 保存两次点击 [(x1,y1), (x2,y2)]
        self.point = None             # 第一次点击（目标位置）
        self.point_info = None        # (x_img, y_img, yaw_from_img)
        # ------------------------

        self.ego_dist = None
        self.world_dist = None
        self.ego_img_pose = [self.bev_cfg.bev_image_size // 2, self.bev_cfg.bev_image_size // 2, 0]
        self.resolution = self.bev_cfg.bev_resolution

        self.img_dist = None
        self.target_img = None
        self.window_name = 'image'
        self.window_initialized = False

    def localization_callback(self, msg):
        position_x = msg.pose.pose.position.x
        position_y = msg.pose.pose.position.y
        orientation_q = msg.pose.pose.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        _, _, yaw = euler_from_quaternion(orientation_list)
        self.world_ego_pose = [position_x, position_y, yaw]
        self.new_image_coor_update()

    def draw_gaussian_distribution(self, img, center, sigma=10, radius=30):
        height, width = img.shape[:2]
        x_center, y_center = center
        for y in range(max(0, y_center - radius), min(height, y_center + radius)):
            for x in range(max(0, x_center - radius), min(width, x_center + radius)):
                dx = x - x_center
                dy = y - y_center
                distance = np.sqrt(dx * dx + dy * dy)
                if distance <= radius:
                    gaussian_value = np.exp(-((distance ** 2) / (2 * (sigma ** 2))))
                    gray_value = int(255 * gaussian_value)
                    img[y, x] = gray_value

    from PIL import Image, ImageDraw
    import numpy as np

    def generate_slot_gaussian_heatmap(self, img_psd, img_size, polygon):
        """
        img_psd: PIL.Image('L') 底图（若是 ndarray，请先用 Image.fromarray(...,'L') 转换）
        img_size: 画布边长（正方形）
        polygon: [(x,y), ...] 四边形顶点（无需闭合）
        返回: PIL.Image('L')
        """
        # --- 参数 ---
        kappa = 2.0  # 2~4
        sigma_divide_ratio = float(self.bev_cfg.sigma_divide_ratio)
        eps = 1e-8

        # --- 数据准备 ---
        # 使用所有点求中心
        coords = np.array(polygon, dtype=float)  # (N,2)
        centroid = np.mean(coords, axis=0)
        cx, cy = centroid.astype(int)

        # 计算主方向与长短边（假设顺序相邻）
        # 取相邻两条边近似矩形两边
        vec1 = coords[1] - coords[0]
        vec2 = coords[2] - coords[1]
        w = np.linalg.norm(vec1)
        h = np.linalg.norm(vec2)
        if w < h:
            vec1, vec2 = vec2, vec1
            w, h = h, w
        angle = np.arctan2(vec1[1], vec1[0])

        # sigma：越小越“尖锐”，越大越“平滑”；避免除零
        sigma_x = max(w / max(sigma_divide_ratio, eps), 1.0)
        sigma_y = max(h / max(sigma_divide_ratio, eps), 1.0)

        # --- 网格 ---
        x = np.arange(0, img_size, 1, dtype=float)
        y = np.arange(0, img_size, 1, dtype=float)
        X, Y = np.meshgrid(x, y)

        # 平移、旋转到局部轴（+x 为长边方向）
        X_shift = X - cx
        Y_shift = Y - cy
        c, s = np.cos(angle), np.sin(angle)
        X_rot = X_shift * c + Y_shift * s
        Y_rot = -X_shift * s + Y_shift * c

        # --- 2D 高斯（椭圆）---
        gauss = np.exp(-((X_rot ** 2) / (2 * sigma_x ** 2 + eps) + (Y_rot ** 2) / (2 * sigma_y ** 2 + eps)))

        # --- 非对称门（前后加权，前方更亮）---
        asym_gate = 0.5 * (1.0 + np.tanh(kappa * (-X_rot / (sigma_x + eps))))
        gauss = gauss * asym_gate

        # 以中心标定到 1（中心处 asym_gate=0.5，原来你除以0.5）
        center_scale = 0.5  # exp(0)=1, tanh(0)=0 => 0.5
        gauss = gauss / max(center_scale, eps)
        gauss = np.clip(gauss, 0.0, 1.0)

        # === 关键改动：不要反转！保持中心亮 ===
        if gauss.max() > 0:
            gauss = (gauss / gauss.max()) * 255.0
        heatmap = Image.fromarray(gauss.astype(np.uint8), mode='L')

        # --- mask：仅在四边形内贴 ---
        mask = Image.new("L", (img_size, img_size), 0)
        ImageDraw.Draw(mask).polygon(polygon, outline=255, fill=255)

        # 可选：调试——把边框画亮一点，方便确认区域（不会影响 paste 区域）
        # dbg = Image.fromarray(np.array(img_psd), 'L')
        # draw_dbg = ImageDraw.Draw(dbg)
        # draw_dbg.polygon(polygon, outline=200)
        # dbg.show()  # 或保存看看

        # --- 粘贴（覆盖方式：使用 mask）---
        # 注意：如果你希望“相加”而不是覆盖，可以先把 img_psd 转 ndarray 做叠加，再转回 PIL。
        img_psd.paste(heatmap, (0, 0), mask)

        return img_psd

    def transform_relative_points_to_image(self, rel_points, unit='meter'):
        """
        将若干相对坐标(以第一个点为原点、朝向为+X的局部系)转换为图像坐标。
        参数:
            rel_points: list/ndarray of shape (N,2)，每行是 [dx, dy]
            unit: 'pixel' 或 'meter'。若为 'meter'，会用 self.resolution 转为像素
        返回:
            img_points: list of (x_img, y_img) 整数像素坐标
        需要:
            self.point_info = (x1, y1, yaw_img)，即第一个点像素坐标和朝向(弧度)
        """
        if self.img_dist is None:
            print("Warning: point_info is None. Select two points first.")
            return None

        x1, y1, yaw = self.img_dist
        rel_points = np.asarray(rel_points, dtype=float)

        # 单位处理：米 -> 像素
        if unit == 'meter':
            rel_points = rel_points / float(self.resolution)  # [dx_px, dy_px]

        # 旋转
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s],
                      [s, c]], dtype=float)
        rotated = (R @ rel_points.T).T  # (N,2)

        # 平移到图像坐标
        img_xy = rotated + np.array([x1, y1], dtype=float)

        # 存一下并返回（转为 int 像素坐标更实用）
        img_points = [(int(round(x)), int(round(y))) for x, y in img_xy]
        return img_points


    def create_and_draw_image(self):
        # 创建一个400x400的空白图像，黑色背景
        blank_image = np.zeros((400, 400), dtype=np.uint8)
        img_psd = Image.fromarray(blank_image, mode='L')

        if self.img_dist:
            # 绘制目标点
            # cv2.circle(blank_image, self.img_dist, 2, 255, -1)
            slot_list = self.transform_relative_points_to_image(SLOT_POINTS)
            # 绘制高斯热斑
            self.generate_slot_gaussian_heatmap(img_psd, 400, slot_list)
            heat_map = np.array(img_psd)

        self.target_img = heat_map
        print('Target_img generated')
        cv2.imshow('1', heat_map)
        cv2.waitKey(1)

    def ego_to_image(self):
        ego_img_x, ego_img_y, _ = self.ego_img_pose
        ego_dist_x, ego_dist_y, ego_dist_yaw = self.ego_dist
        img_dist_x = ego_dist_x / self.resolution + ego_img_x
        img_dist_y = ego_dist_y / self.resolution + ego_img_y
        img_yaw = ego_dist_yaw
        self.img_dist = [int(img_dist_x), int(img_dist_y), img_yaw]

    def world_to_ego(self):
        world_dist_x, world_dist_y, world_dist_yaw = self.world_dist
        ego_world_x, ego_world_y, ego_world_yaw = self.world_ego_pose
        x_translated = world_dist_x - ego_world_x
        y_translated = world_dist_y - ego_world_y
        cos_yaw_pose = np.cos(-ego_world_yaw)
        sin_yaw_pose = np.sin(-ego_world_yaw)
        ego_dist_x = x_translated * cos_yaw_pose - y_translated * sin_yaw_pose
        ego_dist_y = x_translated * sin_yaw_pose + y_translated * cos_yaw_pose
        ego_dist_yaw = world_dist_yaw - ego_world_yaw
        self.ego_dist = [ego_dist_x, ego_dist_y, ego_dist_yaw]

    def ego_to_world(self):
        ego_dist_x, ego_dist_y, ego_dist_yaw = self.ego_dist
        ego_world_x, ego_world_y, ego_world_yaw = self.world_ego_pose
        world_dist_x = ego_world_x + ego_dist_x * np.cos(ego_world_yaw) - ego_dist_y * np.sin(ego_world_yaw)
        world_dist_y = ego_world_y + ego_dist_x * np.sin(ego_world_yaw) + ego_dist_y * np.cos(ego_world_yaw)
        world_dist_yaw = ego_dist_yaw + ego_world_yaw
        self.world_dist = [world_dist_x, world_dist_y, world_dist_yaw]
        print(f'ego_to_world result:{self.world_dist}')

    def image_to_ego(self):
        """
        使用 point_info=(x_img, y_img, yaw_img)：
        x_ego = (x_img - x_center) * resolution
        y_ego = (y_img - y_center) * resolution
        yaw_ego = yaw_img（图像中 0 指向 +x 方向，正向为逆时针；这里直接沿用）
        """
        if self.point_info is None:
            print("Warning: No point info available. Did you call 'extract_point_and_yaw'?")
            return None
        x_img, y_img, yaw_img = self.point_info
        ego_img_x, ego_img_y, _ = self.ego_img_pose
        x_ego = (x_img - ego_img_x) * self.resolution
        y_ego = (y_img - ego_img_y) * self.resolution
        self.ego_dist = [x_ego, y_ego, yaw_img]
        print(f'image_to_ego result:{self.ego_dist}')

    def new_image_coor_update(self):
        if self.world_dist is not None:
            self.world_to_ego()
            self.ego_to_image()

    def generate_target_map(self):
        if self.set_mode == 'odom':
            if self.world_dist is not None:
                self.world_to_ego()
                self.ego_to_image()
                self.create_and_draw_image()
        elif self.set_mode == 'tracking':
            if self.point_info is not None:
                self.img_dist = self.point_info[:2]
                self.create_and_draw_image()

    # ---------------- 新增：从两次点击中提取点与朝向 ----------------
    def _extract_point_and_yaw_from_clicks(self):
        """
        根据两次点击计算：
        - 目标点：第一点 (x1, y1)
        - 朝向：从第一点指向第二点的方向，yaw_img = atan2(y2 - y1, x2 - x1)
          说明：图像坐标 y 向下为正，这里直接使用该约定；与 image_to_ego 的坐标换算一致。
        """
        if len(self.clicks) < 2:
            return None
        (x1, y1), (x2, y2) = self.clicks[0], self.clicks[1]
        yaw_img = np.arctan2((y2 - y1), (x2 - x1))
        self.point = (int(x1), int(y1))
        self.point_info = (int(x1), int(y1), float(yaw_img))
        print(f"Selected P1={self.point}, P2=({int(x2)}, {int(y2)}), yaw_img={yaw_img:.3f} rad")
        return self.point_info
    # ----------------------------------------------------------

    def select_point_callback(self, event, x, y, flags, param):
        # 支持右键重置
        if event == cv2.EVENT_RBUTTONDOWN:
            self.clicks = []
            self.point = None
            self.point_info = None
            print("Reset selections.")
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            # 记录两次点击；超过两次则重新从第一点开始
            if len(self.clicks) == 2:
                self.clicks = []
            self.clicks.append((x, y))
            print(f"Clicked: {(x, y)}")

            if len(self.clicks) == 2:
                # 两点齐了：计算目标与朝向
                self._extract_point_and_yaw_from_clicks()
                if self.set_mode == 'odom':
                    # 图像 -> ego -> world，然后生成热图
                    self.image_to_ego()
                    if self.world_ego_pose is not None:
                        self.ego_to_world()
                    self.generate_target_map()
                else:
                    # tracking 模式直接画图
                    self.generate_target_map()

    def get_target_heatmap(self):
        self.generate_target_map()
        return self.target_img

    def get_target_world_coor(self):
        return self.world_dist

    def _draw_selection_preview(self, img):
        temp_img = img.copy()
        color = (0, 0, 255) if temp_img.ndim == 3 else 255
        if len(self.clicks) >= 1:
            cv2.circle(temp_img, tuple(map(int, self.clicks[0])), 3, color, -1)
        if len(self.clicks) == 2:
            cv2.arrowedLine(temp_img,
                            tuple(map(int, self.clicks[0])),
                            tuple(map(int, self.clicks[1])),
                            color, 2, tipLength=0.25)
        return temp_img

    def update(self, img, window_name='image'):
        self.window_name = window_name
        if not self.window_initialized:
            cv2.namedWindow(self.window_name)
            cv2.setMouseCallback(self.window_name, self.select_point_callback)
            self.window_initialized = True

        cv2.imshow(self.window_name, self._draw_selection_preview(img))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            return True
        return self.point_info is not None

    def run(self, img):
        while True:
            if self.update(img):
                break



def img_reader(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    return img

def save_test(img):
    root_dir = '/path/to/ParkingWorld/HOPE_GS_0317/HOPE_GS/src/inference/test'
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
    while True:
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(root_dir, f'{timestamp}.png')
        cv2.imwrite(save_path, img)
        time.sleep(1)

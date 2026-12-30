import sys
import time

import numpy as np
import torch
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))


from src.config.config_utils import BEVConfig, VehicleConfig
from src.reap_utils.heatmap_utils import HeatmapUtils



from src.agent.rl_agent.sac_agent import SACAgent
from src.agent.parking_agent import ParkingAgent
from src.reap_utils.camera_utils import CameraInfoParser, process_images
from src.reap_utils.planning_utils import EgoPlanningTask
from src.interface.interaction_interface import InteractionManager
from src.interface.data_interface import DataInterface
from src.inference.target_selection import PointExtractor
from sensor_msgs.msg import Image
from PIL import Image as PILImage
from message_filters import ApproximateTimeSynchronizer, Subscriber

import rospy
import yaml
import cv2
from cv_bridge import CvBridge

from nav_msgs.msg import Odometry
from tf.transformations import euler_from_quaternion
from std_msgs.msg import Bool, Float32MultiArray
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
import tf.transformations
import math

from fisheye_calibration.fisheye_undistort_node import setup_fisheye_undistorters

import torchvision

from src.config.configs import AgentConfig, EnvConfig
# from src.train.post_process import revised_action_func
# from src.config.config_utils import ScenarioCaseConfig

# from src.inference.target_map import TargetMap


E2E_MODEL_PATH = "/path/to/ParkingWorld/pretrained_model/e2e/SAC_11699_disturb.pt"  # TODO
# GRID_MAP_PATH = "/path/to/ParkingWorld/scene/real_vehicle/2025-01-11-12-20-22/ret/grid_map.yaml"
PUB_BEV_GT = False # 是否发布BEV_GT
# 默认按实车：订阅 VEHICLE_PINHOLE_IMAGE_TOPICS（sensor_msgs/Image）；仿真请改为 True（订阅 /CAM_* Image）
SIM_INFERENCE = False

# 实车针孔虚拟相机（顺序对应 CAM_FRONT, CAM_BACK, CAM_LEFT, CAM_RIGHT）
VEHICLE_PINHOLE_IMAGE_TOPICS = (
    "/driver/pinhole_vitual/front",
    "/driver/pinhole_vitual/back",
    "/driver/pinhole_vitual/left",
    "/driver/pinhole_vitual/right",
)

# 须与 inference/camera_para_four.json 内参所在分辨率一致（本项目 fx,cy 等按 480×270 填写）。
# 实车相机已确认为 1920×1080：缩放到 (480,270) 与当年 width//4×height//4 数值完全一致（四等分）。
# 仍写死为 480×270 而非 //4，避免下游驱动若改为其它分辨率时静默错配。
VEHICLE_CALIB_PIL_W, VEHICLE_CALIB_PIL_H = 480, 270

class ROSInterface:
    def __init__(self):
        rospy.init_node("inference_HOPE_sac", anonymous=True)

        self.gt_occ = None
        self.ego_pos_2d = None
        self.dest_pos_2d = None
        self.ego_pos_3d = None
        self.dest_pos_3d = None

        self.cv_bev_image = None

        self.bridge = CvBridge()
        self.target_gt = None

        self.pil_images = {
            "CAM_FRONT": None,  # PIL Image 480 * 270
            "CAM_BACK": None,
            "CAM_LEFT": None,
            "CAM_RIGHT": None
        }

        self.start_planning_once = False

        if SIM_INFERENCE:
            subscribers = [Subscriber(f'/{key}', Image) for key in self.pil_images.keys()]
            print(self.pil_images.keys())
        else:
            subscribers = [Subscriber(tp, Image) for tp in VEHICLE_PINHOLE_IMAGE_TOPICS]
        sync = ApproximateTimeSynchronizer(subscribers, queue_size=10, slop=0.1)
        sync.registerCallback(self.set_images)

        # rospy.Subscriber('/Odometry', Odometry, self.set_ego)
        rospy.Subscriber('/localization', Odometry, self.localization_callback)


        rospy.Subscriber('/e2e_parking/set_target_point', Bool, self.set_target)

        rospy.Subscriber('/e2e_parking/start_planning', Bool, self.start_planner)

        rospy.Subscriber(f'/bev_gt', Image, self.set_bev_gt)

        rospy.Subscriber(f'/target', Image, self.set_target_gt)

        # 创建 ROS 发布者
        self.traj_pub = rospy.Publisher('/e2e_traj_pred_topic', Path, queue_size=10)
        self.traj_map_pub = rospy.Publisher('/e2e_traj_pred_topic_in_map', Path, queue_size=10)

        self.bev_publisher = rospy.Publisher(f'/bev_gt', Image, queue_size=1)
        self.action_publisher = rospy.Publisher('/action', Float32MultiArray, queue_size=10)


        # BEV地图加载
        # self.occupied_map, self.origin, self.resolution = self.load_grid_map(GRID_MAP_PATH)

        # 实车使用针孔虚拟图时无需鱼眼去畸变节点；仅仿真旧链路需要时可打开
        if SIM_INFERENCE:
            setup_fisheye_undistorters()

        # self.target_map_obj = TargetMap()

    def set_target_gt(self, msg):
        self.target_gt = self.bridge.imgmsg_to_cv2(msg, "mono8")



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

    def start_planner(self, msg):
        self.start_planning_once = True  # 规划一次轨迹


    def set_target(self, msg):
        if not msg.data:
            return
        self.dest_pos_2d = self.ego_pos_2d.copy()
        self.dest_pos_3d = self.ego_pos_3d.copy()
        rospy.loginfo(f'Dest Position X: "{self.dest_pos_2d[0]}", Y: "{self.dest_pos_2d[1]}", Yaw: "{self.dest_pos_2d[2] * 57.3}"')

    def localization_callback(self, msg):
        self.set_ego(msg)
        if PUB_BEV_GT:
            self.odometry_callback(msg)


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


    def set_images(self, *msgs):
        fisheye_images = msgs
        # print(fisheye_images[0])

        for idx, tag in enumerate(["CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT"]):
            # 仿真 / 实车均为原始 Image → bgr8（实车为 pinhole virtual，非 compressed）
            cv_image = self.bridge.imgmsg_to_cv2(fisheye_images[idx], "bgr8")

            height, width = cv_image.shape[:2]
            if SIM_INFERENCE:
                new_size = (width // 1, height // 1)
                cv_image = cv2.resize(cv_image, new_size, interpolation=cv2.INTER_AREA)
            else:
                cv_image = cv2.resize(
                    cv_image,
                    (VEHICLE_CALIB_PIL_W, VEHICLE_CALIB_PIL_H),
                    interpolation=cv2.INTER_AREA,
                )

            cv_image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

            self.pil_images[tag] = PILImage.fromarray(cv_image_rgb)


    def get_pil_image(self):
        return self.pil_images

    def images_ready(self):
        """四路相机均已收到同步回调后才可为 True；否则 process_images 会因 PIL 为 None 报错。"""
        return all(self.pil_images[k] is not None for k in self.pil_images)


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

    def publish_trajectory(self, trajectory, ego_pose):
        """
        Publish trajectory in ego and world coordinates.

        Args:
            trajectory (list of tuple): [(x, y, heading), ...], heading in radians.
            ego_pose (tuple): (x, y, heading) of the ego vehicle in world coordinates.
        """
        # Convert to Path in ego coordinates
        traj_path = self.trajectory_to_path(trajectory, frame_id="base_link")
        self.traj_pub.publish(traj_path)

        # Transform to world coordinates
        world_trajectory = self.transform_to_world(trajectory, ego_pose)

        # Convert to Path in world coordinates
        world_path = self.trajectory_to_path(world_trajectory, frame_id="map")
        self.traj_map_pub.publish(world_path)





class PlannerNode:
    def __init__(self, agent_config: AgentConfig, env_config: EnvConfig, e2e_model_path, use_dropout=False):
        np.random.seed(agent_config.seed)
        torch.manual_seed(agent_config.seed)

        self.e2e_model_path = e2e_model_path
        self.use_dropout = use_dropout

        self.agent_config = agent_config
        self.env_config = env_config

        self.ros_interface = ROSInterface()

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

        self.data_interface_obj = DataInterface(agent_cfg=agent_cfg)

        self.interaction_obj = InteractionManager(vehicle_cfg=agent_cfg.vehicle, bev_cfg=agent_cfg.bev, data_interface_obj=self.data_interface_obj)

        self.target_interface = PointExtractor(bev_cfg=self.agent_config.bev, set_mode='odom')

        self.heatmap_utils = HeatmapUtils(bev_cfg=self.agent_config.bev)


        self.LUT_BLUE = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            self.LUT_BLUE[i, :, :] = [255, i, i]  # BGR 格式
        self.LUT_GREEN = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            self.LUT_GREEN[i, :, :] = [i, 255, i]  # BGR 格式
        self.LUT_RED = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            self.LUT_RED[i, :, :] = [i, i, 255]  # BGR 格式

        self.first_time = True

        # self.scenario_case = ScenarioCaseConfig()
        self.target_torch_image = None
        self.last_action = None
        self.last_psd_head = None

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

    def set_target_torch_img(self, target_heatmap):
        target_input_heatmap_pil = PILImage.fromarray(target_heatmap)
        target_input_torch_image = torchvision.transforms.ToTensor()(target_input_heatmap_pil)
        self.target_torch_image = target_input_torch_image


    def run(self):
        while not rospy.is_shutdown():

            # if not self.ros_interface.start_planning_once:
            #     continue

            if not self.ros_interface.images_ready():
                rospy.loginfo_throttle(
                    5.0,
                    "Waiting for synced cameras (SIM_INFERENCE=%s). "
                    "Sim: /CAM_* Image; vehicle: %s",
                    SIM_INFERENCE,
                    str(VEHICLE_PINHOLE_IMAGE_TOPICS),
                )
                rospy.sleep(0.02)
                continue

            process_camera = process_images(self.camera_info_obj, self.ros_interface.get_pil_image(), self.env_config.simulator.camera_list)
            ego_pos_2d = self.ros_interface.get_ego_pos_2d()

            if not self.first_time and self.last_action is not None and self.last_psd_head is not None:
                # target_predict_from_action = self.ego_planning_agent.update_target_image(self.scenario_case,
                #                                                                           self.last_psd_head, self.last_action,
                #                                                                           self.agent_config.bev.bev_grid_per_meter)
                # target_input_heatmap_cv_tracking = cv2.cvtColor(
                #     np.uint8(255 * target_predict_from_action.squeeze().cpu().detach().numpy()),
                #     cv2.COLOR_GRAY2BGR)
                # target_input_heatmap_cv_tracking = np.uint8(255 * target_predict_from_action.squeeze().cpu().detach().numpy())

                target_heat_map = self.target_interface.get_target_heatmap()
                target_heat_map_inverse = cv2.bitwise_not(target_heat_map)
                self.set_target_torch_img(target_heat_map_inverse)

                # self.set_target_torch_img(target_input_heatmap_cv_tracking)
                # target_input_heatmap_cv = np.uint8(255 * target_input_heatmap_cv_tracking)
                cv2.imshow("target_input_heatmap", target_heat_map_inverse)
                cv2.waitKey(1)


            if self.first_time:
                target_heatmap = np.ones((self.agent_config.bev.bev_image_size,
                                                self.agent_config.bev.bev_image_size), dtype=np.float32) * 255
                self.set_target_torch_img(target_heatmap)


            obs = {
                "img_e2e": process_camera["images"].unsqueeze(0),
                "intrinsics": process_camera["intrinsics"].unsqueeze(0),
                "extrinsics": process_camera["extrinsics"].unsqueeze(0),
                "target_disturb": self.target_torch_image.unsqueeze(0) if self.target_torch_image is not None else None,
                # 'target':None,
                # 'target_disturb':None
            }

            FIX_ACTION = False
            action, log_prob, action_source, perception_info = self.parking_agent.get_parking_action(obs, use_rs=False, use_mean_action=FIX_ACTION)
            occ_head = perception_info['occ_decoder_map']
            psd_head = perception_info['psd_decoder_map']
            target_slot_pred = perception_info['target_decoder_map']
            # if self.agent_config.action.use_revise_action:
            #     action = revised_action_func(self.agent_config, self.agent_config.action, occ_map_near_field, action)

            if not self.first_time:
                self.last_action = action
                self.last_psd_head = psd_head

            print("action: ", action)


            self.interaction_obj.interaction(perception_info, action)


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


            if self.first_time:
                self.target_interface.run(merged_image)
                target_heat_map = self.target_interface.get_target_heatmap()
                self.set_target_torch_img(target_heat_map)
                self.first_time = False
                continue

            if PUB_BEV_GT:
                bev_gt = self.ros_interface.get_bev_gt()
                if bev_gt is not None:
                    cv2.imshow('bev_gt', bev_gt)
                    cv2.waitKey(1)

            if not self.first_time:
                trajectory = self.ego_planning_agent.get_trajectory(action)

                action_msg = Float32MultiArray()
                action_msg.data = action.tolist()
                self.ros_interface.action_publisher.publish(action_msg)
                print('action published')
                # self.ros_interface.publish_trajectory(trajectory, ego_pos_2d)

                predict_target_image = self.data_interface_obj.get_vis_predict_target_image()
                # cv2.imshow('predict_target_image', predict_target_image)
                # cv2.waitKey(1)

                red_mapped_target_image = cv2.LUT(predict_target_image, self.LUT_RED)
                merged_image = cv2.addWeighted(merged_image, 0.5, red_mapped_target_image, 0.5, 0)
                inverse_target = cv2.bitwise_not(target_heat_map)
                inverse_rgb = cv2.cvtColor(inverse_target, cv2.COLOR_GRAY2BGR)
                test_img = cv2.addWeighted(green_mapped_psd_image, 0.5, inverse_rgb, 0.5, 0)
                cv2.imshow('test', test_img)
                cv2.waitKey(1)

            cv2.imshow('Merged Image', merged_image)
            cv2.waitKey(1)


            # time.sleep(1)


            # bev_predict = self._parser_predict_occ_image(occ_head)
            # if bev_predict is not None:
            #     cv2.imshow('bev_predict', bev_predict)
            #     cv2.waitKey(1)


            # self.ros_interface.start_planning_once = False
            print("finish planning")


if __name__=="__main__":
    use_dropout = False
    agent_cfg = AgentConfig()
    env_cfg = EnvConfig()


    planner_obj = PlannerNode(agent_cfg, env_cfg, E2E_MODEL_PATH, use_dropout=use_dropout)
    planner_obj.run()
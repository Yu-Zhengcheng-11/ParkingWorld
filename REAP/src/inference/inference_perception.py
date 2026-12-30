import sys
import os

_REAP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REAP_ROOT not in sys.path:
    sys.path.insert(0, _REAP_ROOT)

import numpy as np
import torch

from src.config.config_utils import EnvConfig
from src.reap_utils.camera_utils import CameraInfoParser, process_images
from src.reap_utils.image_utils import ImageItem, ComposeImage
from sensor_msgs.msg import Image
from PIL import Image as PILImage
from message_filters import ApproximateTimeSynchronizer, Subscriber
import torch.nn as nn

import rospy
import yaml
import cv2
from cv_bridge import CvBridge


from tf.transformations import euler_from_quaternion


import torchvision

from src.config.configs import AgentConfig

# from src.inference.target_map import TargetMap


from src.model.perception.perception_actor import PerceptionModel

from collections import OrderedDict

# False=实车：VEHICLE_PINHOLE_IMAGE_TOPICS；True=仿真：/CAM_* sensor_msgs/Image
SIM_INFERENCE = False

# 与 inference/camera_para_four.json 一致（缩到此分辨率再喂 process_images）
VEHICLE_CALIB_PIL_W, VEHICLE_CALIB_PIL_H = 480, 270

# 实车针孔虚拟相机（与 inference_HOPE_sac.py 一致）
VEHICLE_PINHOLE_IMAGE_TOPICS = (
    "/driver/pinhole_vitual/front",
    "/driver/pinhole_vitual/back",
    "/driver/pinhole_vitual/left",
    "/driver/pinhole_vitual/right",
)


class ROSInterface:
    def __init__(self):
        rospy.init_node("inference_perception", anonymous=True)

        self.gt_occ = None
        self.ego_pos_2d = None
        self.dest_pos_2d = None
        self.ego_pos_3d = None
        self.dest_pos_3d = None

        self.cv_bev_image = None

        self.bridge = CvBridge()

        self.pil_images = {
            "CAM_FRONT": None,  # PIL Image 480 * 270
            "CAM_BACK": None,
            "CAM_LEFT": None,
            "CAM_RIGHT": None
        }

        self.start_planning_once = False

        if SIM_INFERENCE:
            subscribers = [Subscriber(f'/CAM_{tag}', Image) for tag in ['FRONT', 'BACK', 'LEFT', 'RIGHT']]
        else:
            subscribers = [Subscriber(tp, Image) for tp in VEHICLE_PINHOLE_IMAGE_TOPICS]
        sync = ApproximateTimeSynchronizer(subscribers, queue_size=10, slop=0.1)
        sync.registerCallback(self.set_images)

        mode = "sim /CAM_* Image" if SIM_INFERENCE else "vehicle pinhole_virtual"
        rospy.loginfo("inference_perception camera mode: %s topics=%s", mode, str(VEHICLE_PINHOLE_IMAGE_TOPICS))

        # BEV地图加载
        # self.occupied_map, self.origin, self.resolution = self.load_grid_map(GRID_MAP_PATH)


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
        for idx, tag in enumerate(["CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT"]):
            if SIM_INFERENCE:
                cv_image = self.bridge.imgmsg_to_cv2(msgs[idx], "bgr8")
                height, width = cv_image.shape[:2]
                cv_image = cv2.resize(cv_image, (width, height), interpolation=cv2.INTER_AREA)
            else:
                cv_image = self.bridge.imgmsg_to_cv2(msgs[idx], "bgr8")
                cv_image = cv2.resize(
                    cv_image,
                    (VEHICLE_CALIB_PIL_W, VEHICLE_CALIB_PIL_H),
                    interpolation=cv2.INTER_AREA,
                )

            cv_image_rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

            self.pil_images[tag] = PILImage.fromarray(cv_image_rgb)

    def images_ready(self):
        return all(self.pil_images[k] is not None for k in self.pil_images)

    def get_pil_image(self):
        return self.pil_images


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



class PerceptionNode:
    def __init__(self, agent_cfg: AgentConfig, env_cfg: EnvConfig, perception_model_path, use_dropout=False):
        self.agent_cfg = agent_cfg
        self.env_cfg = env_cfg
        self.use_dropout = use_dropout

        self.ros_interface = ROSInterface()

        if SIM_INFERENCE:
            cam_dir = os.path.join(self.env_cfg.simulator.simulator_path, "render_gs")
            self.camera_info_obj = CameraInfoParser(cam_dir, self.env_cfg.simulator.camera_file_name)
        else:
            self.camera_info_obj = CameraInfoParser(
                os.path.join(agent_cfg.project_dir, "src", "inference"),
                "camera_para_four.json",
            )

        self.perception_model = PerceptionModel(agent_cfg=self.agent_cfg, use_dropout=False).to("cuda")

        self.load_perception_model(perception_model_path)


    def load_perception_model(self, checkpoint_path: str = None, require_grad=True) -> None:
        if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
            print("Can't find checkpoint path: {}".format(checkpoint_path))
            return

        perception_checkpoint = torch.load(checkpoint_path, map_location=self.agent_cfg.device)

        self.load_model(self.perception_model, "perception_model", perception_checkpoint, require_grad=require_grad)


    def load_model(self, model: nn.Module, model_name, checkpoint = None, checkpoint_path: str = None, require_grad=True) -> bool:
        load_flag = False

        if checkpoint is None:
            if checkpoint_path is None or checkpoint_path == "" or not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"Can't find checkpoint path: {checkpoint_path}")


            checkpoint = torch.load(checkpoint_path, map_location=self.agent_cfg.device)

        model_state_dict = OrderedDict(
            [(k.replace('{}.'.format(model_name), ''), v) for k, v in checkpoint['state_dict'].items() if
             k.find(model_name) != -1])

        model_state_dict = OrderedDict({item: model_state_dict[item] for item in model_state_dict if item.find("bev_head") == -1})

        if len(model_state_dict) > 0:
            load_flag = True

        if load_flag:
            model.load_state_dict(model_state_dict, strict=False)

            for params in model.parameters():
                if params.requires_grad:
                    params.requires_grad = require_grad

        return load_flag



    def _parser_predict_occ_image(self, pred_occ_2d):
        predict_bev_image = None
        if pred_occ_2d is not None:
            predict_bev_image = torch.argmax(pred_occ_2d[0:1], dim=1).cpu().numpy().squeeze() * 255
            predict_bev_image = predict_bev_image.astype(np.uint8)
            predict_bev_image = cv2.cvtColor(predict_bev_image, cv2.COLOR_GRAY2BGR)
        return predict_bev_image


    def set_target_torch_img(self, target_heatmap):
        target_input_heatmap_pil = PILImage.fromarray(target_heatmap)
        target_input_torch_image = torchvision.transforms.ToTensor()(target_input_heatmap_pil)
        self.target_torch_image = target_input_torch_image

    def run(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            if not self.ros_interface.images_ready():
                rospy.loginfo_throttle(
                    5.0,
                    "Waiting for synced cameras (SIM_INFERENCE=%s). vehicle topics: %s",
                    SIM_INFERENCE,
                    str(VEHICLE_PINHOLE_IMAGE_TOPICS),
                )
                rate.sleep()
                continue
            image_dict = self.ros_interface.get_pil_image()
            process_camera = process_images(self.camera_info_obj, image_dict, self.env_cfg.simulator.camera_list)

            obs = {
                "img_e2e": process_camera["images"].unsqueeze(0),
                "intrinsics": process_camera["intrinsics"].unsqueeze(0),
                "extrinsics": process_camera["extrinsics"].unsqueeze(0),
            }

            perception_basic_info = self.perception_model(obs)

            perception_info = {
                "occ_decoder_map": perception_basic_info["occ_decoder_map"],
                "psd_decoder_map": perception_basic_info["psd_decoder_map"],
            }

            psd_img = perception_info["psd_decoder_map"].detach().cpu().numpy()[0, 0]
            occ_img = perception_info["occ_decoder_map"].detach().cpu().numpy()[0, 0]

            composed_image = {
                "occ": ImageItem(tag="occ", color="raw", weight=0.3, image_raw=np.uint8(255 * occ_img)),
                "psd": ImageItem(tag="psd", color="green", weight=0.3, image_raw=np.uint8(255 * psd_img)),
                "ego": ImageItem(tag="ego", color="raw", weight=0.3)
            }
            predict_compose_obj = ComposeImage(self.env_cfg.simulator.vehicle, composed_image, bev_image_size=self.agent_cfg.bev.bev_image_size, bev_resolution=self.agent_cfg.bev.bev_resolution)


            # cv2.imshow("psd_decoder_map", psd_img)
            # cv2.waitKey(1)
            #
            # cv2.imshow("occ_decoder_map", occ_img)
            # cv2.waitKey(1)

            cv2.imshow("compose_img", predict_compose_obj.composed_image)
            cv2.waitKey(1)

if __name__=="__main__":
    agent_cfg = AgentConfig()
    env_cfg = EnvConfig()
    use_dropout = False

    PERCEPTION_MODEL_PATH = "/path/to/ParkingWorld/pretrained_model/perception/pretrained_actor_perception_domain_adaptation.ckpt"
    perception_obj = PerceptionNode(agent_cfg, env_cfg, PERCEPTION_MODEL_PATH, use_dropout=use_dropout)
    perception_obj.run()

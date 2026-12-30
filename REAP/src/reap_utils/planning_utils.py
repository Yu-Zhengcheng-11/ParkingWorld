import numpy as np

import cv2

import torch
import random

from src.config.config_utils import ActionConfig, VehicleConfig, EnvConfig
from src.reap_utils.vehicle_utils import Vehicle, State


class EgoPlanningTask:
    def __init__(self, action_cfg: ActionConfig, vehicle_cfg: VehicleConfig):
        self.action_cfg = action_cfg
        self.vehicle_cfg = vehicle_cfg

        self.vehicle = Vehicle(wheel_base=self.vehicle_cfg.wheel_base,
                               step_len=self.action_cfg.step_length,
                               speed_range=self.action_cfg.valid_speed,
                               angle_range=self.action_cfg.valid_steer
                               )


    def get_next_ego_pose(self, action):
        ego_pose = State(vehicle_set_cfg=self.vehicle_cfg.vehicle_set, raw_state=(0.0, 0.0, 0.0))
        for _ in range(self.action_cfg.num_step):
            ego_pose = self.vehicle.kinetic_model.step(ego_pose, action)
        return ego_pose

    def get_trajectory(self, action, trajectory=None):
        if trajectory is None:
            trajectory = [(0.0, 0.0, 0.0)]
        for _ in range(self.action_cfg.num_step):
            trajectory.extend(self.vehicle.kinetic_model.generate_trajectory(State(vehicle_set_cfg=self.vehicle_cfg.vehicle_set,
                                                                                   raw_state=trajectory[-1]), action))
        return trajectory

    def update_target_image(self, env_config: EnvConfig, image, action, bev_grid_per_meter):
        image_process = image.squeeze().detach().cpu().numpy()
        ego_pose = self.get_next_ego_pose(action).get_pos()
        new_image_raw = self.transform_image(env_config, image_process, ego_pose, bev_grid_per_meter=bev_grid_per_meter)
        new_image = torch.tensor(new_image_raw).unsqueeze(0).unsqueeze(0).cuda()
        return new_image

    def transform_image(self, env_config: EnvConfig, image, ego_pose, bev_grid_per_meter):
        # 获取图像的高度和宽度
        height, width = image.shape[:2]

        # 提取 ego_pose 中的信息
        x, y, angle = ego_pose

        if env_config.predicting_tracking_disturb:
            x += random.uniform(-1, 1) * env_config.tracking_disturb_x
            y += random.uniform(-1, 1) * env_config.tracking_disturb_y
            angle += np.deg2rad(random.uniform(-1, 1) * env_config.tracking_disturb_yaw)

        # 将 x 和 y 转换为像素坐标，并取反（因为图像变化与车辆变化相反）
        x_pixel = int(-x * bev_grid_per_meter)
        y_pixel = int(-y * bev_grid_per_meter)

        # 将角度从弧度制转换为角度制，不取反（车辆坐标系与opencv旋转方向相同：图像坐标系与车辆坐标系旋转方向相反, 图像坐标系与opencv旋转方向相反（opencv逆时针旋转为正向，图像坐标系顺时针旋转为正向））
        angle_deg = np.degrees(angle)

        # 计算旋转中心
        center = (width // 2, height // 2)

        # 获取旋转矩阵
        rotation_matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

        # 更新旋转矩阵以包含平移
        rotation_matrix[0, 2] += x_pixel
        rotation_matrix[1, 2] += y_pixel

        transformed_image = cv2.warpAffine(image, rotation_matrix, (width, height),
                                           borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=(1, 1, 1))

        return transformed_image


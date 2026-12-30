from src.config.config_utils import ActionConfig, VehicleConfig
from src.reap_utils.vehicle_utils import State3D, get_ego_pose_from_wheels, matrix_to_pose

from src.reap_utils.planning_utils import EgoPlanningTask

import yaml

import numpy as np
import cv2
import os


class Motion3D:
    def __init__(self, action_cfg: ActionConfig, vehicle_cfg: VehicleConfig, grid_map_path, grid_map_type="default"):
        self.action_cfg = action_cfg
        self.vehicle_cfg = vehicle_cfg
        self.grid_map_path = grid_map_path
        self.grid_map_type = grid_map_type
        self.ego_planning_obj = EgoPlanningTask(action_cfg=self.action_cfg, vehicle_cfg=self.vehicle_cfg)

        self.resolution, self.x_min, self.y_min, self.ele_map = self.init()

    def init(self):

        elevation_map_path = os.path.join(self.grid_map_path, "elevation_map.png")
        elevation_map_info_path = os.path.join(self.grid_map_path, "elevation_map_info.yaml")

        if self.grid_map_type == "default":
            grid_config_yaml = os.path.join(self.grid_map_path, "grid_map.yaml")
            resolution, x_min, y_min = self.get_ramp_map(grid_config_yaml) if self.grid_map_type == "default" else self.get_special_ramp_map(grid_config_yaml)
        else:
            grid_config_yaml = os.path.join(self.grid_map_path, "projected_image.yaml")
            resolution, x_min, y_min = self.get_special_ramp_map(grid_config_yaml)

        ele_map_raw = cv2.imread(elevation_map_path)[..., 0] / 255.0

        # cv2.imshow("test", ele_map_raw)
        # cv2.waitKey(0)

        with open(elevation_map_info_path, "r") as f:
            ele_map_info = yaml.load(f, Loader=yaml.FullLoader)

        low_threshold, high_threshold = ele_map_info["low_threshold"], ele_map_info["high_threshold"]

        ele_map = self.denormalize(ele_map_raw, low_threshold, high_threshold)


        return resolution, x_min, y_min, ele_map


    def get_next_state(self, cur_state):
        import time

        t1 =  time.time()
        # 上一帧车辆位姿
        cur_ego_mat = cur_state.mat

        # action -> 三维位姿态变换
        # action_trans_mat = self.get_action_trans_mat(action)

        # 上一帧 -> 当前车辆位姿
        predict_next_ego_mat = cur_ego_mat

        t2 =  time.time()

        # 当前车辆位姿 -> 当前车辆接地点
        predict_vehicle_wheel_points = self.get_vehicle_wheel_points(predict_next_ego_mat)

        t3 =  time.time()

        # 结合高程修正接地点
        revise_vehicle_wheel_point = self.revise_vehicle_wheel_point_func(predict_vehicle_wheel_points, self.grid_map_path)

        t4 =  time.time()

        # 根据修正的接地点反推车辆三维状态
        revised_next_ego_mat = self.update_next_ego_matrix(revise_vehicle_wheel_point)

        t5 = time.time()
        # print("ttt: ", 1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3), " ", 1000 * (t5 - t4))


        return revised_next_ego_mat

    def get_current_revised_state(self, cur_state):
        return self.get_next_state(cur_state)

    def get_current_revised_state_from_2d_pose(self, pose_2d):
        return self.get_current_revised_state(State3D(vehicle_set_cfg=self.vehicle_cfg.vehicle_set,
                                                      xyz=(pose_2d[0], pose_2d[1], 0.),
                                                      rpy=(0., 0., pose_2d[2])))


    def get_action_trans_mat(self, action):
        ego_pose = self.ego_planning_obj.get_next_ego_pose(action)
        action_trans_state = State3D(vehicle_set_cfg=self.vehicle_cfg.vehicle_set,
                                     xyz=(ego_pose.loc.x, ego_pose.loc.y, 0), rpy=(0., 0., ego_pose.heading))
        action_trans_mat = action_trans_state.mat

        return action_trans_mat

    def get_vehicle_wheel_points(self, predict_ego_mat):
        trans, rpy = matrix_to_pose(predict_ego_mat)
        predict_state_3d = State3D(vehicle_set_cfg=self.vehicle_cfg.vehicle_set, xyz=trans, rpy=rpy)
        predict_vehicle_wheel_points = predict_state_3d.create_front_rear_wheel(np.array(self.vehicle_cfg.vehicle_set.front_rear_wheel_3d))
        return predict_vehicle_wheel_points

    def revise_vehicle_wheel_point_func(self, predict_vehicle_wheel_point, grid_map_path):

        WHEEL_WINDOW_SIZE = 4

        x = ((predict_vehicle_wheel_point[:, 0] - np.array(self.x_min)) / self.resolution).astype(int)
        y = ((predict_vehicle_wheel_point[:, 1] - np.array(self.y_min)) / self.resolution).astype(int)
        vehicle_wheel_point_in_image = np.stack(([x], [y]), axis=-1).squeeze()

        elevations = []
        for point in vehicle_wheel_point_in_image:
            x, y = point  # 提取 x 和 y 坐标

            # 检查是否在有效范围内
            if 0 <= y < self.ele_map.shape[0] and 0 <= x < self.ele_map.shape[1]:
                slide_window = []
                for x_item in range(x - WHEEL_WINDOW_SIZE, x + WHEEL_WINDOW_SIZE):
                    for y_item in range(y - WHEEL_WINDOW_SIZE, y + WHEEL_WINDOW_SIZE):
                        if self.ele_map[y_item, x_item] != -1:
                            slide_window.append(self.ele_map[y_item, x_item])

                elevation = np.median(slide_window) if len(slide_window) > 0 else -1
                elevations.append(elevation)
            else:
                print(f"Point ({x}, {y}) is out of bounds.")
                elevations.append(None)  # 如果超出范围，添加 None 或其他默认值

        revise_vehicle_wheel_point = np.concatenate([predict_vehicle_wheel_point[..., :2], np.array(elevations)[:, np.newaxis]], axis=1)

        # t5 = time.time()
        # print("ttt: ", 1000 * (t31 - t3), " ", 1000 * (t32 - t31), " ", 1000 * (t33 - t32), " ", 1000 * (t4 - t33))

        return revise_vehicle_wheel_point

    def update_next_ego_matrix(self, revise_vehicle_wheel_point):
        revised_translation, revised_rpy = get_ego_pose_from_wheels(revise_vehicle_wheel_point)
        revised_state = State3D(vehicle_set_cfg=self.vehicle_cfg.vehicle_set,
                                xyz=revised_translation, rpy=revised_rpy)
        return revised_state

    def get_ramp_map(self, grid_config_yaml):
        with open(grid_config_yaml, "r") as f:
            yaml_grid = yaml.load(f, Loader=yaml.FullLoader)

        resolution = yaml_grid["resolution"]
        x_min, y_min, _ = yaml_grid["origin"]
        # x_max, y_max, _ = yaml_grid["max"]

        return resolution, x_min, y_min

    def get_special_ramp_map(self, grid_config_yaml):
        with open(grid_config_yaml, "r") as f:
            yaml_grid = yaml.load(f, Loader=yaml.FullLoader)

        resolution = yaml_grid["resolution"]["x"]
        x_min, y_min = yaml_grid["origin"]["x"], yaml_grid["origin"]["y"]

        return resolution, x_min, y_min

    def denormalize(self, raw_data, original_min, original_max):
        denormalized_data = raw_data * (original_max - original_min) + original_min
        return denormalized_data

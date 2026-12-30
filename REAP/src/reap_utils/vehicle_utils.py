from enum import Enum
import copy

import numpy as np
from shapely.geometry import Point, LinearRing
from shapely.affinity import affine_transform
from typing import List, Tuple

from scipy.spatial.transform import Rotation as R

import cv2

from src.config.config_utils import VehicleConfig, VehicleSetConfig


def get_ego_image_utils(vehicle_cfg: VehicleConfig, bev_image_size, bev_resolution, border_extend=0):
    image_height, image_width = bev_image_size, bev_image_size  # 图像的高度和宽度
    L, W = vehicle_cfg.length / bev_resolution, vehicle_cfg.width / bev_resolution  # 矩形沿X轴和Y轴的长度

    extend_pixel = border_extend / bev_resolution

    image = np.ones((image_height, image_width, 3), dtype=np.uint8) * 255
    top_left_x = (image_width - L) / 2 + (vehicle_cfg.length / 2 - vehicle_cfg.rear_hang) / bev_resolution
    top_left_y = (image_height - W) / 2
    bottom_right_x = top_left_x + L
    bottom_right_y = top_left_y + W
    cv2.rectangle(image, (round(top_left_x - extend_pixel), round(top_left_y - extend_pixel)),
                  (round(bottom_right_x + extend_pixel), round(bottom_right_y + extend_pixel)), (0, 0, 0), -1)

    return image




class Status(Enum):
    PARKING_STAGE = 1
    ARRIVED = 2
    COLLIDED = 3
    OUTBOUND = 4
    OUTTIME = 5
    LONG_TIME_STUCK = 6


class State:
    def __init__(self, vehicle_set_cfg: VehicleSetConfig, raw_state: tuple):
        self.vehicle_set_cfg = vehicle_set_cfg
        self.loc: Point = Point(raw_state[:2])
        self.heading: float = raw_state[2]
        if len(raw_state) == 3:
            self.speed: float = 0
            self.steering: float = 0
        else:
            self.speed: float = raw_state[3]
            self.steering: float = raw_state[4]

    def reset_state(self, xyyaw=(0, 0, 0)):
        self.loc = Point(xyyaw[0], xyyaw[1])
        self.heading = xyyaw[2]

    def create_box(self, use_vehicle_box="normal", translation_distance=0.) -> LinearRing:
        mat = self.get_2d_matrix()

        bbox = LinearRing(self.vehicle_set_cfg.vehicle_box)
        if use_vehicle_box == "normal":
            bbox = LinearRing(self.vehicle_set_cfg.vehicle_box)
        elif use_vehicle_box == "thin":
            bbox = LinearRing(self.vehicle_set_cfg.vehicle_box_backbone)
        elif use_vehicle_box == "long":
            bbox = LinearRing(self.vehicle_set_cfg.vehicle_box_long)
        elif use_vehicle_box == "front_rear":
            bbox = LinearRing(self.vehicle_set_cfg.front_rear_wheel)
        elif use_vehicle_box == "use_tyre_rear_left":
            bbox = LinearRing(self.vehicle_set_cfg.tyre_rear_left)
        elif use_vehicle_box == "use_tyre_rear_right":
            bbox = LinearRing(self.vehicle_set_cfg.tyre_rear_right)
        elif use_vehicle_box == "use_tyre_front_left":
            bbox = LinearRing(self.vehicle_set_cfg.tyre_front_left)
        elif use_vehicle_box == "use_tyre_front_right":
            bbox = LinearRing(self.vehicle_set_cfg.tyre_front_right)


        if translation_distance != 0:
            mat = self.get_vertical_translation_matrix(mat, translation_distance)

        return affine_transform(bbox, mat)

    def create_general_box(self, bbox: List):
        mat = self.get_2d_matrix()
        trans_box = affine_transform(LinearRing(bbox), mat)
        return list(trans_box.coords)


    def get_2d_matrix(self):
        cos_theta = np.cos(self.heading)
        sin_theta = np.sin(self.heading)
        mat = [cos_theta, -sin_theta, sin_theta, cos_theta, self.loc.x, self.loc.y]
        return mat

    def get_homo_2d_matrix_np(self):
        x_world_origin, y_world_origin = self.loc.x, self.loc.y
        yaw = self.heading
        R = np.array([
            [np.cos(yaw), -np.sin(yaw), x_world_origin],
            [np.sin(yaw), np.cos(yaw), y_world_origin]
        ])
        return R

    def point_2d_ego_to_world(self, point_2d_in_ego):
        x_ego, y_ego = point_2d_in_ego
        R = self.get_homo_2d_matrix_np()
        point_world = R @ np.array([x_ego, y_ego, 1])
        return point_world


    def angle_ego_to_world(self, angle_ego):
        angle_world = angle_ego + self.heading
        # Wrap angle to [-pi, pi]
        angle_world = np.arctan2(np.sin(angle_world), np.cos(angle_world))
        return angle_world

    def angle_world_to_ego(self, angle_world):
        angle_ego = angle_world - self.heading
        # Wrap angle to [-pi, pi]
        angle_ego = np.arctan2(np.sin(angle_ego), np.cos(angle_ego))
        return angle_ego

    def world_to_ego(self, point_world):

        R = self.get_homo_2d_matrix_np()
        R = np.concatenate([R, np.array([[0, 0, 1]])], axis=0)

        R_inv = np.linalg.inv(R)[:2]

        point_world_T = point_world.transpose()
        points_homogeneous_T = np.vstack((point_world_T, np.ones((1, point_world_T.shape[1]))))

        point_ego_T = R_inv @  points_homogeneous_T

        point_ego = point_ego_T.transpose()
        return point_ego

    def get_3d_matrix(self):
        ego2world = np.eye(4)

        rotation_matrix = self._euler_to_rotation_matrix(roll=0, pitch=0, yaw=self.heading)

        position = np.array([self.loc.x, self.loc.y, 0])
        # if device_type == "wu":
        #     position = np.array([self.loc.x, self.loc.y, 0])
        # elif device_type == "qi":
        #     # 这里调整坐标系反转 Y 和 Z 轴
        #     # flip_matrix = np.diag([1, -1, -1])  # Y 和 Z 轴反向
        #     flip_matrix = np.diag([1, 1, 1])
        #
        #     rotation_matrix = flip_matrix @ rotation_matrix  # 旋转矩阵调整
        #
        #     # position = np.array([self.loc.x, -self.loc.y, 0])
        #     position = np.array([self.loc.x, self.loc.y, 0])
        # else:
        #     raise print("Don't support this mode!")

        ego2world[:3, :3] = rotation_matrix[:3, :3]
        ego2world[:3, 3] = position

        return ego2world


    def _euler_to_rotation_matrix(self, roll, pitch, yaw):
        """
        Convert Euler angles (roll, pitch, yaw) to a 3x3 rotation matrix.
        Args:
            roll: Rotation around the x-axis in radians.
            pitch: Rotation around the y-axis in radians.
            yaw: Rotation around the z-axis in radians.
        Returns:
            A 3x3 rotation matrix.
        """
        # Calculate individual rotation matrices
        R_x = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])

        R_y = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])

        R_z = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

        # Combined rotation matrix (Z * Y * X order)
        R = np.dot(R_z, np.dot(R_y, R_x))
        return R


    def create_front_rear_wheel(self) -> LinearRing:
        bbox = LinearRing(self.vehicle_set_cfg.front_rear_wheel)
        mat = self.get_2d_matrix()

        return affine_transform(bbox, mat)


    def get_vertical_translation_matrix(self, mat, translation_distance):
        cos_theta, _, sin_theta, _, x, y = mat
        # 沿 heading 方向向前移动一个车位
        forward_translation = np.array([translation_distance * cos_theta, translation_distance * sin_theta])
        new_loc = np.array([x, y]) + forward_translation

        mat = [cos_theta, -sin_theta, sin_theta, cos_theta, new_loc[0], new_loc[1]]

        return mat


    def get_pos(self,):
        return (self.loc.x, self.loc.y, self.heading)


class State3D:
    def __init__(self, xyz: tuple, rpy: tuple, vehicle_set_cfg: VehicleSetConfig=None):
        if vehicle_set_cfg is not None:
            self.vehicle_set_cfg = vehicle_set_cfg
        self.x, self.y, self.z = xyz
        self.roll, self.pitch, self.yaw = rpy
        self.mat = self.trans_matrix()

    def reset_state(self, xyz=(0, 0, 0), rpy=(0, 0, 0)):
        self.x, self.y, self.z = xyz
        self.roll, self.pitch, self.yaw = rpy

    def trans_matrix(self):
        rot = R.from_euler('xyz', [self.roll, self.pitch, self.yaw], degrees=False)
        rot_matrix = rot.as_matrix()

        position = [self.x, self.y, self.z]

        # if device_type == "wu":
        #     position = [self.x, self.y, self.z]
        # elif device_type == "qi":
        #     # 这里调整坐标系反转 Y 和 Z 轴
        #     # flip_matrix = np.diag([1, -1, -1])  # Y 和 Z 轴反向
        #     flip_matrix = np.diag([1, 1, 1])
        #
        #     rot_matrix = flip_matrix @ rot_matrix  # 旋转矩阵调整
        #
        #     # position = [self.x, -self.y, -self.z]
        #
        #     position = [self.x, self.y, self.z]
        #
        # else:
        #     raise print("Don't support this mode!")

        mat = np.eye(4)
        mat[:3, :3] = rot_matrix
        mat[:3, 3] = position
        return mat

    def point_ego_to_world(self, point_3d):
        point_world = self.mat @ np.array([point_3d])
        return point_world


    def create_front_rear_wheel(self, base_wheel_points):
        """
        base_wheel_points: 车辆坐标系下的 4 个轮子，顺序 [左后, 左前, 右前, 右后]
        返回: 世界坐标系下的轮子位置 (4, 3)
        """
        homogeneous = np.hstack((base_wheel_points, np.ones((base_wheel_points.shape[0], 1))))
        world_coords = (self.mat @ homogeneous.T).T[:, :3]
        return world_coords

    def create_box(self, use_vehicle_box="normal", translation_distance=0.) -> LinearRing:
        assert self.vehicle_set_cfg is not None
        cos_theta = np.cos(self.yaw)
        sin_theta = np.sin(self.yaw)
        mat = [cos_theta, -sin_theta, sin_theta, cos_theta, self.x, self.y]
        bbox = LinearRing(self.vehicle_set_cfg.vehicle_box)
        if use_vehicle_box == "normal":
            bbox = LinearRing(self.vehicle_set_cfg.vehicle_box)
        elif use_vehicle_box == "thin":
            bbox = LinearRing(self.vehicle_set_cfg.vehicle_box_backbone)
        elif use_vehicle_box == "long":
            bbox = LinearRing(self.vehicle_set_cfg.vehicle_box_long)

        if translation_distance != 0:
            mat = self.get_vertical_translation_matrix(mat, translation_distance)

        return affine_transform(bbox, mat)

    def create_general_box(self, bbox: List):
        bbox = np.array(bbox)
        pts_h = np.hstack([bbox, np.zeros((bbox.shape[0], 1)), np.ones((bbox.shape[0], 1))])  # (N, 4)
        transformed = (self.mat @ pts_h.T).T[:, :3]  # 使用 4x4 变换矩阵
        return transformed


    def get_vertical_translation_matrix(self, mat, translation_distance):
        cos_theta, _, sin_theta, _, x, y = mat
        # 沿 heading 方向向前移动一个车位
        forward_translation = np.array([translation_distance * cos_theta, translation_distance * sin_theta])
        new_loc = np.array([x, y]) + forward_translation

        mat = [cos_theta, -sin_theta, sin_theta, cos_theta, new_loc[0], new_loc[1]]

        return mat

    def print_state(self):
        print("x: ", self.x)
        print("y: ", self.y)
        print("z: ", self.z)
        print("roll: ", self.roll)
        print("pitch: ", self.pitch)
        print("yaw: ", self.yaw)
        print("================")

def get_ego_pose_from_wheels(wheel_points):
    """
    输入: 世界坐标下的 4 个轮子坐标，顺序为 [左后, 左前, 右前, 右后]
    输出: translation, rpy（roll, pitch, yaw）
    """
    # 估计 z 轴方向：平面法向量
    center = np.mean(wheel_points, axis=0)
    _, _, vh = np.linalg.svd(wheel_points - center)
    z_axis = vh[-1]
    if z_axis[2] < 0:
        z_axis = -z_axis

    # x 轴：后轮中心指向前轮中心
    rear_center = np.mean([wheel_points[0], wheel_points[3]], axis=0)
    front_center = np.mean([wheel_points[1], wheel_points[2]], axis=0)
    x_axis = front_center - rear_center
    x_axis -= np.dot(x_axis, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)

    # y 轴：右手系
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    # 再修正 x
    x_axis = np.cross(y_axis, z_axis)

    # 构造旋转矩阵
    R_matrix = np.stack([x_axis, y_axis, z_axis], axis=1)
    rpy = R.from_matrix(R_matrix).as_euler('xyz', degrees=False)

    translation = np.mean([wheel_points[0], wheel_points[3]], axis=0)

    return translation.tolist(), rpy.tolist()


def matrix_to_pose(mat: np.ndarray):
    """
    从 4x4 的变换矩阵提取位姿（x, y, z, roll, pitch, yaw）

    输入:
        mat: numpy.ndarray, shape (4, 4)
    输出:
        xyz: tuple(float, float, float)
        rpy: tuple(float, float, float)  # roll, pitch, yaw
    """
    assert mat.shape == (4, 4), "输入必须是 4x4 的矩阵"

    translation = mat[:3, 3]
    rotation_matrix = mat[:3, :3]
    rpy = R.from_matrix(rotation_matrix).as_euler('xyz', degrees=False)
    return tuple(translation), tuple(rpy)


class KSModel(object):
    def __init__(
        self, 
        wheel_base: float,
        step_len: float,
        # n_step: int,
        speed_range: tuple,
        angle_range: tuple
    ):
        self.wheel_base = wheel_base
        self.step_len = step_len
        # self.n_step = n_step
        self.speed_range = speed_range
        self.angle_range = angle_range
        self.mini_iter = 20


    def step(self, state: State, action: list) -> State:
        """Update the state of a vehicle with the Kinematic Single-Track Model.

        Args:
            state (list): [x, y, car_angle, speed, steering]
            action (list): [steer, speed].
            step (float, optional): the step length for each simulation.
            n_step (int): number of step of updating the physical state. This value is decide by
                (physics simulation step length : rendering step length).

        """
        new_state = copy.deepcopy(state)

        x, y, heading = new_state.loc.x, new_state.loc.y, new_state.heading

        steer, speed = action
        speed = np.clip(speed, *self.speed_range)
        steering = np.clip(steer, *self.angle_range)

        # action_reshape = action.reshape((-1, 2))
        # for index in range(len(action_reshape)):
        #     steer, speed = action_reshape[index]

        delta_heading_factor = speed * np.tan(steering) / self.wheel_base
        mini_step_len = self.step_len / self.mini_iter
        for _ in range(self.mini_iter):
            x += speed * np.cos(heading) * mini_step_len
            y += speed * np.sin(heading) * mini_step_len
            heading += delta_heading_factor * mini_step_len
        new_state.loc = Point(x, y)
        new_state.heading = heading

        return new_state

    def generate_trajectory(self, state: State, actions: list, num_points: int=20) -> list:
        x, y, heading = state.loc.x, state.loc.y, state.heading

        trajectory = []
        for index in range(0, len(actions), 2):
            steering, speed = actions[index], actions[index + 1]

            for _ in range(num_points):
                x += speed * np.cos(heading) * self.step_len / num_points
                y += speed * np.sin(heading) * self.step_len / num_points
                heading += speed * np.tan(steering) / self.wheel_base * self.step_len / num_points
                trajectory.append((x, y, heading))

        return trajectory



class Vehicle:
    def __init__(self, wheel_base: float, step_len: float, speed_range: Tuple[float, float], angle_range: Tuple[float, float]) -> None:

        self.initial_state: list = None
        self.state: State = None
        self.box: LinearRing = None
        self.box_backbone: LinearRing = None
        self.trajectory: List[State] = []
        self.kinetic_model = KSModel(wheel_base, step_len, speed_range, angle_range)
        self.v_max = None
        self.v_min = None

    def reset(self, initial_state: State):
        self.initial_state = initial_state
        self.state = self.initial_state
        self.v_max = self.initial_state.speed
        self.v_min = self.initial_state.speed
        self.box = self.state.create_box()
        self.box_backbone = self.state.create_box(use_vehicle_box="thin")
        self.trajectory.clear()
        self.trajectory.append(self.state)
        # self.tmp_trajectory = self.trajectory.copy()

    def step(self, action: np.ndarray):
        # import time
        """
        Args:
            action (list): [steer, speed]
        """
        # t21_1 = time.time()
        prev_info = self.record_current_state()
        # t21_2 = time.time()
        # self.state = self.kinetic_model.step(self.state, action, step_time)
        self.state = self.kinetic_model.step(self.state, action)
        # t21_3 = time.time()
        self.box = self.state.create_box()
        self.box_backbone = self.state.create_box(use_vehicle_box="thin")
        # self.trajectory.append(self.state)
        # self.tmp_trajectory.append(self.state)
        self.v_max = self.state.speed if self.state.speed > self.v_max else self.v_max
        self.v_min = self.state.speed if self.state.speed < self.v_min else self.v_min
        # t21_4 = time.time()
        # print("delta time subsub:", 1000 * (t21_2 - t21_1), " ", 1000 * (t21_3 - t21_2), " ", 1000 * (t21_4 - t21_3))

        return prev_info

    def record_current_state(self):
        current_state = copy.deepcopy((self.state, self.box, self.box_backbone, self.v_max, self.v_min))

        return current_state

    def recovery_current_state(self, prev_info):
        self.state, self.box, self.box_backbone, self.v_max, self.v_min = prev_info[:5]
        # if len(prev_info) == 6:
        #     self.trajectory = prev_info[4]

    def retreat(self, prev_info):
        '''
        Retreat the vehicle state from previous one.

        Args:
            prev_info (tuple): (state, box, v_max, v_min)
        '''
        self.recovery_current_state(prev_info)
        # self.trajectory.pop(-1)
import numpy as np
from shapely.geometry import LinearRing

from shapely.geometry import Polygon

from src.config.config_utils import VehicleConfig


class BaseRebuild:
    def __init__(self, vehicle_cfg: VehicleConfig):
        self.vehicle_cfg = vehicle_cfg

    def base_create_rotated_rectangle(self, center, angle):
        dx, dy = self.vehicle_cfg.length / 2, self.vehicle_cfg.width / 2

        corners = np.array([
            [-dx, -dy],
            [dx, -dy],
            [dx, dy],
            [-dx, dy]
        ])

        rotation_matrix = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]
        ])

        rotated_corners = np.dot(corners, rotation_matrix.T) + center

        return LinearRing(rotated_corners)



class SlotRebuild(BaseRebuild):
    def __init__(self, vehicle_cfg: VehicleConfig, raw_slot: LinearRing):
        super().__init__(vehicle_cfg)

        self.vehicle_cfg = vehicle_cfg
        self.raw_slot = raw_slot

    def compute_centroid(self):
        """计算四边形的几何中心"""
        polygon = Polygon(self.raw_slot)
        return polygon.centroid.coords[0]

    def compute_rotation_angle(self):
        """计算原四边形的旋转角度（基于最长边）"""
        max_len = 0
        best_angle = 0
        points = list(self.raw_slot.coords)
        for i in range(len(points)):
            p1, p2 = points[i], points[(i + 1) % len(points)]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            length = np.hypot(dx, dy)

            if length > max_len:
                max_len = length
                best_angle = np.arctan2(dy, dx)

        return best_angle

    def create_rotated_rectangle(self):
        center = self.compute_centroid()
        angle = self.compute_rotation_angle()
        return self.base_create_rotated_rectangle(center, angle)


class TargetRebuild(BaseRebuild):
    def __init__(self, vehicle_cfg: VehicleConfig, target_info):
        super().__init__(vehicle_cfg)
        self.target_info = target_info


    def create_rotated_rectangle(self):
        center = (self.target_info[0], self.target_info[1])
        angle = self.target_info[2]
        return self.base_create_rotated_rectangle(center, angle)



import pickle
import sys
import os
import numpy as np

from src.config.configs import EnvConfig

sys.path.append('../..')

from numpy.random import randn
from shapely.geometry import Polygon, LinearRing
from shapely.geometry.base import BaseGeometry
from typing import List

from src.reap_utils.vehicle_utils import State
from src.reap_utils.motion_3d_utils import Motion3D


class Area(object):
    def __init__(
        self,
        shape: BaseGeometry = None,
        subtype: str = None,
        color: float = None,
    ):
        self.shape = shape
        self.subtype = subtype
        self.color = color

    def get_shape(self):
        return np.array(self.shape.coords)


class ParkingMap(object):
    def __init__(self, env_cfg: EnvConfig):
        self.env_cfg = env_cfg
        self.action_cfg = self.env_cfg.action

        self.case_id:int = None
        self.start = None
        self.dest: State = None
        self.start_box:LinearRing = None
        self.dest_box:LinearRing = None
        self.dest_box_align: LinearRing = None
        # self.dest_box_backbone: LinearRing = None
        self.xmin, self.xmax = 0, 0
        self.ymin, self.ymax = 0, 0
        self.n_obstacle = 0
        self.obstacles:List[Area] = []

        self.raw_dest = None
        self.reverse_time = False
        self.target_position = False

        self.motion_3d = None

        self.vehicle_set_cfg = self.env_cfg.simulator.vehicle.vehicle_set


    def reset(self, start_id: int = None, target_id: int = None, path: str = None, reverse_time: bool=False) -> State:
        self.reverse_time = reverse_time

        if path is not None:
            with open(os.path.join(path, "parking_data.data"), 'rb') as f_map:
                self.map_data = pickle.load(f_map)


        self.motion_3d = Motion3D(action_cfg=self.action_cfg,
                                  vehicle_cfg=self.env_cfg.simulator.vehicle,
                                  grid_map_path=path)

        # 获取场景信息： 起始位置list，目标位置list，所有车位的list，障碍物list，可行驶范围list
        map_package_data = self.map_data[target_id]
        start, dest, slots, obstacles, range = map_package_data

        if self.env_cfg.scenario_case.use_fix_scene_id:
            start_id = self.env_cfg.scenario_case.fix_id


        # revise 1
        if reverse_time:
            start, dest = dest, start[start_id]


        if isinstance(start, tuple):
            start = list(start)
        if isinstance(dest, tuple):
            dest = list(dest)

        # # revise 2
        if not reverse_time:
            start = start[start_id]

        if self.env_cfg.scenario_case.add_start_disturb:
            start = (start[0] + randn() * self.env_cfg.scenario_case.disturb_x_range,
                     start[1] + randn() * self.env_cfg.scenario_case.disturb_y_range,
                     start[2] + randn() * self.env_cfg.scenario_case.disturb_z_range)


        self.start = State(self.vehicle_set_cfg, start)
        start_x, start_y = self.start.loc.x, self.start.loc.y


        self.start_box = self.start.create_box()

        self.raw_dest = State(self.vehicle_set_cfg, dest)
        # translation_distance = REAR_HANG + WHEEL_BASE + FRONT_HANG
        translation_distance = 0
        x, y, heading = dest
        cos_theta = np.cos(heading)
        sin_theta = np.sin(heading)
        dest = [x + translation_distance * cos_theta, y + translation_distance * sin_theta, heading]


        self.dest = State(self.vehicle_set_cfg, dest)
        # self.dest_box = self.dest.create_box(use_vehicle_box="long")
        self.dest_box = self.dest.create_box()
        self.dest_box_align = self.dest.create_box(use_vehicle_box="thin_long")

        # self.dest_box_backbone = self.dest.create_box(use_vehicle_box="thin")
        self.xmin = np.floor(min(start_x, self.dest.loc.x) - 20)
        self.xmax = np.ceil(max(start_x, self.dest.loc.x) + 20)
        self.ymin = np.floor(min(start_y, self.dest.loc.y) - 20)
        self.ymax = np.ceil(max(start_y, self.dest.loc.y) + 20)

        self.target_position = self.raw_dest if not self.reverse_time else self.start

        self.slots = slots
        self.target_slot = self.get_target_slot()

        if not isinstance(obstacles[0], LinearRing):
            raise UserWarning('Obstcale shape should be shapely.LinearRing !')
        self.obstacles = list([Area(shape=obs, subtype="obstacle", \
            color=(150, 150, 150, 255)) for obs in obstacles])
        self.n_obstacle = len(self.obstacles)
        self.filter_obstacles()

        return self.start

    def get_target_slot(self):
        for slot in self.slots:
            # if Polygon(slot).contains(self.dest.loc):
            #     return slot

            if Polygon(slot).contains(self.target_position.loc):
                return slot


        raise print("Can not find target slot")

    def filter_obstacles(self,):
        filtered_obstacles = []
        for obs_area in self.obstacles:
            obst_coords = np.array(obs_area.shape.coords)
            x_max = np.max(obst_coords[:,0])
            x_min = np.min(obst_coords[:,0])
            y_max = np.max(obst_coords[:,1])
            y_min = np.min(obst_coords[:,1])
            if not (x_max <= self.xmin or x_min >= self.xmax or\
            y_max <= self.ymin or y_min >= self.ymax):
                filtered_obstacles.append(obs_area)
        self.obstacles = filtered_obstacles
        self.n_obstacle = len(self.obstacles)
        return

    def get_boundary(self,):
        obst_coords = []
        for obs in self.obstacles:
            obst_coords.extend(list(obs.shape.coords))
        obst_coords = np.array(obst_coords)
        self.xmin = np.floor(min(np.min(obst_coords[:,0]), self.xmin))
        self.xmax = np.floor(max(np.max(obst_coords[:,0]), self.xmax))
        self.ymin = np.floor(min(np.min(obst_coords[:,1]), self.ymin))
        self.ymax = np.floor(max(np.max(obst_coords[:,1]), self.ymax))
    
    # def change_start_dest(self,):
    #     self.start, self.dest = self.dest, self.start
    #     self.start_box, self.dest_box = self.dest_box, self.start_box

    # def _flip_box_orientation(self, target_state:State):
    #     x, y, heading = target_state.get_pos()
    #     center = np.mean(target_state.create_box().coords[:-1], axis=0)
    #     new_x = 2*center[0] - x
    #     new_y = 2*center[1] - y
    #     heading = heading + np.pi
    #     return State([new_x, new_y, heading])
    
    # def flip_dest_orientation(self,):
    #     self.dest = self._flip_box_orientation(self.dest)
    #     self.dest_box = self.dest.create_box()

    # def flip_start_orientation(self,):
    #     self.start = self._flip_box_orientation(self.start)
    #     self.start_box = self.start.create_box()


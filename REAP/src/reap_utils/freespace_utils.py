import math
import numpy as np
from shapely.geometry.polygon import LinearRing

from src.config.config_utils import BEVConfig, VehicleConfig
from src.reap_utils.vehicle_utils import State

from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point

import torch.nn as nn


class FreeSpaceBase(nn.Module):
    def __init__(self, lidar_range):
        super(FreeSpaceBase, self).__init__()
        self.lidar_range = lidar_range

    def free_space_norm(self, input):
        return input / self.lidar_range

    def free_space_de_norm(self, input):
        return input * self.lidar_range

class FreeSpaceTask(FreeSpaceBase):
    def __init__(self, vehicle_cfg: VehicleConfig, bev_cfg: BEVConfig):
        super(FreeSpaceTask, self).__init__(bev_cfg.bev_range)
        self.vehicle_cfg = vehicle_cfg
        self.bev_cfg = bev_cfg

        self.lidar_range = self.bev_cfg.freespace_range
        self.lidar_num = self.bev_cfg.freespace_point_num

        self.lidar_lines = []
        for a in range(self.lidar_num):
            self.lidar_lines.append(LineString(((0, 0), (math.cos(a * math.pi / self.lidar_num * 2) * self.lidar_range, \
                                                         math.sin(a * math.pi / self.lidar_num * 2) * self.lidar_range))))
        self.vehicle_boundary = self.get_vehicle_boundary()


    def _rotate_and_filter_obstacles(self, ego_pos: tuple, obstacles: list):
        '''
        Rotate the obstacles around the vehicle and remove the obstalces which is out of lidar range.
        '''
        x, y, theta = ego_pos
        a = math.cos(theta)
        b = math.sin(theta)
        x_off = -x * a - y * b
        y_off = x * b - y * a
        affine_mat = [a, b, -b, a, x_off, y_off]

        rotated_obstacles = []
        for obs in obstacles:
            rotated_obs = affine_transform(obs, affine_mat)
            if rotated_obs.distance(Point((0,0))) < self.lidar_range:
                rotated_obstacles.append(rotated_obs)

        return rotated_obstacles

    def get_vehicle_boundary(self, ):

        lidar_base = []
        for l in self.lidar_lines:
            distance = l.intersection(LinearRing(self.vehicle_cfg.vehicle_set.vehicle_box)).distance(Point((0,0)))
            lidar_base.append(distance)
        return np.array(lidar_base)

    def _fast_calc_lidar_obs(self, obstacles:list):
        '''
        Obtain the lidar observation making use of numpy builtin matrix acceleration.

        Parameter:
            obstacles ( list(LinearRing) ): the obstacles around the vehicle which have been transformed to the ego referrence.

        Return:
            feasible_obs (np.ndarray): in shape (LIDAR_NUM,)
        '''

        # Line 1: the lidar ray, ax + by + c = 0
        # theta = np.array([a*math.pi/self.lidar_num * 2 for a in range(self.lidar_num)]) # (120,)

        a = np.sin(self.bev_cfg.freespace_ray_angle_list).reshape(-1,1) # (120, 1)
        b = -np.cos(self.bev_cfg.freespace_ray_angle_list).reshape(-1,1)
        c = 0

        # convert obstacles(LinerRing) to edges ((x1,y1), (x2,y2))
        x1s, x2s, y1s, y2s = [], [], [], []
        for obst in obstacles:
            obst_coords = np.array(obst.coords) # (n+1,2)
            x1s.extend(list(obst_coords[:-1, 0]))
            x2s.extend(list(obst_coords[1:, 0]))
            y1s.extend(list(obst_coords[:-1, 1]))
            y2s.extend(list(obst_coords[1:, 1]))
        if len(x1s) == 0: # no obstacle around
            return np.ones((self.lidar_num)) * self.lidar_range
        x1s, x2s, y1s, y2s  = np.array(x1s).reshape(1,-1), np.array(x2s).reshape(1,-1),\
            np.array(y1s).reshape(1,-1), np.array(y2s).reshape(1,-1),
        # Line 2: the edges of obstacles, dx + ey + f = 0
        d = (y2s - y1s).reshape(1,-1) # (1,E)
        e = (x1s - x2s).reshape(1,-1)
        f = (y1s*x2s - x1s*y2s).reshape(1,-1)

        # calculate the intersections
        det = a*e - b*d # (120, E)
        parallel_line_pos = (det==0) # (120, E)
        det[parallel_line_pos] = 1 # temporarily set "1" to avoid "divided by zero"
        raw_x = (b*f - c*e)/det # (120, E)
        raw_y = (c*d - a*f)/det

        # select the true intersections, set the false positive interesections to inf
        tmp_inf = 100
        tmp_zero = 1e-8
        # the false positive intersections on line L1(not on ray L1)
        # here we assume the orientation of lidar[0] is 0 rad in the ego coordinate.
        raw_x[:self.lidar_num//4][raw_x[:self.lidar_num//4]<-tmp_zero] = tmp_inf
        raw_x[self.lidar_num//4*3:][raw_x[self.lidar_num//4*3:]<-tmp_zero] = tmp_inf
        raw_x[self.lidar_num//4:self.lidar_num//4*3][raw_x[self.lidar_num//4:self.lidar_num//4*3]>tmp_zero] = tmp_inf
        raw_y[:self.lidar_num//2][raw_y[:self.lidar_num//2]<-tmp_zero] = tmp_inf
        raw_y[self.lidar_num//2:][raw_y[self.lidar_num//2:]>tmp_zero] = tmp_inf
        # the false positive intersections on line L2(not on edge L2)
        raw_x[raw_x>np.maximum(x1s, x2s)] = tmp_inf
        raw_x[raw_x<np.minimum(x1s, x2s)] = tmp_inf
        raw_y[raw_y>np.maximum(y1s, y2s)] = tmp_inf
        raw_y[raw_y<np.minimum(y1s, y2s)] = tmp_inf
        # the (L1, L2) which are parallel
        raw_x[parallel_line_pos] = tmp_inf

        feasible_obs = np.min(np.sqrt(raw_x**2 + raw_y**2), axis=1) # (120,)
        feasible_obs = np.clip(feasible_obs, 0, self.lidar_range)
        return feasible_obs

    def get_freespace_observation(self, ego_state:State, obstacles:list):
        '''
        Get the lidar observation from the vehicle's view.

        Args:
            ego_state: the state of ego car.
            obstacles: the list of obstacles in map

        Return:
            feasible_obs(np.array): the lidar data in sequence of angle, with the length of lidar_num.
        '''

        ego_pos = (ego_state.loc.x, ego_state.loc.y, ego_state.heading)
        rotated_obstacles = self._rotate_and_filter_obstacles(ego_pos, obstacles)
        feasible_obs = self._fast_calc_lidar_obs(rotated_obstacles)
        return feasible_obs, np.array(feasible_obs - self.vehicle_boundary)





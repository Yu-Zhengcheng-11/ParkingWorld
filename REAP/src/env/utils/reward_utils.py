import sys
from pathlib import Path

# 以目录名回溯到仓库根（更稳，不怕层级变化）
_THIS = Path(__file__).resolve()
p = _THIS
while p.name != "REAP" and p.parent != p:
    p = p.parent

REPO_ROOT = p
# 保险起见，也可直指 src 目录： SRC_DIR = REPO_ROOT / "src"

# 将项目根放到 sys.path 最前，避免被更靠前的同名“src”遮蔽
repo_str = str(REPO_ROOT)
if repo_str not in sys.path:
    sys.path.insert(0, repo_str)

_SIM_DIR = REPO_ROOT / "src" / "simulator"
assert (_SIM_DIR / "sim_toolkit_main.py").exists() or any(_SIM_DIR.glob("sim_toolkit_main*.so")), \
    f"sim_toolkit_main (.py or .so) not found under {_SIM_DIR}"

from src.config.config_utils import RewardConfig
from src.reap_utils.vehicle_utils import *

from shapely.geometry import Polygon
import math
import yaml
from typing import List

from src.simulator.sim_toolkit_main import SimToolkit


class Reward:
    def __init__(self, reward_cfg: RewardConfig, simulator_obj: SimToolkit, tolerant_time):
        self.reward_cfg = reward_cfg
        self.simulator_obj = simulator_obj
        self.tolerant_time = tolerant_time
        # self.grid_map_path_list = grid_map_path_list

        self.accum_arrive_reward = 0
        self.accum_align_reward = 0
        self.t = 0.0
        self.dest = None
        self.dest_box = None
        self.dest_box_align = None
        self.scene_index = None

        self.prev_ego2target_dis = None
        self.prev_ego2target_ego_angle = None
        self.prev_ego2target_angle = None


        self.rs_flag = False
        self.rs_reward = 0

        # self.esdf_reward_map_list, self.origin_list, self.resolution_list = self.init_esdf_list()

    def reset(self):
        self.accum_arrive_reward = 0.0
        self.accum_align_reward = 0.0
        self.rs_reward = 0
        self.t = 0.0
        # self.dest = dest
        # self.dest_box = dest_box
        # self.dest_box_align = dest_box_align


        self.prev_ego2target_dis, self.prev_ego2target_ego_angle = self.simulator_obj.get_distance_and_angle_with_target_slot()
        # self.prev_ego2target_angle = self.simulator_obj.get_target_angle()



    # def init_esdf_list(self):
    #     esdf_reward_map_list, origin_list, resolution_list = [], [], []
    #     for item in self.grid_map_path_list:
    #         esdf_path = os.path.join(item, "esdf_thes100_non_half.png")
    #         esdf = cv2.imread(esdf_path, cv2.IMREAD_GRAYSCALE)
    #         esdf_reward_map_list.append(esdf / 255 - 1)
    #
    #         grid_map_yaml = os.path.join(item, "grid_map.yaml")
    #         yaml_content = self.read_yaml_file(grid_map_yaml)
    #         origin_list.append(yaml_content["origin"])
    #         resolution_list.append(yaml_content["resolution"])
    #
    #     return esdf_reward_map_list, origin_list, resolution_list

    def set_rs_flag(self):
        self.rs_flag = True

    def get_rs_flag(self):
        return self.rs_flag

    def set_rs_reward(self):
        self.rs_reward = self.reward_cfg.rs_anchor_reward

    def reset_rs_reward(self):
        self.rs_reward = self.reward_cfg.rs_step_reward

    def get_rs_reward(self):
        return self.rs_reward

    def set_scene_index(self, scene_index):
        self.scene_index = scene_index


    def set_t(self, t):
        self.t = t

    def get_reward(self, info):
        status = info["status"]

        if status == Status.PARKING_STAGE:
            # 继续停车过程：计算组合奖励
            esdf_val, collision_percentage, stuck_flag = info["esdf_val"], info["collision_percentage"], info["stuck_flag"]

            # print("collision_percentage, stuck_flag: ", info["collision_percentage"], info["stuck_flag"])

            # vehicle_box, backbone_vehicle_box = info["vehicle_box"], info["backbone_vehicle_box"]

            # prev_state, curr_state = state_list[0], state_list[-1]


            # print("reward:===============")
            # print("time_reward: ", self.get_time_reward())
            # print("dist_reward: ", self.get_dist_angle_reward())
            # print("angle_reward: ", self.get_angle_reward())
            # print("box_union_reward: ", self.get_box_union_reward())
            # print("collide_reward: ", self.get_collision_reward(collision_percentage))

            # dist_reward, ego2target_ego_angle_reward = self.get_dist_angle_reward()

            weighted_reward = {}

            # weighted_reward["dist_reward"] = self.reward_cfg.dist_reward * dist_reward
            # weighted_reward["angle_reward"] = self.reward_cfg.angle_reward * self.get_angle_reward()
            # weighted_reward["angle_reward"] = self.reward_cfg.angle_reward * ego2target_ego_angle_reward
            weighted_reward["box_union_reward"] = self.reward_cfg.box_union_reward * self.get_box_union_reward()


            weighted_reward["time_cost"] = self.reward_cfg.time_cost * self.get_time_reward()

            weighted_reward["esdf_reward"] = self.reward_cfg.esdf_reward * self.get_esdf_reward(esdf_val)

            weighted_reward["collide_reward"] = self.reward_cfg.collide_reward * self.get_collision_reward(collision_percentage)
            weighted_reward["stuck_reward"] = self.reward_cfg.stuck_reward * self.get_stuck_reward(stuck_flag)

            weighted_reward["rs_reward"] = self.get_rs_reward()

            # weighted_reward["box_align_reward"] = self.reward_cfg.box_align_reward * self.get_box_align_reward(backbone_vehicle_box)

            reward = 0
            for reward_type in weighted_reward.keys():
                reward += weighted_reward[reward_type]
            #     print(f"{reward_type}: {weighted_reward[reward_type]}")
            # print("==================================================")

        elif status == Status.OUTBOUND:
            reward = self.reward_cfg.outbound # 越界惩罚
        elif status == Status.OUTTIME:
            reward = self.reward_cfg.outtime # 超时惩罚
        elif status == Status.ARRIVED:
            reward = self.reward_cfg.arrive
            if not self.get_rs_flag(): # 成功目标点也作为anchor点
                # print("w/o rs to arrive the goal!")
                reward += 60

        elif status == Status.COLLIDED:
            reward = self.reward_cfg.collision
        elif status == Status.LONG_TIME_STUCK:
            reward = self.reward_cfg.log_time_stuck
        else:
            raise ValueError('Unrecognized status')

        reward *= self.reward_cfg.reward_ratio
        return reward



    def get_esdf_reward(self, esdf_val):
        return esdf_val - 1


    def get_time_reward(self):
        return -np.tanh(self.t / (10 * self.tolerant_time))


    def get_angle_diff(self, angle1, angle2):
        # norm to 0 ~ pi/2
        angle_dif = math.acos(math.cos(angle1 - angle2)) # 0~pi
        return angle_dif if angle_dif<math.pi / 2 else math.pi - angle_dif

    def read_yaml_file(self, file_path):
        """
        读取并解析 YAML 文件。

        :param file_path: YAML 文件的路径
        :return: 包含文件内容的字典
        """
        with open(file_path, 'r') as file:
            try:
                data = yaml.safe_load(file)
                return data
            except yaml.YAMLError as exc:
                print(f"Error in reading the YAML file: {exc}")
                return None

    def get_stuck_reward(self, stuck_flag):
        return -1 if stuck_flag else 0

    def get_collision_reward(self, collision_percentage):
        return -collision_percentage

    def get_dist_angle_reward(self, dist_norm_ratio=10, angle_norm_ratio = 180):
        ego2target_dis, ego2target_ego_angle = self.simulator_obj.get_distance_and_angle_with_target_slot()
        dist_reward = self.prev_ego2target_dis / dist_norm_ratio - ego2target_dis / dist_norm_ratio

        self.prev_ego2target_dis = ego2target_dis


        ego2target_ego_angle = - abs(ego2target_ego_angle / angle_norm_ratio)
        return dist_reward, ego2target_ego_angle

        # return -ego2target_dis

    # def get_angle_reward(self, angle_norm_ratio = 180):
    #     # ego2target_angle = self.simulator_obj.get_target_angle()
    #     # angle_reward = self.prev_ego2target_angle / angle_norm_ratio - ego2target_angle / angle_norm_ratio
    #     #
    #     # if angle_reward < -1:
    #     #     angle_reward += 2
    #     # elif angle_reward > 1:
    #     #     angle_reward -= 2
    #     #
    #     #
    #     # self.prev_ego2target_angle = ego2target_angle
    #     # return angle_reward
    #
    #     ego2target_angle = self.simulator_obj.get_target_angle()
    #     angle_reward = - abs(ego2target_angle / angle_norm_ratio)
    #
    #     return angle_reward


    def get_box_union_reward(self):

        box_reward = self.simulator_obj.get_overlap_with_target_slot()
        # box_reward = self.get_special_iou(vehicle_box_, dest_box_)
        delta_angle = abs(self.simulator_obj.get_target_rad_in_ego() * 180 / np.pi)
        if delta_angle > 75:
            box_reward = 0

        if box_reward < self.accum_arrive_reward:
            box_reward = 0
        else:
            prev_arrive_reward = self.accum_arrive_reward
            self.accum_arrive_reward = box_reward
            box_reward -= prev_arrive_reward

        return box_reward

    def get_box_align_reward(self, backbone_vehicle_box):
        backbone_vehicle_box_ = Polygon(backbone_vehicle_box)
        dest_box_align_ = Polygon(self.dest_box_align)

        align_reward = self.get_special_iou(backbone_vehicle_box_, dest_box_align_)
        if align_reward < self.accum_align_reward:
            align_reward = 0
        else:
            prev_align_reward = self.accum_align_reward
            self.accum_align_reward = align_reward
            align_reward -= prev_align_reward

        return align_reward



    def generate_rectangle_boundary_points(self, vehicle_points):
        # Initialize an empty list to store the boundary points
        boundary_points = []

        # Loop through each pair of consecutive points (edges of the rectangle)
        for i in range(len(vehicle_points) - 1):
            # Get the start and end point of the edge
            start_point = vehicle_points[i]
            end_point = vehicle_points[i + 1]

            # Calculate the number of points along this edge (including start and end)
            x0, y0 = start_point
            x1, y1 = end_point

            # Use Bresenham's line algorithm or a simple linear interpolation for the boundary points
            line_points = self.bresenham_line(x0, y0, x1, y1)
            boundary_points.extend(line_points)

        # Convert the list to a numpy array for easy manipulation
        return np.array(boundary_points)[:, [1, 0]]


    def bresenham_line(self, x0, y0, x1, y1):
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            points.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
        return points

    @staticmethod
    def get_special_iou(vehicle_box, dest_box):
        union_area = vehicle_box.intersection(dest_box).area
        return union_area / (2 * dest_box.area - union_area)
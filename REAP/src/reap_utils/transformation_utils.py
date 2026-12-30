import numpy as np

from shapely import affinity

from shapely.affinity import translate, rotate
from shapely.geometry import Point

from src.config.config_utils import BEVConfig


class TransformationUtils:
    def __init__(self, bev_cfg: BEVConfig, mode="standard"):
        self.bev_cfg = bev_cfg

        if mode == "standard":
            self.bev_resolution = self.bev_cfg.bev_resolution
            self.bev_image_size = self.bev_cfg.bev_image_size
        elif mode == "near":
            self.bev_resolution = self.bev_cfg.bev_resolution_near
            self.bev_image_size = self.bev_cfg.bev_image_size_near
        else:
            raise NotImplementedError

    def transform_linearring_world2img(self, dest_linearring, ego_pos, z_direction):
        # import time
        # t1 = time.time()
        transformed_slots = self._transform_linearring_world2ego(dest_linearring, ego_pos)
        # t2 = time.time()
        # pixel_coords_list_1 = transform_linearring_ego2img(transformed_slots, z_direction=z_direction)

        # t3 = time.time()
        pixel_coords_list = self._transform_linearring_ego2img_vectorized(transformed_slots, z_direction=z_direction)
        # t4 = time.time()
        # print("test: ", 1000 * (t2 - t1), " ", 1000 * (t3 - t2), " ", 1000 * (t4 - t3))

        return pixel_coords_list

    def transform_point_world2img(self, dest_pos, ego_pos, z_direction="down"):
        # 从世界坐标系转换到图像坐标系的函数
        # ego_pos 和 dest_pos 为元组 (x, y, heading)
        # image_size: 图像大小 (默认 200x200)
        # pixel_size: 每个像素代表的世界坐标单位，默认为 10 cm

        transformed_point = self._transform_point_world2ego(dest_pos, ego_pos)

        # # 提取转换后的坐标
        # dx, dy = transformed_point.x, transformed_point.y
        # # 归一化到像素坐标
        # if z_direction == "down":
        #     coeff = 1
        # elif z_direction == "up":
        #     coeff = -1
        # else:
        #     raise ValueError("Invalid z_direction")
        # target_x = int(image_size / 2 + dx / pixel_size)
        # target_y = int(image_size / 2 + coeff * dy / pixel_size)

        target_x, target_y = self._transform_ego2img(transformed_point.x, transformed_point.y, z_direction=z_direction)

        return target_x, target_y

    def _transform_ego2img(self, x, y, z_direction):
        if z_direction == "down":
            coeff = 1
        elif z_direction == "up":
            coeff = -1
        else:
            raise ValueError("Invalid z_direction")

        bev_grid_per_meter = int(1 / self.bev_resolution)


        transform_x = self.bev_image_size / 2 + x * bev_grid_per_meter
        transform_y = self.bev_image_size / 2 + coeff * y * bev_grid_per_meter

        if isinstance(transform_x, float) or isinstance(transform_x, int):
            return (int(transform_x), int(transform_y))
        elif isinstance(transform_x, np.ndarray):
            return (transform_x.astype(int), transform_y.astype(int))
        else:
            raise ValueError("Invalid transform_x")



    def _transform_point_world2ego(self, dest_pos, ego_pos):
        # 提取 ego_pos 和 dest_pos 中的坐标 (x, y, heading)
        ego_x, ego_y, ego_heading = ego_pos
        dest_x, dest_y = dest_pos[:2]

        # 创建一个 Shapely 点
        dest_point = Point(dest_x, dest_y)
        # 平移到 ego 坐标系
        transformed_point = translate(dest_point, xoff=-ego_x, yoff=-ego_y)
        # 旋转到 ego_heading 坐标系
        transformed_point = rotate(transformed_point, -np.degrees(ego_heading), origin=(0, 0))
        return transformed_point

    def _transform_linearring_world2ego(self, world_linearring_list, ego_pose):
        # Target (x, y) and heading
        target_x, target_y, target_heading = ego_pose

        # Rotate and translate world_linearring_list to ego coordinate system
        ego_linearring_list = []
        for obstacle in world_linearring_list:
            # Translate obstacle relative to target
            translated = affinity.translate(obstacle, xoff=-target_x, yoff=-target_y)
            # Rotate obstacle by -target_heading to align with target orientation
            rotated = affinity.rotate(translated, -np.degrees(target_heading), origin=(0, 0))
            ego_linearring_list.append(rotated)

        return ego_linearring_list


    # def transform_linearring_ego2img(self, ego_linearring_list, z_direction="down"):
    #
    #     pixel_coords_list = []
    #     for slot in ego_linearring_list:
    #         pixel_coords = [
    #             _transform_ego2img(x, y, z_direction) for x, y in slot.coords
    #         ]
    #         pixel_coords_list.append(pixel_coords)
    #     return pixel_coords_list

    def _transform_linearring_ego2img_vectorized(self, ego_linearring_list, z_direction="down"):
        pixel_coords_list = []
        for slot in ego_linearring_list:
            slot_np = np.array(slot.coords)
            x, y = slot_np[:, 0], slot_np[:, 1]
            ret = self._transform_ego2img(x, y, z_direction)
            pixel_coords = np.array(ret).T.tolist()
            # pixel_coords = [
            #      for x, y in slot.coords
            # ]

            pixel_coords = list(map(tuple, pixel_coords))
            pixel_coords_list.append(pixel_coords)
        return pixel_coords_list


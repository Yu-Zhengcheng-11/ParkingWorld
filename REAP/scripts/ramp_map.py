import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('TKAgg')
import matplotlib.pyplot as plt

import argparse
import os

import tqdm
import yaml

import cv2
from torch import dtype

from scipy.ndimage import generic_filter, label


SLIDE_WINDOW_SIZE = 15  # side window: SLIDE_WINDOW_SIZE * SLIDE_WINDOW_SIZE
VAL_NUM_THRES = 15


# 高效填补 NaN 的函数
def fast_fill_nan(elevation_map, iterations=3):
    global SLIDE_WINDOW_SIZE

    def nan_filter(values):
        global VAL_NUM_THRES
        valid = values[~np.isnan(values)]

        # if len(valid) > VAL_NUM_THRES:
        #     median = np.median(valid)
        #     diff = np.abs(valid - median)
        #     filtered = valid[diff < 0.3]  # 去除离群值，0.3为经验阈值
        #     return np.mean(filtered) if len(filtered) > 0 else np.mean(valid)
        # else:
        #     return np.nan

        return np.median(valid) if len(valid) > VAL_NUM_THRES else np.nan

    # 多次迭代填补小空洞
    for _ in tqdm.tqdm(range(iterations)):
        nan_mask = np.isnan(elevation_map)
        # scipy.ndimage.generic_filter(input, function, size, mode='reflect, cval=0.0)的作用是：
        # 在input的每个pixel所形成的滑动窗口（size决定滑动窗口大小）上调用一次function，将结果写入输出数组的对应位置
        filled = generic_filter(elevation_map, nan_filter, size=SLIDE_WINDOW_SIZE, mode='constant', cval=np.nan)
        elevation_map[nan_mask] = filled[nan_mask]

    # # 处理大块仍为 NaN 区域
    # final_nan_mask = np.isnan(elevation_map)
    # from scipy.ndimage import label
    # labeled_array, num_features = label(final_nan_mask)

    # for i in range(1, num_features + 1):
    #     region = (labeled_array == i)
    #     if np.sum(region) > area_threshold:
    #         filled_map[region] = 0

    return elevation_map

def pcd_to_elevation_map(scene_path, z_threshold=(-1, 1), z_direction="down"):
    grid_config_yaml = os.path.join(scene_path, "grid_map", "grid_map.yaml")
    output_path = os.path.join(scene_path, "grid_map", "elevation_map.png")
    output_show_path = os.path.join(scene_path, "grid_map", "elevation_map_show.png")
    output_elevation_map_info = os.path.join(scene_path, "grid_map", "elevation_map_info.yaml")

    with open(grid_config_yaml, "r") as f:
        yaml_grid = yaml.load(f, Loader=yaml.FullLoader)

    resolution = yaml_grid["resolution"]
    x_min, y_min, _ = yaml_grid["origin"]
    x_max, y_max, _ = yaml_grid["max"]

    pcd_path = os.path.join(scene_path, "pcd", "scans_world_process.pcd")

    # 读取点云
    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)

    if points.shape[0] == 0:
        print("点云为空！")
        return

    points = points[points[:, 2] < z_threshold[1]]
    points = points[points[:, 2] > z_threshold[0]]

    # 孤立点滤波
    # points = voxel_filter_remove_outliers(points, voxel_size=0.1, min_points=5, z_var_thresh=0.02, max_z_gap=0.25)
    # points = radius_filter(points, radius=0.3, min_neighbors=5)

    elevation_map_info = {
        'low_threshold': z_threshold[0],
        'high_threshold': z_threshold[1],
    }

    with open(output_elevation_map_info, "w") as f:
        yaml.dump(elevation_map_info, f, default_flow_style=False, allow_unicode=True)


    width = int(np.ceil((x_max - x_min) / resolution))
    height = int(np.ceil((y_max - y_min) / resolution))

    print(f"地图尺寸: {width} x {height}")

    # 初始化高程图
    elevation_map = np.full((height, width), np.nan)

    # 遍历所有点，记录z最小的（上面的）作为地面
    for x, y, z in tqdm.tqdm(points):
        col = int((x - x_min) / resolution)
        row = int((y - y_min) / resolution)

        if 0 <= row < height and 0 <= col < width:
            point_condition = z < elevation_map[row, col] if z_direction == "down" else z > elevation_map[row, col]

            if np.isnan(elevation_map[row, col]) or point_condition:
                elevation_map[row, col] = z

    # 填补空洞
    elevation_map = fast_fill_nan(elevation_map, iterations=3)


    # 可视化前的归一化
    valid_mask = ~np.isnan(elevation_map)
    elevation_norm = elevation_map.copy()

    if np.any(valid_mask):
        min_z = elevation_map_info['low_threshold']
        max_z = elevation_map_info['high_threshold']
        elevation_norm[valid_mask] = (elevation_map[valid_mask] - min_z) / (max_z - min_z)

    elevation_norm[~valid_mask] = 0  # NaN设为0

    elevation_norm_255 = (elevation_norm * 255).astype(np.uint8)

    cv2.imwrite(output_path, elevation_norm_255)

    # 保存图像
    plt.imsave(output_show_path, elevation_norm, cmap='jet')

    print(f"高程图已保存至: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_path", type=str, default="/path/to/ParkingWorld/scene/2025-05-15_09-56-51", help="输入的场景路径")
    parser.add_argument("--z_threshold", type=tuple, default=(-1, 1), help="z值过滤阈值（例如: (-1, 1)）")
    parser.add_argument("--z_direction", type=str, default="down", help="z轴朝向")


    args = parser.parse_args()

    pcd_to_elevation_map(
        scene_path=args.scene_path,
        z_threshold=args.z_threshold,
        z_direction=args.z_direction
    )

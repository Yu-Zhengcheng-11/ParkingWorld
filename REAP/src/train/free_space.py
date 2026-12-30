# import math
# import os
# import sys
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.dirname(current_dir)
#
# # 将父目录添加到 sys.path
# sys.path.append(parent_dir)
#
# # 现在可以正常进行相对导入
# from configs import *
# from shapely.geometry import LinearRing, Polygon, LineString
# import matplotlib
# import matplotlib.pyplot as plt
# matplotlib.use("TKAgg")
# import numpy as np
# from scipy.interpolate import splprep, splev

# vehicle_box = [(-REAR_HANG, WIDTH / 2), (WHEEL_BASE + FRONT_HANG, WIDTH / 2), (WHEEL_BASE + FRONT_HANG, -WIDTH / 2),
#                    (-REAR_HANG, -WIDTH / 2)]

# def get_rotation_matrix(yaw):
#     cos_yaw = math.cos(yaw)
#     sin_yaw = math.sin(yaw)
#     rotation_matrix = [
#         [cos_yaw, -sin_yaw],
#         [sin_yaw, cos_yaw]
#     ]
#     return rotation_matrix
#
# def transform_vehicle_box(pose, rectangle_points):
#     """
#     根据给定的二维位姿 (x, y, yaw) 和矩形框的四个点，
#     计算矩形框更新到新位姿后的新坐标。
#
#     参数:
#         pose (tuple): 二维位姿 (x, y, yaw)，其中 yaw 是弧度制的角度。
#         rectangle_points (list of tuples): 矩形框的四个点 [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]。
#
#     返回:
#         list of tuples: 转换后的矩形框的四个点。
#     """
#     x, y, yaw = pose  # 解析位姿
#     rotation_matrix = get_rotation_matrix(yaw)
#
#     # 存储转换后的点
#     transformed_points = []
#
#     for point in rectangle_points:
#         px, py = point
#
#         # 旋转点
#         rotated_x = px * rotation_matrix[0][0] + py * rotation_matrix[0][1]
#         rotated_y = px * rotation_matrix[1][0] + py * rotation_matrix[1][1]
#
#         # 平移点
#         new_x = rotated_x + x
#         new_y = rotated_y + y
#
#         # 添加到结果列表
#         transformed_points.append((new_x, new_y))
#
#     return transformed_points
#
# def get_next_vehicle_box(traj_pose):
#     next_vehicle_box = transform_vehicle_box(traj_pose, vehicle_box)
#     return next_vehicle_box
#

#
# def get_free_space_list(free_space_pred):
#     free_space_pred_np = free_space_pred - 0.01
#     x_list = free_space_pred_np * np.cos(FREESPACE_RAY_ANGLE_LIST)
#     y_list = free_space_pred_np * np.sin(FREESPACE_RAY_ANGLE_LIST)
#     free_space_points = list(zip(x_list, y_list))
#     return free_space_points

# def overlap_detect(free_space, vehicle_boxs):
#     counter = 0
#     for vehicle_box in vehicle_boxs:
#         counter += 1
#         free_space_polygon = LinearRing(free_space)
#         vehicle_box_polygon = LinearRing(vehicle_box)
#         distance = vehicle_box_polygon.distance(free_space_polygon)
#         if distance <= 0.005:
#             print(f"Closet distance is {distance}")
#             print(f"Collision happens in {counter} point!")
#             return True
#     return False
#
#
# def visualize_coordinates(free_space_list, vehicle_box, traj_vehicle_box, obstacle_list, save_path):
#     """
#     将三个坐标列表可视化在同一张图中。
#
#     参数:
#         list1 (list of tuples): 第一个坐标列表 [(x1, y1), (x2, y2), ...]。
#         list2 (list of tuples): 第二个坐标列表 [(x1, y1), (x2, y2), ...]。
#         list3 (list of tuples): 第三个坐标列表 [(x1, y1), (x2, y2), ...]。
#     """
#     # 提取每个列表的 x 和 y 坐标
#     vehicle_box.append(vehicle_box[0])
#     x1, y1 = zip(*free_space_list)
#     x2, y2 = zip(*vehicle_box)
#
#
#
#     # 创建绘图窗口
#     plt.figure(figsize=(18, 6))
#
#     # 绘制第一个坐标列表
#     plt.scatter(x1, y1, color='blue', label="free_space", marker='o')
#     plt.plot(x1, y1, color='blue', linestyle='-', linewidth=1)
#
#     # 绘制第二个坐标列表
#     plt.scatter(x2, y2, color='red', label="current_pose", marker='s')
#     plt.plot(x2, y2, color='red', linestyle='--', linewidth=2)
#
#     # 绘制第三个坐标列表
#     count = 0
#     for traj_box in traj_vehicle_box:
#         count += 1
#         if count % 10 == 0:
#             box = None
#             box = traj_box
#             box.append(box[0])
#             x3, y3 = zip(*box)
#             plt.scatter(x3, y3, color='green', marker='^')
#             plt.plot(x3, y3, color='green', linestyle='-', linewidth=1)
#
#     next_box = traj_vehicle_box[-1]
#     next_box.append(next_box[0])
#     x4, y4 = zip(*next_box)
#     plt.scatter(x4, y4, color='orange', marker='^')
#     plt.plot(x4, y4, color='orange', linestyle='-', linewidth=2)
#
#     for obstacle in obstacle_list:
#         coor_list = list(obstacle.coords)
#         coor_list.append(coor_list[0])
#         x5, y5 = zip(*coor_list)
#         plt.scatter(x5, y5, color='red', marker='^')
#         plt.plot(x5, y5, color='red', linestyle='--', linewidth=2)
#
#
#     # 添加图例和标题
#     plt.legend()
#     plt.title("Visualization of Three Coordinate Lists")
#     plt.xlabel("X-axis")
#     plt.ylabel("Y-axis")
#     plt.grid(True)
#
#     plt.gca().set_aspect('equal', adjustable='box')
#
#     # 显示图形
#     plt.savefig(save_path, bbox_inches='tight', dpi=300)
#

# def offset_polygon(points, distance):
#     """
#     对给定的多边形点集进行扩大。
#
#     :param points: 多边形的坐标点列表 [(x1, y1), (x2, y2), ...]
#     :param distance: 偏移距离，正值表示向外扩大
#     :return: 扩大后的新多边形坐标点列表
#     """
#     # 创建原始多边形
#     original_polygon = Polygon(points)
#
#     # 使用buffer方法进行偏移
#     offset_polygon = original_polygon.buffer(distance)
#
#     # 返回扩大后的多边形坐标点列表
#     if offset_polygon.is_empty:
#         raise ValueError("Offset operation resulted in an empty polygon")
#     else:
#         return list(offset_polygon.exterior.coords)
#


#image2eg
# o
# def obstacle_list_transform(obstacle_list):
#     transformed_list = []
#     for obstacle in obstacle_list:
#         coordinates = list(obstacle.coords)
#         trans_linearring = []
#         for item in coordinates:
#             new_x = (item[0] - 200) * 0.05
#             new_y = (item[1] - 200) * 0.05
#             trans_linearring.append((new_x, new_y))
#         new_linearring = LinearRing(trans_linearring)
#         transformed_list.append(new_linearring)
#     return transformed_list


# def lidar_simulation(obstacles, max_range=10.0):
#     """
#     模拟激光雷达的效果，计算每个方向上的最近障碍物距离。
#
#     参数：
#         obstacles (list of LinearRing): 障碍物集合，每个障碍物用 LinearRing 表示。
#         max_range (float): 最大探测距离，用于限制无限大的距离。
#
#     返回：
#         distances (np.ndarray): 形状为 (360, 1) 的数组，表示每个方向上的最近障碍物距离。
#     """
#     # 激光雷达参数
#     num_rays = 120  # 360 条射线
#     angles = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)  # 0 到 360° 的角度
#     distances = np.full(num_rays, max_range)  # 初始化所有距离为最大范围
#
#
#     # 构造激光雷达射线
#     rays = [
#         LineString([(0, 0), (max_range * np.cos(angle), max_range * np.sin(angle))])
#         for angle in angles
#     ]
#     # 遍历每条射线
#     for i, ray in enumerate(rays):
#         min_distance = max_range  # 当前射线的最小距离初始化为最大范围
#         for obstacle in obstacles:
#             # 计算射线与障碍物的交点
#             intersection = ray.intersection(obstacle)
#
#             if intersection.is_empty:
#                 continue  # 如果没有交点，跳过
#
#             # 提取交点坐标
#             if intersection.geom_type == "Point":
#                 points = [intersection]
#             elif intersection.geom_type == "MultiPoint":
#                 points = list(intersection.geoms)
#             else:
#                 continue  # 忽略其他类型（如 LineString）
#
#             # 计算每个交点到原点的距离
#             for point in points:
#                 distance = np.sqrt(point.x ** 2 + point.y ** 2)
#                 if distance < min_distance:
#                     min_distance = distance
#
#         # 更新当前射线的最近距离
#         distances[i] = min_distance
#
#     return distances

# def get_free_space_from_occ(osbtacle_list):
#     transformed_obs_list = obstacle_list_transform(osbtacle_list)
#     free_space_list = lidar_simulation(transformed_obs_list)
#     return free_space_list, transformed_obs_list




# def is_action_will_collide(trajectory, obstacle_list):
#     vehicle_traj_box = []
#     free_space, transformed_obs_list = get_free_space_from_occ(obstacle_list)
#
#     free_space_list = get_free_space_list(free_space)
#     free_space_list.append(free_space_list[0])
#     for pose in trajectory:
#         next_vehicle_box = get_next_vehicle_box(pose)
#         next_vehicle_box.append(next_vehicle_box[0])
#         vehicle_traj_box.append(next_vehicle_box)
#
#     # visualize_coordinates(free_space_list, vehicle_box, vehicle_traj_box, transformed_obs_list, "/path/to/ParkingWorld/HOPE_GS/src/train/1.png")
#     # visualize_coordinates(smooth_free_space_list, vehicle_box, vehicle_traj_box, "/path/to/ParkingWorld/HOPE_GS/src/train/2.png")
#     return overlap_detect(free_space_list, vehicle_traj_box)


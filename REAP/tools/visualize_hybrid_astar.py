"""
Hybrid A* + Reeds-Shepp 规划结果可视化工具

与训练/评估对齐：
- 坐标系：规划器输入 = simulator_world - origin = pixel * resolution（与 evaluate_algorithm 中 x_bias/y_bias 一致）。
- 分辨率：使用 projected_image.yaml 的 resolution 作为规划器栅格（与占用图、label 同一栅格）。
- 起止点：车位来自 label_output.json（与 get_target_polygon_in_world / get_target_pose_from_polygon_and_angle 一致）；
  起始在 bev_utils.get_start_pose_from_target 同逻辑的扇形内采样（半径 9m、与 boundary 求交、无碰撞）。
- 障碍：与 hybrid_astar_planner 一致，free = img >= 128。

仿照 visualize_parking_trajectory.py，在占用栅格或彩色俯视图上绘制规划轨迹。

用法:
    # 使用场景目录（内含 sim_toolkit/occupancy_map.png、label_output.json、projected_image.yaml）
    python tools/visualize_hybrid_astar.py --scene_dir /path/to/scene --num_cases 10

    # 直接指定占用图路径（无 label 时退化为自由空间随机起终点）
    python tools/visualize_hybrid_astar.py --occ_map /path/to/occupancy_map.png --num_cases 10

    # 背景选彩色图
    python tools/visualize_hybrid_astar.py --scene_dir /path/to/scene --background color --output plan_vis.png

依赖: 使用场景实际车位时需安装 shapely、PyYAML；否则退化为自由空间随机起终点。
"""

import argparse
import json
import os
import sys
import random
import math
import numpy as np
import cv2
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines

try:
    from shapely.geometry import Point, Polygon
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False

# 保证能导入 planner（与 hybrid_astar_planner 同目录的 astar / reeds_shepp）
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PLANNER_DIR = os.path.join(_REPO_ROOT, "src", "simulator", "planner")
if _PLANNER_DIR not in sys.path:
    sys.path.insert(0, _PLANNER_DIR)

from hybrid_astar_planner import HybridAstarConfig, HybyidAStarPlanner

# 与 HybridAstarConfig 一致的车辆参数
XY_RESO = 0.05
VEHICLE_LENGTH = 3.59 + 0.925   # RF + RB
VEHICLE_WIDTH = 1.86
REAR_HANG = 0.925
# 与训练一致：起始位置在以目标车位为中心的扇形内采样，半径 9m（见 bev_utils.get_start_pose_from_target）
START_SECTOR_RADIUS = 9.0
START_SECTOR_ANGLE_RANGE = (-math.pi / 2, math.pi / 2)  # 相对车位朝向的扇形角度范围


def get_vehicle_corners(x, y, heading, length, width, rear_hang):
    """
    计算车辆四个角点的世界坐标。
    车辆坐标系原点在后轴中心，x 轴朝前，y 轴朝左。
    """
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    corners_local = np.array([
        [-rear_hang, -width / 2],
        [length - rear_hang, -width / 2],
        [length - rear_hang, width / 2],
        [-rear_hang, width / 2],
    ])
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    return corners_local @ rot.T + np.array([x, y])


def rotate_point(x, y, cx, cy, angle):
    """将点 (x,y) 绕 (cx,cy) 旋转 angle（弧度）"""
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx, dy = x - cx, y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def rotate_points(pts, cx, cy, angle):
    """将一组点绕 (cx,cy) 旋转 angle（弧度）"""
    pts = np.asarray(pts)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    d = pts - np.array([cx, cy])
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return d @ rot.T + np.array([cx, cy])


def compute_rotation_angle(target_heading):
    """计算旋转角，使目标车位朝向垂直于图像横轴（对齐纵轴，便于可视化）。"""
    return math.pi / 2 - target_heading


def _add_legend(ax, has_path=True, colormap="cool"):
    """Legend in English: planned path, target slot, start/end vehicle (rectangles)."""
    handles = [
        patches.Polygon([[0, 0], [1, 0], [1, 1], [0, 1]], closed=True,
                        facecolor="lightgreen", edgecolor="green", alpha=0.5, linewidth=1.5, linestyle="--"),
        patches.Polygon([[0, 0], [1, 0], [1, 1], [0, 1]], closed=True,
                        facecolor=(0.2, 0.4, 0.8, 0.5), edgecolor="blue", linewidth=1),
    ]
    labels = ["Target slot", "Start vehicle"]
    if has_path:
        handles.insert(0, mlines.Line2D([], [], color="red", linewidth=2.5, label="Planned path"))
        labels.insert(0, "Planned path")
        cmap_obj = plt.get_cmap(colormap)
        handles.append(patches.Patch(facecolor=cmap_obj(0.5), edgecolor=cmap_obj(0.5), alpha=0.6, label="Vehicle along path"))
        labels.append("Vehicle along path")
        handles.append(patches.Polygon([[0, 0], [1, 0], [1, 1], [0, 1]], closed=True,
                        facecolor=(1, 0.4, 0.4, 0.35), edgecolor="red", linewidth=1))
        labels.append("End vehicle")
    ax.legend(handles, labels, loc="upper right", fontsize=8, framealpha=0.9)


def _is_slot_label(label_str):
    return label_str and ("slot" in label_str.lower() or "mech" in label_str.lower())


def load_slots_and_boundary(scene_dir, xy_reso):
    """
    从场景的 label_output.json 与 projected_image.yaml 加载实际车位和边界。
    与训练/评估一致：simulator_world = origin + pixel * resolution（pcl_image.pixel_to_world），
    规划器输入 = simulator_world - origin = pixel * resolution（evaluate_algorithm 中 x_bias/y_bias）。
    故 planner_xy = pixel * resolution，resolution 取 yaml 与占用图一致（通常 0.05）；无 yaml 时用 xy_reso。
    返回 (slots, boundary_polygon)。
    slots: list of dict with keys "points_planner", "center_planner", "yaw_rad"
    boundary_polygon: shapely Polygon in planner frame, or None
    """
    if not HAS_SHAPELY:
        return [], None
    label_path = os.path.join(scene_dir, "sim_toolkit", "label_output.json")
    yaml_path = os.path.join(scene_dir, "sim_toolkit", "projected_image.yaml")
    if not os.path.isfile(label_path):
        return [], None
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            label_info = json.load(f)
    except Exception:
        return [], None
    res_x = res_y = xy_reso
    if os.path.isfile(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                info = yaml.safe_load(f)
            if info and "resolution" in info:
                res_x = float(info["resolution"].get("x", xy_reso))
                res_y = float(info["resolution"].get("y", xy_reso))
        except Exception:
            pass
    # 与 bev_utils / PCLImage 一致：使用像素中心 (pixel+0.5)*resolution 与投影图对齐
    def pixel_to_planner(pts):
        pts = np.atleast_2d(pts)
        return ((pts + 0.5) * np.array([res_x, res_y])).tolist()

    slots = []
    boundary_polygon = None
    for item in label_info:
        label_str = item.get("label", "")
        if label_str == "boundary":
            pts = item.get("points", [])
            if len(pts) >= 3:
                planner_pts = pixel_to_planner(pts)
                boundary_polygon = Polygon(planner_pts + [planner_pts[0]])
            continue
        if not _is_slot_label(label_str):
            continue
        points_pixel = item.get("points", [])
        direction_pixel = item.get("direction", [])
        if len(points_pixel) < 3 or len(direction_pixel) < 2:
            continue
        points_planner = [tuple(p) for p in pixel_to_planner(points_pixel)]
        center = np.mean(points_planner, axis=0)
        # pixel_to_planner 单点返回 [[x,y]]，取 [0] 得 (x,y)
        (x1, y1) = pixel_to_planner(direction_pixel[0])[0]
        (x2, y2) = pixel_to_planner(direction_pixel[1])[0]
        yaw = math.atan2(y2 - y1, x2 - x1)
        slots.append({
            "points_planner": points_planner,
            "center_planner": (float(center[0]), float(center[1])),
            "yaw_rad": yaw,
        })
    return slots, boundary_polygon


def get_goal_pose_from_slot(slot, lam=0.75):
    """从车位 polygon 得到目标姿态（后轴中心），与 sim_toolkit.get_target_pose_from_polygon_and_angle 一致。
    lam=0.75 沿车位中心线插值，得到后轴中心位置，而非几何中心。"""
    poly = slot["points_planner"]
    gyaw = slot["yaw_rad"]
    if len(poly) < 4:
        cx, cy = slot["center_planner"]
        return (cx, cy, gyaw)
    target_polygon = np.array(poly[:4])
    heading_vector = np.array([math.cos(gyaw), math.sin(gyaw)])
    edge_direction = np.array(target_polygon[[1, 2, 3, 0]]) - np.array(target_polygon)
    heading_vec = edge_direction @ heading_vector.reshape(-1, 1)
    idx_max = np.argmax(heading_vec)
    idx_min = np.argmin(heading_vec)
    edge1 = np.array([target_polygon[idx_max % 4], target_polygon[(idx_max + 1) % 4]])
    edge2 = np.array([target_polygon[(idx_min + 1) % 4], target_polygon[idx_min % 4]])
    mid_edge = (edge1 + edge2) / 2
    tar = mid_edge[0] * lam + mid_edge[1] * (1 - lam)
    return (float(tar[0]), float(tar[1]), gyaw)


def _vehicle_box_contains_obstacle(x, y, yaw, occ_img, xy_reso, length, width, rear_hang):
    """车辆矩形在 occ 上是否有碰撞（障碍物像素 < 128）。"""
    corners = get_vehicle_corners(x, y, yaw, length, width, rear_hang)
    h, w = occ_img.shape
    for (wx, wy) in corners:
        px = int(round(wx / xy_reso))
        py = int(round(wy / xy_reso))
        if 0 <= px < w and 0 <= py < h:
            if occ_img[py, px] < 128:
                return True
    return False


def _create_sector_polygon(cx, cy, angle_low, angle_high, radius, num_pts=64):
    """创建扇形多边形（shapely）。"""
    angles = np.linspace(angle_low, angle_high, num_pts)
    pts = [(cx, cy)]
    for a in angles:
        pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    pts.append(pts[0])
    return Polygon(pts)


def sample_start_in_sector(slot_center, slot_yaw, occ_img, xy_reso, boundary_polygon, rng,
                            radius=START_SECTOR_RADIUS, angle_range=START_SECTOR_ANGLE_RANGE,
                            max_iters=500):
    """
    在与训练相同的范围内采样起始位姿：以车位为中心的扇形（半径 9m）与 boundary 的交集内，
    随机点 + 随机航向，且车辆框无碰撞、在边界内。
    返回 (sx, sy, syaw) 或 None。
    """
    if not HAS_SHAPELY or boundary_polygon is None:
        return None
    angle_low = slot_yaw + angle_range[0]
    angle_high = slot_yaw + angle_range[1]
    sector = _create_sector_polygon(slot_center[0], slot_center[1], angle_low, angle_high, radius)
    try:
        inter = sector.intersection(boundary_polygon)
        if inter.is_empty:
            return None
        minx, miny, maxx, maxy = inter.bounds
    except Exception:
        return None
    for _ in range(max_iters):
        x = rng.uniform(minx, maxx)
        y = rng.uniform(miny, maxy)
        if not inter.contains(Point(x, y)):
            continue
        yaw = rng.uniform(0, 2 * math.pi)
        if _vehicle_box_contains_obstacle(x, y, yaw, occ_img, xy_reso, VEHICLE_LENGTH, VEHICLE_WIDTH, REAR_HANG):
            continue
        corners = get_vehicle_corners(x, y, yaw, VEHICLE_LENGTH, VEHICLE_WIDTH, REAR_HANG)
        if not all(boundary_polygon.contains(Point(c[0], c[1])) for c in corners):
            continue
        return (x, y, yaw)
    return None


def sample_start_goal_pairs_from_scene(scene_dir, occ_img, num_cases, xy_reso, rng=None):
    """
    从场景实际车位和与训练一致的起始范围采样 num_cases 组 (start, goal)。
    若 label/yaml 缺失或无 slot，返回空列表。
    """
    if rng is None:
        rng = random.Random()
    slots, boundary = load_slots_and_boundary(scene_dir, xy_reso)
    if not slots or boundary is None:
        return []
    pairs = []
    max_attempts = num_cases * 20
    for _ in range(max_attempts):
        if len(pairs) >= num_cases:
            break
        slot = rng.choice(slots)
        gx, gy, gyaw = get_goal_pose_from_slot(slot)
        start = sample_start_in_sector(
            (gx, gy), gyaw, occ_img, xy_reso, boundary, rng,
            radius=START_SECTOR_RADIUS, angle_range=START_SECTOR_ANGLE_RANGE,
        )
        if start is not None:
            pairs.append((start, (gx, gy, gyaw)))
    return pairs[:num_cases]


def sample_start_goal_pairs(occ_img, num_cases, xy_reso, min_dist_m=2.0, rng=None):
    """
    从占用图中采样 num_cases 组 (起点, 终点)。
    可行驶区域：像素值 >= 128。
    返回 list of ((sx, sy, syaw), (gx, gy, gyaw))，世界坐标，单位 m。
    """
    if rng is None:
        rng = random.Random()
    free = occ_img >= 128
    ys, xs = np.where(free)
    free_pts = list(zip(xs.tolist(), ys.tolist()))
    if len(free_pts) < 2:
        return []

    goal_yaws = [0.0, math.pi / 2, -math.pi / 2, math.pi]
    pairs = []
    max_attempts = num_cases * 50
    attempt = 0
    while len(pairs) < num_cases and attempt < max_attempts:
        attempt += 1
        idx = rng.sample(range(len(free_pts)), 2)
        p1, p2 = free_pts[idx[0]], free_pts[idx[1]]
        sx = p1[0] * xy_reso
        sy = p1[1] * xy_reso
        gx = p2[0] * xy_reso
        gy = p2[1] * xy_reso
        if math.hypot(gx - sx, gy - sy) < min_dist_m:
            continue
        syaw = rng.uniform(0, 2 * math.pi)
        gyaw = rng.choice(goal_yaws)
        pairs.append(((sx, sy, syaw), (gx, gy, gyaw)))
    return pairs[:num_cases]


def run_planner_for_pairs(occ_map_path, pairs, xy_reso=XY_RESO):
    """
    对每组 (start, goal) 运行 Hybrid A*，返回 list of (path or None, start_pose, goal_pose)。
    """
    cfg = HybridAstarConfig(MAP_PATH=occ_map_path, XY_RESO=xy_reso)
    planner = HybyidAStarPlanner(cfg=cfg)
    results = []
    for (sx, sy, syaw), (gx, gy, gyaw) in pairs:
        path = planner.find_path(sx, sy, syaw, gx, gy, gyaw)
        results.append((path, (sx, sy, syaw), (gx, gy, gyaw)))
    return results


def get_background_image_and_extent(occ_map_path, scene_dir, use_color, xy_reso):
    """
    返回 (bg_img, extent)。
    extent: [x_min, x_max, y_max, y_min] 用于 imshow(..., origin='upper')，与占用图一致。
    """
    occ = cv2.imread(occ_map_path, cv2.IMREAD_GRAYSCALE)
    if occ is None:
        return None, None
    h, w = occ.shape[:2]
    x_max = w * xy_reso
    y_max = h * xy_reso
    extent = [0, x_max, y_max, 0]

    if use_color and scene_dir and os.path.isdir(scene_dir):
        color_path = os.path.join(scene_dir, "sim_toolkit", "projected_image.png")
        if os.path.isfile(color_path):
            img = cv2.imread(color_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                return img, extent
    return cv2.cvtColor(occ, cv2.COLOR_GRAY2RGB), extent


def plot_one_case(ax, bg_img, bg_extent, result, xy_reso, vehicle_length, vehicle_width, rear_hang,
                  show_step_interval=None, case_index=0, colormap="cool", alpha_range=(0.15, 0.3),
                  margin_meters=3.0):
    """
    在 ax 上绘制单例：旋转使车位方向垂直于横轴；背景裁剪到轨迹/车位周边；轨迹红色线；
    车辆与目标车位用矩形块表示（参考 visualize_parking_trajectory）。
    result: (path or None, (sx,sy,syaw), (gx,gy,gyaw))
    """
    path, (sx, sy, syaw), (gx, gy, gyaw) = result
    cx, cy = gx, gy
    rot_angle = compute_rotation_angle(gyaw)

    def to_rotated(x, y, yaw):
        rx, ry = rotate_point(x, y, cx, cy, rot_angle)
        return rx, ry, yaw + rot_angle

    # 旋转到“车位垂直于横轴”的坐标系
    rsx, rsy, rsyaw = to_rotated(sx, sy, syaw)
    rgx, rgy, rgyaw = to_rotated(gx, gy, gyaw)
    rgyaw = math.pi / 2  # 旋转后目标朝向为纵轴

    # 收集旋转后的几何用于 bbox
    all_rx = [rsx, rgx]
    all_ry = [rsy, rgy]
    slot_corners = get_vehicle_corners(rgx, rgy, rgyaw, vehicle_length, vehicle_width, rear_hang)
    all_rx.extend(slot_corners[:, 0].tolist())
    all_ry.extend(slot_corners[:, 1].tolist())
    start_corners = get_vehicle_corners(rsx, rsy, rsyaw, vehicle_length, vehicle_width, rear_hang)
    all_rx.extend(start_corners[:, 0].tolist())
    all_ry.extend(start_corners[:, 1].tolist())
    if path is not None:
        for i in range(len(path.x)):
            rx, ry, ryaw = to_rotated(path.x[i], path.y[i], path.yaw[i])
            all_rx.append(rx)
            all_ry.append(ry)
        for idx in [0, len(path.x) - 1]:
            rx, ry, ryaw = to_rotated(path.x[idx], path.y[idx], path.yaw[idx])
            corners = get_vehicle_corners(rx, ry, ryaw, vehicle_length, vehicle_width, rear_hang)
            all_rx.extend(corners[:, 0].tolist())
            all_ry.extend(corners[:, 1].tolist())
    rx_min = min(all_rx) - margin_meters
    rx_max = max(all_rx) + margin_meters
    ry_min = min(all_ry) - margin_meters
    ry_max = max(all_ry) + margin_meters

    # 背景：绕目标中心旋转再裁剪（与 visualize_parking_trajectory 一致）
    if bg_img is not None and bg_extent is not None:
        full_left, full_right, full_bottom, full_top = bg_extent[0], bg_extent[1], bg_extent[2], bg_extent[3]
        h_img, w_img = bg_img.shape[:2]
        center_px = (cx - full_left) / xy_reso
        center_py = (cy - full_top) / xy_reso
        angle_deg = -np.degrees(rot_angle)
        M = cv2.getRotationMatrix2D((center_px, center_py), angle_deg, 1.0)
        cos_a, sin_a = abs(math.cos(rot_angle)), abs(math.sin(rot_angle))
        new_w = int(w_img * cos_a + h_img * sin_a) + 1
        new_h = int(h_img * cos_a + w_img * sin_a) + 1
        M[0, 2] += (new_w - w_img) / 2
        M[1, 2] += (new_h - h_img) / 2
        rotated_bg = cv2.warpAffine(bg_img, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        new_cx = center_px + (new_w - w_img) / 2
        new_cy = center_py + (new_h - h_img) / 2
        cp_l = max(0, int(new_cx + (rx_min - cx) / xy_reso))
        cp_r = min(new_w, int(new_cx + (rx_max - cx) / xy_reso) + 1)
        cp_t = max(0, int(new_cy + (ry_min - cy) / xy_reso))
        cp_b = min(new_h, int(new_cy + (ry_max - cy) / xy_reso) + 1)
        if cp_r > cp_l and cp_b > cp_t:
            cropped = rotated_bg[cp_t:cp_b, cp_l:cp_r]
            ext_left = cx + (cp_l - new_cx) * xy_reso
            ext_right = cx + (cp_r - new_cx) * xy_reso
            ext_top = cy + (cp_t - new_cy) * xy_reso
            ext_bottom = cy + (cp_b - new_cy) * xy_reso
            ax.imshow(cropped, extent=[ext_left, ext_right, ext_bottom, ext_top], aspect="equal", origin="upper", zorder=0, alpha=0.85)
        else:
            ax.imshow(bg_img, extent=bg_extent, aspect="equal", origin="upper", zorder=0, alpha=0.85)
    ax.set_aspect("equal")
    ax.set_xlim(rx_min, rx_max)
    ax.set_ylim(ry_max, ry_min)

    # 目标车位：绿色矩形块（与 reference 一致）
    slot_patch = patches.Polygon(
        slot_corners, closed=True,
        facecolor="lightgreen", edgecolor="green", alpha=0.5, linewidth=2.5, linestyle="--", zorder=5
    )
    ax.add_patch(slot_patch)
    ax.plot(np.append(slot_corners[:, 0], slot_corners[0, 0]), np.append(slot_corners[:, 1], slot_corners[0, 1]),
            color="green", linewidth=2.5, linestyle="--", zorder=5)

    if path is None:
        # 起始车辆：蓝色矩形块
        start_patch = patches.Polygon(
            start_corners, closed=True,
            facecolor=(0.2, 0.4, 0.8, 0.5), edgecolor="blue", linewidth=1.5, zorder=10
        )
        ax.add_patch(start_patch)
        ax.set_title(f"Case {case_index + 1} (No path)", fontsize=11, fontweight="bold")
        ax.set_xlabel("X (m)", fontsize=9)
        ax.set_ylabel("Y (m)", fontsize=9)
        _add_legend(ax, has_path=False)
        return

    # 起始车辆：蓝色矩形块
    start_patch = patches.Polygon(
        start_corners, closed=True,
        facecolor=(0.2, 0.4, 0.8, 0.5), edgecolor="blue", linewidth=1.5, zorder=10
    )
    ax.add_patch(start_patch)

    # 规划轨迹：红色线
    rpath_x = [rotate_point(path.x[i], path.y[i], cx, cy, rot_angle)[0] for i in range(len(path.x))]
    rpath_y = [rotate_point(path.x[i], path.y[i], cx, cy, rot_angle)[1] for i in range(len(path.y))]
    ax.plot(rpath_x, rpath_y, color="red", linewidth=3.5, alpha=0.95, solid_capstyle="round", zorder=20)

    # 轨迹上的车辆：矩形块（渐变色）
    n_pts = len(path.x)
    step = show_step_interval if show_step_interval is not None else max(1, n_pts // 20)
    display_indices = list(range(0, n_pts, step))
    if n_pts - 1 not in display_indices:
        display_indices.append(n_pts - 1)
    cmap = plt.get_cmap(colormap)
    min_alpha, max_alpha = alpha_range
    for idx in display_indices:
        rx, ry, ryaw = to_rotated(path.x[idx], path.y[idx], path.yaw[idx])
        progress = idx / max(n_pts - 1, 1)
        color = cmap(progress)
        alpha = min_alpha + (max_alpha - min_alpha) * progress
        corners = get_vehicle_corners(rx, ry, ryaw, vehicle_length, vehicle_width, rear_hang)
        patch = patches.Polygon(
            corners, closed=True,
            facecolor=(*color[:3], alpha), edgecolor=(*color[:3], min(alpha + 0.3, 1.0)), linewidth=1.2, zorder=7 + progress
        )
        ax.add_patch(patch)

    # 终点车辆：红色边框矩形（与目标车位区分开，表示最终停入位置）
    _, _, end_ryaw = to_rotated(path.x[-1], path.y[-1], path.yaw[-1])
    end_corners = get_vehicle_corners(rpath_x[-1], rpath_y[-1], end_ryaw, vehicle_length, vehicle_width, rear_hang)
    end_patch = patches.Polygon(
        end_corners, closed=True,
        facecolor=(1, 0.4, 0.4, 0.35), edgecolor="red", linewidth=1.5, zorder=12
    )
    ax.add_patch(end_patch)

    ax.set_title(f"Case {case_index + 1} | {n_pts} steps", fontsize=11, fontweight="bold")
    ax.set_xlabel("X (m)", fontsize=9)
    ax.set_ylabel("Y (m)", fontsize=9)
    _add_legend(ax, has_path=True, colormap=colormap)


def main():
    parser = argparse.ArgumentParser(description="Visualize Hybrid A* + Reeds-Shepp planning (random start-goal pairs)")
    parser.add_argument("--scene_dir", type=str, default=None, help="Scene dir with sim_toolkit/occupancy_map.png (or use --occ_map)")
    parser.add_argument("--occ_map", type=str, default=None, help="Path to occupancy map (or use --scene_dir)")
    parser.add_argument("--background", type=str, choices=["occ", "color"], default="occ",
                        help="Background: occ or color (needs projected_image.png)")
    parser.add_argument("--num_cases", type=int, default=10, help="Number of start-goal pairs")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output", type=str, default=None, help="Output image path")
    parser.add_argument("--step_interval", type=int, default=None, help="Step interval for drawing vehicle boxes")
    parser.add_argument("--margin", type=float, default=3.0, help="Display margin around trajectory (m), default 3.0")
    parser.add_argument("--xy_reso", type=float, default=0.05, help="Grid resolution (m). Larger (e.g. 0.1) = faster but coarser; default 0.05")
    args = parser.parse_args()

    occ_map_path = None
    scene_dir = None
    if args.occ_map and os.path.isfile(args.occ_map):
        occ_map_path = args.occ_map
        scene_dir = os.path.dirname(os.path.dirname(occ_map_path))
    if args.scene_dir and os.path.isdir(args.scene_dir):
        candidate = os.path.join(args.scene_dir, "sim_toolkit", "occupancy_map.png")
        if os.path.isfile(candidate):
            occ_map_path = candidate
            scene_dir = args.scene_dir
    if occ_map_path is None:
        print("Error: Provide a valid --scene_dir or --occ_map.")
        sys.exit(1)

    rng = random.Random(args.seed)
    occ_img = cv2.imread(occ_map_path, cv2.IMREAD_GRAYSCALE)
    if occ_img is None:
        print("Error: Cannot read occupancy map:", occ_map_path)
        sys.exit(1)

    xy_reso = getattr(args, "xy_reso", XY_RESO)
    # 与训练/评估一致：有 scene 时用 projected_image.yaml 的 resolution 作为规划器栅格，与 evaluate_algorithm 中 (sim_world - origin) 及占用图对齐
    effective_reso = xy_reso
    if scene_dir and os.path.isdir(scene_dir):
        yaml_path = os.path.join(scene_dir, "sim_toolkit", "projected_image.yaml")
        if os.path.isfile(yaml_path):
            try:
                with open(yaml_path, "r", encoding="utf-8") as f:
                    info = yaml.safe_load(f)
                if info and "resolution" in info:
                    effective_reso = float(info["resolution"].get("x", xy_reso))
            except Exception:
                pass
    # Prefer scene slots + same start sector as training (radius 9m)
    pairs = []
    if scene_dir and os.path.isdir(scene_dir):
        pairs = sample_start_goal_pairs_from_scene(scene_dir, occ_img, args.num_cases, effective_reso, rng=rng)
    if pairs:
        print("Using scene slots and start sector (radius 9m), planner resolution = {:.4f} (match map/label).".format(effective_reso))
    if not pairs:
        if scene_dir:
            print("Note: No label_output.json or no slots; sampling random free start/goal.")
        pairs = sample_start_goal_pairs(occ_img, args.num_cases, xy_reso, min_dist_m=2.0, rng=rng)
        effective_reso = xy_reso
    if not pairs:
        print("Error: Could not sample enough free start-goal pairs.")
        sys.exit(1)
    print(f"Running Hybrid A* for {len(pairs)} pairs (xy_reso={effective_reso}) ...")

    results = run_planner_for_pairs(occ_map_path, pairs, xy_reso=effective_reso)
    success_count = sum(1 for r in results if r[0] is not None)
    print(f"Done: {success_count}/{len(results)} planned successfully.")

    use_color = args.background == "color"
    bg_img, bg_extent = get_background_image_and_extent(occ_map_path, scene_dir, use_color, effective_reso)
    if bg_extent is None:
        h, w = occ_img.shape[:2]
        bg_extent = [0, w * effective_reso, h * effective_reso, 0]
        bg_img = cv2.cvtColor(occ_img, cv2.COLOR_GRAY2RGB)

    n = len(results)
    cols = min(5, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, res in enumerate(results):
        plot_one_case(
            axes[i], bg_img, bg_extent, res,
            xy_reso=effective_reso,
            vehicle_length=VEHICLE_LENGTH,
            vehicle_width=VEHICLE_WIDTH,
            rear_hang=REAR_HANG,
            show_step_interval=args.step_interval,
            case_index=i,
            margin_meters=args.margin,
        )
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Hybrid A* + Reeds-Shepp planning (random start-goal pairs)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    if args.output is None:
        args.output = os.path.join(os.path.dirname(__file__), "hybrid_astar_vis.png")
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()

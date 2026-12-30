"""
纯 Reeds-Shepp (RS) 规划结果可视化工具

与 visualize_hybrid_astar 流程一致，仅将规划器改为纯 RS（与训练时 sim_toolkit 的 planner 一致）：
- 坐标系、分辨率、起止点采样、障碍判定、绘图逻辑均与 visualize_hybrid_astar 相同。
- 规划：对每组 (start, goal) 调用 reeds_shepp.calc_all_paths，按总长排序后取第一条无碰撞路径；
  若无无碰撞路径则该组显示 No path。

项目中 RS 曲线有多少种可能？
- reeds_shepp.generate_path 会生成 6 类曲线族：SCS, CSC, CCC, CCCC, CCSC, CCSCC（L=左弧 R=右弧 S=直段）。
- 每类下有多组几何组合（不同转向与顺序），set_path 共约 44 处，即最多约 44 条候选路径（随起终点
  几何不同，实际有效条数会少一些）。calc_all_paths 返回后按 path.L 升序排序，本脚本取第一条
  通过碰撞检测的路径。

用法:
    python tools/visualize_rs_planning.py --scene_dir /path/to/scene --num_cases 10
    python tools/visualize_rs_planning.py --scene_dir /path/to/scene --background color --output_dir ./out
    # 每张图单独保存为 case_000.png, case_001.png ...，尺寸与投影图一致（投影图同尺寸的局部区域）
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

try:
    from shapely.geometry import Point, Polygon
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PLANNER_DIR = os.path.join(_REPO_ROOT, "src", "simulator", "planner")
if _PLANNER_DIR not in sys.path:
    sys.path.insert(0, _PLANNER_DIR)

import reeds_shepp as rs_planner

# 与训练一致：车辆参数（用于碰撞检测与绘图）
XY_RESO = 0.05
VEHICLE_LENGTH = 3.59 + 0.925
VEHICLE_WIDTH = 1.86
REAR_HANG = 0.925
WB = 2.65
# 最大曲率：与 sim_toolkit planner 一致，radius = tan(valid_steer*0.85)/WB，这里用约 25° 的 0.85 倍
MAX_CURVATURE = math.tan(math.radians(25) * 0.85) / WB
RS_STEP_SIZE = 0.1
START_SECTOR_RADIUS = 9.0
START_SECTOR_ANGLE_RANGE = (-math.pi / 2, math.pi / 2)
RS_COLLISION_SAMPLES = 50


def get_vehicle_corners(x, y, heading, length, width, rear_hang):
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
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx, dy = x - cx, y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def rotate_points(pts, cx, cy, angle):
    pts = np.asarray(pts)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    d = pts - np.array([cx, cy])
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return d @ rot.T + np.array([cx, cy])


def compute_rotation_angle(target_heading):
    return math.pi / 2 - target_heading


def _is_slot_label(label_str):
    return label_str and ("slot" in label_str.lower() or "mech" in label_str.lower())


def load_slots_and_boundary(scene_dir, xy_reso):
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
    origin_x, origin_y = 0.0, 0.0
    if os.path.isfile(yaml_path):
        try:
            with open(yaml_path, "r", encoding="utf-8") as f:
                info = yaml.safe_load(f)
            if info:
                if "resolution" in info:
                    res_x = float(info["resolution"].get("x", xy_reso))
                    res_y = float(info["resolution"].get("y", xy_reso))
                if "origin" in info:
                    origin_x = float(info["origin"].get("x", 0))
                    origin_y = float(info["origin"].get("y", 0))
        except Exception:
            pass
    def pixel_to_planner(pts):
        """像素坐标转规划坐标，与 visualize_parking_trajectory 一致：world = origin + (pixel+0.5)*resolution"""
        pts = np.atleast_2d(pts)
        return (np.array([origin_x, origin_y]) + (pts + 0.5) * np.array([res_x, res_y])).tolist()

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


def _vehicle_box_contains_obstacle(x, y, yaw, occ_img, xy_reso, length, width, rear_hang,
                                   origin_x=0.0, origin_y=0.0):
    corners = get_vehicle_corners(x, y, yaw, length, width, rear_hang)
    h, w = occ_img.shape
    for (wx, wy) in corners:
        px = int(round((wx - origin_x) / xy_reso))
        py = int(round((wy - origin_y) / xy_reso))
        if 0 <= px < w and 0 <= py < h:
            if occ_img[py, px] < 128:
                return True
    return False


def _rs_path_has_collision(path, occ_img, xy_reso, length, width, rear_hang, num_samples=RS_COLLISION_SAMPLES,
                           origin_x=0.0, origin_y=0.0):
    """沿 RS 路径采样位姿，任一位姿车辆框与障碍相交则判定为碰撞。"""
    n = len(path.x)
    if n == 0:
        return True
    indices = np.linspace(0, n - 1, min(num_samples, n), dtype=int)
    for i in indices:
        if _vehicle_box_contains_obstacle(
            path.x[i], path.y[i], path.yaw[i],
            occ_img, xy_reso, length, width, rear_hang,
            origin_x=origin_x, origin_y=origin_y
        ):
            return True
    return False


def _create_sector_polygon(cx, cy, angle_low, angle_high, radius, num_pts=64):
    angles = np.linspace(angle_low, angle_high, num_pts)
    pts = [(cx, cy)]
    for a in angles:
        pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    pts.append(pts[0])
    return Polygon(pts)


def sample_start_in_sector(slot_center, slot_yaw, occ_img, xy_reso, boundary_polygon, rng,
                            radius=START_SECTOR_RADIUS, angle_range=START_SECTOR_ANGLE_RANGE,
                            max_iters=500, origin_x=0.0, origin_y=0.0):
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
        if _vehicle_box_contains_obstacle(x, y, yaw, occ_img, xy_reso, VEHICLE_LENGTH, VEHICLE_WIDTH, REAR_HANG,
                                          origin_x=origin_x, origin_y=origin_y):
            continue
        corners = get_vehicle_corners(x, y, yaw, VEHICLE_LENGTH, VEHICLE_WIDTH, REAR_HANG)
        if not all(boundary_polygon.contains(Point(c[0], c[1])) for c in corners):
            continue
        return (x, y, yaw)
    return None


def sample_start_goal_pairs_from_scene(scene_dir, occ_img, num_cases, xy_reso, rng=None, origin_x=0.0, origin_y=0.0):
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
            origin_x=origin_x, origin_y=origin_y,
        )
        if start is not None:
            pairs.append((start, (gx, gy, gyaw)))
    return pairs[:num_cases]


def sample_start_goal_pairs(occ_img, num_cases, xy_reso, min_dist_m=2.0, rng=None, origin_x=0.0, origin_y=0.0):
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
        sx = origin_x + (p1[0] + 0.5) * xy_reso
        sy = origin_y + (p1[1] + 0.5) * xy_reso
        gx = origin_x + (p2[0] + 0.5) * xy_reso
        gy = origin_y + (p2[1] + 0.5) * xy_reso
        if math.hypot(gx - sx, gy - sy) < min_dist_m:
            continue
        syaw = rng.uniform(0, 2 * math.pi)
        gyaw = rng.choice(goal_yaws)
        pairs.append(((sx, sy, syaw), (gx, gy, gyaw)))
    return pairs[:num_cases]


def run_rs_planner_for_pairs(occ_img, pairs, xy_reso, max_path_length=15.0, origin_x=0.0, origin_y=0.0):
    """
    对每组 (start, goal) 用纯 Reeds-Shepp 规划。
    calc_all_paths 返回已按 path.L 排序的候选，取第一条无碰撞且长度 <= max_path_length 的路径。
    返回 list of (path or None, start_pose, goal_pose)；path 为 rs_planner.PATH，具 .x .y .yaw。
    """
    results = []
    for (sx, sy, syaw), (gx, gy, gyaw) in pairs:
        rs_paths = rs_planner.calc_all_paths(
            sx, sy, syaw, gx, gy, gyaw,
            MAX_CURVATURE, step_size=RS_STEP_SIZE
        )
        chosen = None
        for p in rs_paths:
            if p.L > max_path_length:
                break
            if not _rs_path_has_collision(
                p, occ_img, xy_reso,
                VEHICLE_LENGTH, VEHICLE_WIDTH, REAR_HANG,
                num_samples=RS_COLLISION_SAMPLES,
                origin_x=origin_x, origin_y=origin_y
            ):
                chosen = p
                break
        results.append((chosen, (sx, sy, syaw), (gx, gy, gyaw)))
    return results


def get_background_image_and_extent(occ_map_path, scene_dir, use_color, xy_reso, origin_x=0.0, origin_y=0.0):
    occ = cv2.imread(occ_map_path, cv2.IMREAD_GRAYSCALE)
    if occ is None:
        return None, None
    h, w = occ.shape[:2]
    x_max = origin_x + w * xy_reso
    y_max = origin_y + h * xy_reso
    extent = [origin_x, x_max, y_max, origin_y]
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
                  margin_meters=3.0, crop_size_meters=None):
    """
    crop_size_meters: 固定裁切尺寸（米），为 None 时使用 margin 动态计算
    """
    path, (sx, sy, syaw), (gx, gy, gyaw) = result
    cx, cy = gx, gy
    rot_angle = compute_rotation_angle(gyaw)

    def to_rotated(x, y, yaw):
        rx, ry = rotate_point(x, y, cx, cy, rot_angle)
        return rx, ry, yaw + rot_angle

    rsx, rsy, rsyaw = to_rotated(sx, sy, syaw)
    rgx, rgy, rgyaw = to_rotated(gx, gy, gyaw)
    rgyaw = math.pi / 2

    slot_corners = get_vehicle_corners(rgx, rgy, rgyaw, vehicle_length, vehicle_width, rear_hang)
    start_corners = get_vehicle_corners(rsx, rsy, rsyaw, vehicle_length, vehicle_width, rear_hang)

    if crop_size_meters is not None:
        half = crop_size_meters / 2
        rx_min, rx_max = cx - half, cx + half
        ry_min, ry_max = cy - half, cy + half
    else:
        all_rx = [rsx, rgx] + slot_corners[:, 0].tolist() + start_corners[:, 0].tolist()
        all_ry = [rsy, rgy] + slot_corners[:, 1].tolist() + start_corners[:, 1].tolist()
        if path is not None:
            for i in range(len(path.x)):
                rx, ry, _ = to_rotated(path.x[i], path.y[i], path.yaw[i])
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

    crop_px = int((rx_max - rx_min) / xy_reso)
    crop_px = max(crop_px, 1)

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
        rotated_bg = cv2.warpAffine(bg_img, M, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        new_cx = center_px + (new_w - w_img) / 2
        new_cy = center_py + (new_h - h_img) / 2
        half_px = crop_px // 2
        cp_l = int(new_cx) - half_px
        cp_t = int(new_cy) - half_px
        cp_l = max(0, min(cp_l, max(0, new_w - crop_px)))
        cp_t = max(0, min(cp_t, max(0, new_h - crop_px)))
        cp_r = cp_l + crop_px
        cp_b = cp_t + crop_px
        cropped = rotated_bg[cp_t:cp_b, cp_l:cp_r]
        if cropped.shape[0] != crop_px or cropped.shape[1] != crop_px:
            cropped = cv2.resize(cropped, (crop_px, crop_px), interpolation=cv2.INTER_LINEAR)
        ext_left = cx + (cp_l - new_cx) * xy_reso
        ext_right = cx + (cp_r - new_cx) * xy_reso
        ext_top = cy + (cp_t - new_cy) * xy_reso
        ext_bottom = cy + (cp_b - new_cy) * xy_reso
        ax.imshow(cropped, extent=[ext_left, ext_right, ext_bottom, ext_top], aspect="equal", origin="upper", zorder=0)
    else:
        ax.imshow(bg_img, extent=bg_extent, aspect="equal", origin="upper", zorder=0)
    ax.set_aspect("equal")
    ax.set_xlim(rx_min, rx_max)
    ax.set_ylim(ry_max, ry_min)

    slot_patch = patches.Polygon(
        slot_corners, closed=True,
        facecolor="lightgreen", edgecolor="green", alpha=0.5, linewidth=3, linestyle="--", zorder=5
    )
    ax.add_patch(slot_patch)
    ax.plot(np.append(slot_corners[:, 0], slot_corners[0, 0]), np.append(slot_corners[:, 1], slot_corners[0, 1]),
            color="green", linewidth=3, linestyle="--", zorder=5)

    arrow_len = 1.8
    ax_x = rgx + arrow_len * math.cos(rgyaw)
    ax_y = rgy + arrow_len * math.sin(rgyaw)
    ax.annotate("", xy=(ax_x, ax_y), xytext=(rgx, rgy),
                arrowprops=dict(arrowstyle="->", color="darkgreen", lw=3), zorder=6)

    ax.axis("off")

    if path is None:
        start_patch = patches.Polygon(
            start_corners, closed=True,
            facecolor=(0.2, 0.4, 0.8, 0.5), edgecolor="blue", linewidth=2.5, zorder=10
        )
        ax.add_patch(start_patch)
        return

    start_patch = patches.Polygon(
        start_corners, closed=True,
        facecolor=(0.2, 0.4, 0.8, 0.5), edgecolor="blue", linewidth=2.5, zorder=10
    )
    ax.add_patch(start_patch)

    rpath_x = [rotate_point(path.x[i], path.y[i], cx, cy, rot_angle)[0] for i in range(len(path.x))]
    rpath_y = [rotate_point(path.x[i], path.y[i], cx, cy, rot_angle)[1] for i in range(len(path.y))]
    ax.plot(rpath_x, rpath_y, color="red", linewidth=3.5, alpha=0.95, solid_capstyle="round", zorder=20)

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
            facecolor=(*color[:3], alpha), edgecolor=(*color[:3], min(alpha + 0.3, 1.0)), linewidth=2, zorder=7 + progress
        )
        ax.add_patch(patch)

    _, _, end_ryaw = to_rotated(path.x[-1], path.y[-1], path.yaw[-1])
    end_corners = get_vehicle_corners(rpath_x[-1], rpath_y[-1], end_ryaw, vehicle_length, vehicle_width, rear_hang)
    end_patch = patches.Polygon(
        end_corners, closed=True,
        facecolor=(1, 0.4, 0.4, 0.35), edgecolor="red", linewidth=2.5, zorder=12
    )
    ax.add_patch(end_patch)


def main():
    parser = argparse.ArgumentParser(description="Visualize Reeds-Shepp (RS) planning only, same flow as visualize_hybrid_astar")
    parser.add_argument("--scene_dir", type=str, default=None, help="Scene dir with sim_toolkit/occupancy_map.png (or use --occ_map)")
    parser.add_argument("--occ_map", type=str, default=None, help="Path to occupancy map (or use --scene_dir)")
    parser.add_argument("--background", type=str, choices=["occ", "color"], default="occ",
                        help="Background: occ or color (needs projected_image.png)")
    parser.add_argument("--num_cases", type=int, default=10, help="Number of start-goal pairs")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录，每张图单独保存为 case_000.png, case_001.png ...，尺寸与投影图一致")
    parser.add_argument("--step_interval", type=int, default=None, help="Step interval for drawing vehicle boxes")
    parser.add_argument("--margin", type=float, default=3.0, help="Display margin around trajectory (m)")
    parser.add_argument("--crop_size", type=float, default=25.0, help="固定裁切尺寸（米），同尺寸裁切无白边")
    parser.add_argument("--xy_reso", type=float, default=0.05, help="Grid resolution (m) for map/label alignment")
    parser.add_argument("--max_path_length", type=float, default=15.0, help="Skip RS paths longer than this (m); same as sim_toolkit distance_threshold")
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
    effective_reso = xy_reso
    origin_x, origin_y = 0.0, 0.0
    if scene_dir and os.path.isdir(scene_dir):
        yaml_path = os.path.join(scene_dir, "sim_toolkit", "projected_image.yaml")
        if os.path.isfile(yaml_path):
            try:
                with open(yaml_path, "r", encoding="utf-8") as f:
                    info = yaml.safe_load(f)
                if info:
                    if "resolution" in info:
                        effective_reso = float(info["resolution"].get("x", xy_reso))
                    if "origin" in info:
                        origin_x = float(info["origin"].get("x", 0))
                        origin_y = float(info["origin"].get("y", 0))
            except Exception:
                pass

    pairs = []
    if scene_dir and os.path.isdir(scene_dir):
        pairs = sample_start_goal_pairs_from_scene(
            scene_dir, occ_img, args.num_cases, effective_reso, rng=rng,
            origin_x=origin_x, origin_y=origin_y
        )
    if pairs:
        print("Using scene slots and start sector (radius 9m), resolution = {:.4f}, origin = ({:.2f}, {:.2f}).".format(
            effective_reso, origin_x, origin_y))
    if not pairs:
        if scene_dir:
            print("Note: No label_output.json or no slots; sampling random free start/goal.")
        pairs = sample_start_goal_pairs(
            occ_img, args.num_cases, xy_reso, min_dist_m=2.0, rng=rng,
            origin_x=origin_x, origin_y=origin_y
        )
        effective_reso = xy_reso
    if not pairs:
        print("Error: Could not sample enough start-goal pairs.")
        sys.exit(1)

    print("Running Reeds-Shepp for {} pairs (max_path_length={}) ...".format(len(pairs), args.max_path_length))
    results = run_rs_planner_for_pairs(
        occ_img, pairs, effective_reso, max_path_length=args.max_path_length,
        origin_x=origin_x, origin_y=origin_y
    )
    success_count = sum(1 for r in results if r[0] is not None)
    print("Done: {}/{} planned successfully (first collision-free RS).".format(success_count, len(results)))

    use_color = args.background == "color"
    bg_img, bg_extent = get_background_image_and_extent(
        occ_map_path, scene_dir, use_color, effective_reso,
        origin_x=origin_x, origin_y=origin_y
    )
    if bg_extent is None:
        h, w = occ_img.shape[:2]
        bg_extent = [0, w * effective_reso, h * effective_reso, 0]
        bg_img = cv2.cvtColor(occ_img, cv2.COLOR_GRAY2RGB)

    crop_size_m = getattr(args, "crop_size", 25.0)
    crop_px = int(crop_size_m / effective_reso)
    crop_px = max(crop_px, 64)
    dpi = 100
    figsize = (crop_px / dpi, crop_px / dpi)

    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(__file__), "rs_planning_output")
    os.makedirs(args.output_dir, exist_ok=True)

    for i, res in enumerate(results):
        fig, ax = plt.subplots(1, 1, figsize=figsize)
        plot_one_case(
            ax, bg_img, bg_extent, res,
            xy_reso=effective_reso,
            vehicle_length=VEHICLE_LENGTH,
            vehicle_width=VEHICLE_WIDTH,
            rear_hang=REAR_HANG,
            show_step_interval=args.step_interval,
            case_index=i,
            margin_meters=args.margin,
            crop_size_meters=crop_size_m,
        )
        ax.set_position([0, 0, 1, 1])
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
        out_path = os.path.join(args.output_dir, "case_{:03d}.png".format(i))
        fig.savefig(out_path, dpi=dpi, pad_inches=0, edgecolor="none")
        plt.close(fig)
        img = cv2.imread(out_path)
        if img is not None and img.shape[0] > 1:
            if np.all(img[-1, :, :] >= 250):
                img[-1, :, :] = img[-2, :, :]
                cv2.imwrite(out_path, img)
        print("Saved:", out_path)


if __name__ == "__main__":
    main()

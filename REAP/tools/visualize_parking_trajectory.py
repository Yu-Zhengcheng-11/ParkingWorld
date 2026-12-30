"""
泊车过程可视化工具
从保存的轨迹JSON文件中读取车辆位姿序列，在3DGS场景俯视图上绘制泊车过程。
车辆用半透明矩形框表示，颜色从蓝色（起始）渐变到红色（结束）。
目标车位旋转至图像底部、方向对齐纵轴。

用法:
    python tools/visualize_parking_trajectory.py --input <轨迹json文件或目录>
    python tools/visualize_parking_trajectory.py --input parking_trajectories/episode_0001_ARRIVED.json
    python tools/visualize_parking_trajectory.py --input parking_trajectories/ --only_success
    python tools/visualize_parking_trajectory.py --input parking_trajectories/ --crop_size 25  # 输出 500x500 像素，尺寸一致
"""

import json
import argparse
import os
import glob
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap


def get_vehicle_corners(x, y, heading, length, width, rear_hang):
    """
    计算车辆四个角点的世界坐标。
    车辆坐标系原点在后轴中心，x轴朝前，y轴朝左。
    """
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)

    corners_local = np.array([
        [-rear_hang, -width / 2],
        [length - rear_hang, -width / 2],
        [length - rear_hang,  width / 2],
        [-rear_hang,  width / 2],
    ])

    rot = np.array([[cos_h, -sin_h],
                     [sin_h,  cos_h]])
    corners_world = corners_local @ rot.T + np.array([x, y])
    return corners_world


def rotate_point(x, y, cx, cy, angle):
    """将点 (x,y) 绕 (cx,cy) 旋转 angle（弧度）"""
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    dx, dy = x - cx, y - cy
    return cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a


def rotate_points(pts, cx, cy, angle):
    """将一组点绕 (cx,cy) 旋转 angle（弧度）"""
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    d = pts - np.array([cx, cy])
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return d @ rot.T + np.array([cx, cy])


def load_scene_background(trajectory_data):
    """加载3DGS场景的俯视投影图及坐标映射参数。"""
    scene_info = trajectory_data.get("scene_image", None)
    if scene_info is None:
        return None, None

    img_path = scene_info["projected_image"]
    if not os.path.exists(img_path):
        print(f"  警告: 场景图像不存在: {img_path}")
        return None, None

    bg_img = cv2.imread(img_path)
    if bg_img is None:
        print(f"  警告: 无法读取场景图像: {img_path}")
        return None, None

    bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB)

    mapping = {
        "origin_x": scene_info["origin_x"],
        "origin_y": scene_info["origin_y"],
        "resolution_x": scene_info["resolution_x"],
        "resolution_y": scene_info["resolution_y"],
    }
    return bg_img, mapping


def world_to_pixel(xy, mapping):
    """世界坐标 -> 像素坐标"""
    px = (xy[..., 0] - mapping["origin_x"]) / mapping["resolution_x"]
    py = (xy[..., 1] - mapping["origin_y"]) / mapping["resolution_y"]
    return np.stack([px, py], axis=-1)


def compute_rotation_angle(target_heading):
    """
    计算需要旋转的角度，使目标车位的朝向对齐图像纵轴（朝上）。
    图像坐标系中 y 轴朝下，所以"朝上"对应角度 -pi/2（在标准数学坐标系中）。
    旋转后目标车位朝向应指向图像上方。
    """
    # 目标：旋转后 heading 指向上方，即 -pi/2（像素坐标y朝下时，世界y增大=像素y增大）
    # 在世界坐标中"上方"取决于坐标系，这里我们让 heading 对齐到 +pi/2（数学坐标上方）
    rotation_angle = np.pi / 2 - target_heading
    return rotation_angle


def plot_single_trajectory(trajectory_data, ax=None, show_step_interval=None,
                           figsize=(10, 12), title=None,
                           colormap='cool', alpha_range=(0.15, 0.3),
                           margin_meters=3.0, crop_size_meters=None, output_px=None, dpi=100):
    """
    绘制单个episode的泊车过程图。

    核心逻辑：
    1. 加载场景俯视图作为背景
    2. 将所有坐标旋转，使目标车位朝向对齐图像纵轴
    3. 裁剪到泊车过程周围区域（或固定尺寸，与 visualize_rs_planning 一致）
    4. 在背景上绘制半透明车辆框

    crop_size_meters: 固定裁切尺寸（米），为 None 时使用 margin 动态计算
    output_px: 固定输出像素（宽高），保证所有图像尺寸一致；不设则用 crop_size_meters/resolution 计算（不同场景可能不同）
    dpi: 输出 DPI
    """
    poses = trajectory_data["poses"]
    vehicle = trajectory_data["vehicle"]
    length = vehicle["length"]
    width = vehicle["width"]
    rear_hang = vehicle["rear_hang"]
    status = trajectory_data.get("status", "UNKNOWN")
    episode = trajectory_data.get("episode", -1)
    total_steps = len(poses)

    # 加载场景背景
    bg_img, mapping = load_scene_background(trajectory_data)

    # 目标车位信息
    target = trajectory_data.get("target_slot", None)
    target_polygon = np.array(target["polygon"]) if target else None
    target_heading = target["heading"] if target else 0.0

    # 计算旋转角度：使目标车位朝向对齐纵轴
    rot_angle = compute_rotation_angle(target_heading)

    # 目标车位中心作为旋转中心
    if target_polygon is not None:
        rot_center = target_polygon.mean(axis=0)
    else:
        rot_center = np.array([poses[0]["x"], poses[0]["y"]])

    cx, cy = rot_center

    # --- 旋转所有坐标 ---
    # 旋转位姿
    rotated_poses = []
    for p in poses:
        rx, ry = rotate_point(p["x"], p["y"], cx, cy, rot_angle)
        rotated_poses.append({
            "x": rx, "y": ry,
            "heading": p["heading"] + rot_angle
        })

    # 旋转目标车位多边形
    rotated_target = None
    if target_polygon is not None:
        rotated_target = rotate_points(target_polygon, cx, cy, rot_angle)

    # 计算所有车辆角点以确定裁剪范围
    all_corners = []
    for p in rotated_poses:
        corners = get_vehicle_corners(p["x"], p["y"], p["heading"], length, width, rear_hang)
        all_corners.append(corners)
    all_corners = np.concatenate(all_corners, axis=0)

    if rotated_target is not None:
        all_corners = np.concatenate([all_corners, rotated_target], axis=0)

    # 裁剪范围：固定尺寸（与 visualize_rs_planning 一致）或动态 margin
    if crop_size_meters is not None:
        half = crop_size_meters / 2
        x_min, x_max = cx - half, cx + half
        y_min, y_max = cy - half, cy + half
        # 使用固定 output_px 保证所有场景输出尺寸一致（不同场景 resolution 可能不同）
        if output_px is not None:
            crop_px = max(64, int(output_px))
        else:
            scene_info = trajectory_data.get("scene_image", {})
            res_x = float(scene_info.get("resolution_x", 0.05))
            crop_px = max(64, int(crop_size_meters / res_x))
        figsize = (crop_px / dpi, crop_px / dpi)
    else:
        x_min = all_corners[:, 0].min() - margin_meters
        x_max = all_corners[:, 0].max() + margin_meters
        y_min = all_corners[:, 1].min() - margin_meters
        y_max = all_corners[:, 1].max() + margin_meters
        crop_px = None

    # --- 创建图形 ---
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = ax.get_figure()

    # --- 绘制旋转后的场景背景 ---
    if bg_img is not None and mapping is not None:
        h_img, w_img = bg_img.shape[:2]
        res_x = mapping["resolution_x"]
        res_y = mapping["resolution_y"]
        ox = mapping["origin_x"]
        oy = mapping["origin_y"]

        # 旋转背景图像：
        # 以旋转中心在图像中的像素位置为中心旋转
        center_px = (cx - ox) / res_x
        center_py = (cy - oy) / res_y

        # OpenCV旋转角度为顺时针（度），世界坐标旋转为逆时针
        angle_deg = -np.degrees(rot_angle)
        M_rot = cv2.getRotationMatrix2D((center_px, center_py), angle_deg, 1.0)

        # 计算旋转后图像的尺寸（扩展画布避免裁切）
        cos_a = abs(np.cos(rot_angle))
        sin_a = abs(np.sin(rot_angle))
        new_w = int(w_img * cos_a + h_img * sin_a) + 1
        new_h = int(h_img * cos_a + w_img * sin_a) + 1

        # 调整平移使旋转中心保持在正确位置
        M_rot[0, 2] += (new_w - w_img) / 2
        M_rot[1, 2] += (new_h - h_img) / 2

        rotated_bg = cv2.warpAffine(bg_img, M_rot, (new_w, new_h),
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255))

        # 旋转后的原点偏移
        new_center_px = center_px + (new_w - w_img) / 2
        new_center_py = center_py + (new_h - h_img) / 2

        # 裁剪区域的像素范围（固定尺寸或动态）
        if crop_px is not None:
            half_px = crop_px // 2
            cp_l = int(new_center_px) - half_px
            cp_t = int(new_center_py) - half_px
            cp_l = max(0, min(cp_l, max(0, new_w - crop_px)))
            cp_t = max(0, min(cp_t, max(0, new_h - crop_px)))
            cp_r = cp_l + crop_px
            cp_b = cp_t + crop_px
        else:
            crop_px_left = new_center_px + (x_min - cx) / res_x
            crop_px_right = new_center_px + (x_max - cx) / res_x
            crop_py_top = new_center_py + (y_min - cy) / res_y
            crop_py_bottom = new_center_py + (y_max - cy) / res_y
            cp_l = max(0, int(crop_px_left))
            cp_r = min(new_w, int(crop_px_right) + 1)
            cp_t = max(0, int(crop_py_top))
            cp_b = min(new_h, int(crop_py_bottom) + 1)

        if cp_r > cp_l and cp_b > cp_t:
            cropped = rotated_bg[cp_t:cp_b, cp_l:cp_r]
            if crop_px is not None and (cropped.shape[0] != crop_px or cropped.shape[1] != crop_px):
                cropped = cv2.resize(cropped, (crop_px, crop_px), interpolation=cv2.INTER_LINEAR)

            # 裁剪区域对应的世界坐标范围
            ext_x_min = cx + (cp_l - new_center_px) * res_x
            ext_x_max = cx + (cp_r - new_center_px) * res_x
            ext_y_min = cy + (cp_t - new_center_py) * res_y
            ext_y_max = cy + (cp_b - new_center_py) * res_y

            ax.imshow(cropped, extent=[ext_x_min, ext_x_max, ext_y_max, ext_y_min],
                      aspect='equal', zorder=0, alpha=0.85)

    # --- 绘制目标车位（与 visualize_rs_planning 一致） ---
    if rotated_target is not None:
        target_closed = np.vstack([rotated_target, rotated_target[0]])
        target_patch = patches.Polygon(
            rotated_target, closed=True,
            facecolor="lightgreen", edgecolor="green",
            alpha=0.5, linewidth=3, linestyle="--", zorder=5
        )
        ax.add_patch(target_patch)
        ax.plot(target_closed[:, 0], target_closed[:, 1],
                color="green", linewidth=3, linestyle="--", zorder=5)

        # 目标朝向箭头
        rotated_heading = target_heading + rot_angle
        center_t = rotated_target.mean(axis=0)
        arrow_len = 1.8  # 与 visualize_rs_planning 一致
        dx = arrow_len * np.cos(rotated_heading)
        dy = arrow_len * np.sin(rotated_heading)
        ax.annotate("", xy=(center_t[0] + dx, center_t[1] + dy), xytext=center_t,
                    arrowprops=dict(arrowstyle="->", color="darkgreen", lw=3), zorder=6)

    # --- 确定显示步长 ---
    if show_step_interval is None:
        show_step_interval = max(1, total_steps // 20)

    display_indices = list(range(0, total_steps, show_step_interval))
    if total_steps - 1 not in display_indices:
        display_indices.append(total_steps - 1)

    cmap = plt.get_cmap(colormap)
    min_alpha, max_alpha = alpha_range

    # --- 绘制轨迹线（红色粗线，与 visualize_rs_planning 一致） ---
    traj_x = [p["x"] for p in rotated_poses]
    traj_y = [p["y"] for p in rotated_poses]
    ax.plot(traj_x, traj_y, color="red", linewidth=3.5, alpha=0.95, solid_capstyle="round", zorder=20)

    # --- 绘制每个时刻的车辆框（cool 色图，与 visualize_rs_planning 一致） ---
    for step_idx in display_indices:
        pose = rotated_poses[step_idx]
        x, y, heading = pose["x"], pose["y"], pose["heading"]

        progress = step_idx / max(total_steps - 1, 1)
        color = cmap(progress)
        alpha = min_alpha + (max_alpha - min_alpha) * progress

        corners = get_vehicle_corners(x, y, heading, length, width, rear_hang)

        vehicle_patch = patches.Polygon(
            corners, closed=True,
            facecolor=(*color[:3], alpha),
            edgecolor=(*color[:3], min(alpha + 0.3, 1.0)),
            linewidth=2, zorder=7 + progress
        )
        ax.add_patch(vehicle_patch)

    # --- 标记起点和终点（车辆框多边形，与 visualize_rs_planning 一致） ---
    start_p = rotated_poses[0]
    end_p = rotated_poses[-1]
    start_corners = get_vehicle_corners(start_p["x"], start_p["y"], start_p["heading"], length, width, rear_hang)
    end_corners = get_vehicle_corners(end_p["x"], end_p["y"], end_p["heading"], length, width, rear_hang)
    start_patch = patches.Polygon(
        start_corners, closed=True,
        facecolor=(0.2, 0.4, 0.8, 0.5), edgecolor="blue", linewidth=2.5, zorder=10
    )
    end_patch = patches.Polygon(
        end_corners, closed=True,
        facecolor=(1, 0.4, 0.4, 0.35), edgecolor="red", linewidth=2.5, zorder=12
    )
    ax.add_patch(start_patch)
    ax.add_patch(end_patch)

    # 不显示图例

    # --- 翻转y轴使目标车位在图像底部 ---
    if rotated_target is not None:
        target_cy = rotated_target.mean(axis=0)[1]
        traj_mid_y = np.mean(traj_y)
        if target_cy < traj_mid_y:
            ax.invert_yaxis()

    ax.set_aspect('equal')
    ax.set_xlim(x_min, x_max)
    cur_ylim = ax.get_ylim()
    if cur_ylim[0] > cur_ylim[1]:
        ax.set_ylim(y_max, y_min)
    else:
        ax.set_ylim(y_min, y_max)

    if title is None:
        status_display = {
            "ARRIVED": "Success", "COLLIDED": "Collision",
            "OUTBOUND": "Out of Bound", "OUTTIME": "Timeout",
        }.get(status, status)
        title = f"Episode {episode} | {status_display} | {total_steps} steps"

    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.axis('off')  # 隐藏坐标轴

    return fig, ax


def save_fig_consistent_size(fig, save_path, dpi=100):
    """与 visualize_rs_planning 一致的保存方式：无白边、固定尺寸输出"""
    ax = fig.gca()
    ax.set_position([0, 0, 1, 1])
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    fig.savefig(save_path, dpi=dpi, pad_inches=0, edgecolor='none', facecolor='white')
    plt.close(fig)
    # 修复底部可能的白边（与 visualize_rs_planning 一致）
    img = cv2.imread(save_path)
    if img is not None and img.shape[0] > 1:
        if np.all(img[-1, :, :] >= 250):
            img[-1, :, :] = img[-2, :, :]
            cv2.imwrite(save_path, img)


def visualize_directory(input_dir, output_dir, only_success=False, max_plots=None,
                        show_step_interval=None, figsize=(10, 12),
                        crop_size_meters=None, output_px=None, dpi=100):
    """批量处理目录下的所有轨迹文件。"""
    json_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))

    if not json_files:
        print(f"目录 {input_dir} 下没有找到JSON轨迹文件")
        return

    if only_success:
        json_files = [f for f in json_files if "ARRIVED" in os.path.basename(f)]

    if max_plots is not None:
        json_files = json_files[:max_plots]

    print(f"共找到 {len(json_files)} 个轨迹文件")
    os.makedirs(output_dir, exist_ok=True)
    use_consistent_save = crop_size_meters is not None

    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)

            fig, ax = plot_single_trajectory(
                data, show_step_interval=show_step_interval, figsize=figsize,
                crop_size_meters=crop_size_meters, output_px=output_px, dpi=dpi
            )

            basename = os.path.splitext(os.path.basename(json_file))[0]
            save_path = os.path.join(output_dir, f"{basename}.png")
            if use_consistent_save:
                save_fig_consistent_size(fig, save_path, dpi=dpi)
            else:
                fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
                plt.close(fig)
            print(f"  已保存: {save_path}")

        except Exception as e:
            print(f"  处理 {json_file} 时出错: {e}")
            import traceback
            traceback.print_exc()


def visualize_summary(input_dir, output_path, only_success=False, max_plots=16,
                      show_step_interval=None):
    """将多个episode的泊车过程绘制在一张大图上。"""
    json_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))

    if only_success:
        json_files = [f for f in json_files if "ARRIVED" in os.path.basename(f)]

    json_files = json_files[:max_plots]

    if not json_files:
        print("没有找到可用的轨迹文件")
        return

    n = len(json_files)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 8 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, json_file in enumerate(json_files):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            plot_single_trajectory(data, ax=axes[i], show_step_interval=show_step_interval)
        except Exception as e:
            axes[i].set_title(f"Error: {e}", fontsize=9)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Parking Trajectory Overview", fontsize=16, fontweight='bold', y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"总览图已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="泊车过程可视化工具")
    parser.add_argument(
        "--input", type=str, required=True,
        help="输入JSON轨迹文件路径或包含轨迹文件的目录"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="输出图片保存路径或目录（默认在输入同级目录下生成）"
    )
    parser.add_argument(
        "--only_success", action="store_true",
        help="仅可视化泊车成功（ARRIVED）的episode"
    )
    parser.add_argument(
        "--max_plots", type=int, default=None,
        help="最多可视化的episode数量"
    )
    parser.add_argument(
        "--step_interval", type=int, default=None,
        help="每隔多少步显示一个车辆框（默认自动计算）"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="生成总览图（多个episode拼在一张大图中）"
    )
    parser.add_argument(
        "--figsize", type=float, nargs=2, default=[10, 12],
        help="单张图的尺寸，如 --figsize 10 12"
    )
    parser.add_argument(
        "--margin", type=float, default=3.0,
        help="裁剪边距（米），默认3.0（crop_size 未设置时生效）"
    )
    parser.add_argument(
        "--crop_size", type=float, default=None,
        help="固定裁切尺寸（米），与 visualize_rs_planning 一致（如 --crop_size 25）"
    )
    parser.add_argument(
        "--output_px", type=int, default=None,
        help="固定输出像素（宽高），保证所有图像尺寸一致；crop_size 设置时默认 500"
    )
    parser.add_argument(
        "--dpi", type=int, default=100,
        help="输出 DPI，默认100"
    )

    args = parser.parse_args()
    figsize = tuple(args.figsize)
    crop_size_meters = args.crop_size
    dpi = args.dpi
    # 固定输出像素：保证所有场景输出尺寸一致；默认 500 (25m @ 0.05m/px)
    output_px = args.output_px
    if crop_size_meters is not None and output_px is None:
        output_px = max(64, int(crop_size_meters / 0.05))  # 默认 0.05 m/px

    if os.path.isfile(args.input):
        with open(args.input, 'r') as f:
            data = json.load(f)

        fig, ax = plot_single_trajectory(
            data, show_step_interval=args.step_interval,
            figsize=figsize, margin_meters=args.margin,
            crop_size_meters=crop_size_meters, output_px=output_px, dpi=dpi
        )

        if args.output is None:
            args.output = args.input.replace('.json', '.png')

        if crop_size_meters is not None:
            save_fig_consistent_size(fig, args.output, dpi=dpi)
        else:
            fig.savefig(args.output, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(fig)
        print(f"泊车过程图已保存: {args.output}")

    elif os.path.isdir(args.input):
        if args.summary:
            if args.output is None:
                args.output = os.path.join(args.input, "parking_summary.png")
            visualize_summary(
                args.input, args.output,
                only_success=args.only_success,
                max_plots=args.max_plots or 16,
                show_step_interval=args.step_interval
            )
        else:
            if args.output is None:
                args.output = os.path.join(args.input, "visualizations")
            visualize_directory(
                args.input, args.output,
                only_success=args.only_success,
                max_plots=args.max_plots,
                show_step_interval=args.step_interval,
                figsize=figsize,
                crop_size_meters=crop_size_meters,
                output_px=output_px,
                dpi=dpi
            )
    else:
        print(f"错误: 输入路径不存在: {args.input}")


if __name__ == "__main__":
    main()

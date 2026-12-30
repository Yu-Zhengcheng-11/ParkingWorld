"""
以场景中随机点为中心的投影图裁剪保存工具

从场景的 projected_image.png 中，在有效区域内随机采样一点作为中心，裁剪周围区域并保存。
有效区域优先使用 label_output.json 的 boundary 与图像边界的交集；若无 boundary 则使用图像中心区域。

用法:
    python tools/save_projected_patch.py --scene_dir /path/to/scene
    python tools/save_projected_patch.py --scene_dir /path/to/scene --crop_size 512 --num 5 -o ./patches
    python tools/save_projected_patch.py --scene_dir /path/to/scene --num 10 --seed 42
"""

import argparse
import json
import os
import random

import cv2
import numpy as np

try:
    from shapely.geometry import Point, Polygon
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


def get_boundary_polygon_pixel(scene_dir):
    """从 label_output.json 获取 boundary 多边形（像素坐标）。"""
    label_path = os.path.join(scene_dir, "sim_toolkit", "label_output.json")
    if not os.path.isfile(label_path):
        return None
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            label_info = json.load(f)
    except Exception:
        return None
    for item in label_info:
        if item.get("label") == "boundary":
            pts = item.get("points", [])
            if len(pts) >= 3:
                return Polygon(pts + [pts[0]])
    return None


def sample_random_point_in_polygon(polygon, width, height, crop_w, crop_h, max_attempts=5000):
    """
    在多边形内随机采样一点，且保证以该点为中心的 crop 不越界。
    """
    if polygon is None:
        # 无 boundary：使用图像中心区域（确保 crop 不越界）
        half_w = crop_w // 2
        half_h = crop_h // 2
        low_x, high_x = half_w, width - half_w - 1
        low_y, high_y = half_h, height - half_h - 1
        if low_x > high_x or low_y > high_y:
            return None
        x = random.randint(low_x, high_x)
        y = random.randint(low_y, high_y)
        return (x, y)

    minx, miny, maxx, maxy = polygon.bounds
    half_w = crop_w // 2
    half_h = crop_h // 2
    # 裁剪框不越界的有效中心范围
    low_x = half_w
    low_y = half_h
    high_x = width - half_w - 1
    high_y = height - half_h - 1
    if low_x > high_x or low_y > high_y:
        return None

    rx_min = int(max(low_x, minx))
    rx_max = int(min(high_x, maxx))
    ry_min = int(max(low_y, miny))
    ry_max = int(min(high_y, maxy))
    if rx_min > rx_max or ry_min > ry_max:
        return None

    for _ in range(max_attempts):
        x = random.randint(rx_min, rx_max)
        y = random.randint(ry_min, ry_max)
        if polygon.contains(Point(x, y)):
            return (x, y)
    # 回退：使用多边形中心（若在范围内）
    cx, cy = polygon.centroid.x, polygon.centroid.y
    ix, iy = int(round(cx)), int(round(cy))
    ix = max(low_x, min(high_x, ix))
    iy = max(low_y, min(high_y, iy))
    return (ix, iy)


def crop_centered(img, cx, cy, crop_w, crop_h, fill_value=0):
    """以 (cx, cy) 为中心裁剪，若越界则用 fill_value 填充。"""
    h, w = img.shape[:2]
    half_w = crop_w // 2
    half_h = crop_h // 2
    x1 = cx - half_w
    y1 = cy - half_h
    x2 = x1 + crop_w
    y2 = y1 + crop_h
    # 计算源图上的有效区域
    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)
    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)
    out = np.full((crop_h, crop_w) + (() if img.ndim == 2 else (img.shape[2],)), fill_value, dtype=img.dtype)
    if dst_x2 > dst_x1 and dst_y2 > dst_y1:
        out[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2]
    return out


def main():
    parser = argparse.ArgumentParser(description="保存以场景随机点为中心的投影图裁剪")
    parser.add_argument("--scene_dir", type=str, required=True, help="场景目录（含 sim_toolkit/projected_image.png）")
    parser.add_argument("-o", "--output_dir", type=str, default="./projected_patches", help="输出目录")
    parser.add_argument("--crop_size", type=int, default=512, help="裁剪区域边长（像素）")
    parser.add_argument("--num", type=int, default=1, help="生成数量")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    img_path = os.path.join(args.scene_dir, "sim_toolkit", "projected_image.png")
    if not os.path.isfile(img_path):
        print(f"错误：未找到投影图 {img_path}")
        return 1

    img = cv2.imread(img_path)
    if img is None:
        print(f"错误：无法读取 {img_path}")
        return 1

    height, width = img.shape[:2]
    crop_w = crop_h = args.crop_size

    boundary = None
    if HAS_SHAPELY:
        boundary = get_boundary_polygon_pixel(args.scene_dir)
        if boundary is not None:
            print("使用 label_output.json 的 boundary 作为有效区域")
    if boundary is None:
        print("未找到 boundary，使用图像中心区域采样")

    os.makedirs(args.output_dir, exist_ok=True)
    scene_name = os.path.basename(os.path.normpath(args.scene_dir))
    saved = 0
    for i in range(args.num):
        pt = sample_random_point_in_polygon(boundary, width, height, crop_w, crop_h)
        if pt is None:
            print("无法在有效区域内采样到合适的中心点，跳过")
            continue
        cx, cy = pt
        patch = crop_centered(img, cx, cy, crop_w, crop_h)
        out_name = f"{scene_name}_patch_{i:04d}_cx{cx}_cy{cy}.png"
        out_path = os.path.join(args.output_dir, out_name)
        cv2.imwrite(out_path, patch)
        print(f"已保存: {out_path}")
        saved += 1

    print(f"共保存 {saved} 张裁剪图到 {args.output_dir}")
    return 0


if __name__ == "__main__":
    exit(main())

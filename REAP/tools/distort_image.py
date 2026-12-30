"""
对单张图片施加镜头畸变（参考感知中使用的畸变方式）

支持两种模式：
1. 使用相机标定文件（如 fisheye 的 calibration_results_*.json 或 camera_para_*.json）
2. 手动指定畸变系数 k1, k2 等（径向畸变模型）

用法:
    # 使用标定文件（fisheye）
    python tools/distort_image.py --input image.png --calib calibration_results_front.json --output distorted.png

    # 使用标定文件（pinhole camera_para）
    python tools/distort_image.py --input image.png --camera_para camera_para_four.json --cam_tag CAM_FRONT --output distorted.png

    # 手动指定畸变系数（径向畸变，无标定文件）
    python tools/distort_image.py --input image.png -k1 0.1 -k2 -0.05 --output distorted.png
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def load_fisheye_calib(calib_path):
    """加载鱼眼标定文件，返回 K, D, imageSize"""
    with open(calib_path, "r") as f:
        data = json.load(f)
    K = np.array(data["K"], dtype=np.float64)
    D = np.array(data["D"], dtype=np.float64).flatten()
    image_size = tuple(data["imageSize"])
    return K, D, image_size


def load_pinhole_camera(camera_para_path, cam_tag="CAM_FRONT"):
    """从 camera_para_*.json 加载 pinhole 内参"""
    with open(camera_para_path, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        data = data[0]
    if cam_tag not in data:
        raise KeyError(f"Camera {cam_tag} not found. Available: {list(data.keys())}")
    cam = data[cam_tag]
    intrinsic = np.array(cam["camera_intrinsic"], dtype=np.float64)
    return intrinsic


def build_camera_matrix_from_image(img):
    """根据图像尺寸构造默认内参（中心为光心）"""
    h, w = img.shape[:2]
    fx = fy = max(w, h) * 0.5
    cx, cy = w / 2.0, h / 2.0
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)
    return K


def create_distort_map_fisheye(K, D, w, h):
    """
    鱼眼模型：创建畸变映射。
    对输出图像每个像素 (i,j)，其对应的无畸变源像素由 initUndistortRectifyMap 的逆过程求得。
    这里通过迭代：对每个输出像素，用 projectPoints 的逆思路，或直接构造 dist -> undist 的 map 再取逆。
    鱼眼 distort: 已知无畸变点 x,y，求畸变点 x',y'。undistort 是反过来的。
    OpenCV fisheye: projectPoints 将 3D 点投影到畸变平面；undistortPoints 将畸变平面点变回无畸变。
    所以：对于输出图像每个像素 (u,v)（视为畸变图像上的点），undistortPoints 得到无畸变归一化坐标，
    再乘 K 得到无畸变图像上的像素坐标，即 remap 的采样源。
    """
    # 生成输出图像每个像素的坐标网格
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    pts = pts.reshape(-1, 1, 2)

    # 将这些点视为畸变图像上的点，undistort 到无畸变
    pts_undist = cv2.fisheye.undistortPoints(pts, K, D)
    pts_undist = pts_undist.reshape(-1, 2)

    # 无畸变归一化坐标 -> 像素坐标
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    map_x = (pts_undist[:, 0] * fx + cx).reshape(h, w).astype(np.float32)
    map_y = (pts_undist[:, 1] * fy + cy).reshape(h, w).astype(np.float32)

    return map_x, map_y


def create_distort_map_pinhole(K, D, w, h):
    """
    OpenCV 标准 pinhole 径向+切向畸变模型。
    对输出图像每个像素 (i,j)（视为畸变图像上的点），undistortPoints 得到无畸变平面点，
    再投影到像素坐标，即 remap 的采样源。
    """
    x = np.arange(w, dtype=np.float32)
    y = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=1)
    pts = pts.reshape(-1, 1, 2)

    pts_undist = cv2.undistortPoints(pts, K, D, P=K)
    pts_undist = pts_undist.reshape(-1, 2)

    map_x = pts_undist[:, 0].reshape(h, w).astype(np.float32)
    map_y = pts_undist[:, 1].reshape(h, w).astype(np.float32)

    return map_x, map_y


def distort_image(img, map_x, map_y, border_mode=cv2.BORDER_REPLICATE):
    """根据 map 对图像施加畸变（remap 从无畸变图采样到畸变图）"""
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=border_mode)


def main():
    parser = argparse.ArgumentParser(description="对单张图片施加镜头畸变")
    parser.add_argument("--input", "-i", type=str, required=True, help="输入图片路径")
    parser.add_argument("--output", "-o", type=str, default=None, help="输出图片路径（默认：输入名_distorted.png）")
    parser.add_argument("--calib", type=str, default=None,
                        help="鱼眼标定文件路径（含 K, D, imageSize）")
    parser.add_argument("--camera_para", type=str, default=None,
                        help="pinhole camera_para 文件路径（如 camera_para_four.json）")
    parser.add_argument("--cam_tag", type=str, default="CAM_FRONT",
                        help="camera_para 中的相机标签")
    parser.add_argument("-k1", "--k1", type=float, default=None, help="径向畸变系数 k1（pinhole）")
    parser.add_argument("-k2", "--k2", type=float, default=None, help="径向畸变系数 k2（pinhole）")
    parser.add_argument("-k3", "--k3", type=float, default=0.0, help="径向畸变系数 k3（pinhole）")
    parser.add_argument("-p1", "--p1", type=float, default=0.0, help="切向畸变 p1（pinhole）")
    parser.add_argument("-p2", "--p2", type=float, default=0.0, help="切向畸变 p2（pinhole）")
    parser.add_argument("--model", type=str, choices=["pinhole", "fisheye"], default="pinhole",
                        help="畸变模型：pinhole（径向+切向）或 fisheye")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: 输入文件不存在: {args.input}")
        sys.exit(1)

    img = cv2.imread(args.input)
    if img is None:
        print(f"Error: 无法读取图片: {args.input}")
        sys.exit(1)

    h, w = img.shape[:2]

    if args.calib:
        # 鱼眼标定
        K, D, calib_size = load_fisheye_calib(args.calib)
        if (w, h) != tuple(calib_size):
            scale_x = w / calib_size[0]
            scale_y = h / calib_size[1]
            K = K.copy()
            K[0, 0] *= scale_x
            K[1, 1] *= scale_y
            K[0, 2] *= scale_x
            K[1, 2] *= scale_y
        map_x, map_y = create_distort_map_fisheye(K, D, w, h)
    elif args.camera_para:
        # pinhole camera_para，需指定 k1,k2 等（camera_para 通常无 D）
        K = load_pinhole_camera(args.camera_para, args.cam_tag)
        k1 = args.k1 if args.k1 is not None else 0.15
        k2 = args.k2 if args.k2 is not None else -0.05
        D = np.array([k1, k2, args.p1, args.p2, args.k3], dtype=np.float64)
        map_x, map_y = create_distort_map_pinhole(K, D, w, h)
    elif args.k1 is not None or args.k2 is not None:
        # 手动指定系数
        K = build_camera_matrix_from_image(img)
        k1 = args.k1 if args.k1 is not None else 0.1
        k2 = args.k2 if args.k2 is not None else -0.02
        D = np.array([k1, k2, args.p1, args.p2, args.k3], dtype=np.float64)
        map_x, map_y = create_distort_map_pinhole(K, D, w, h)
    else:
        print("Error: 请指定 --calib、--camera_para，或 -k1/-k2 畸变系数")
        sys.exit(1)

    out = distort_image(img, map_x, map_y)
    out_path = args.output or args.input.replace(".png", "_distorted.png").replace(".jpg", "_distorted.jpg")
    if out_path == args.input:
        out_path = args.input + "_distorted.png"
    cv2.imwrite(out_path, out)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

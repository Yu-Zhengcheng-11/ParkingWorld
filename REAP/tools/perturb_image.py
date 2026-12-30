"""
对单张图片施加扰动，支持两种模式：

1. 域自适应 (domain) - 感知模块 ProcessImage.domain_adaptation_with_noise：
   - 亮度、对比度、色彩、灰度、色温、高斯噪声、水平翻转

2. 目标车位位置 (target) - 环境 target_disturb，对目标车位 BEV 图做仿射变换：
   - 随机平移 + 随机旋转（与 env.apply_random_affine_perturbation 一致）

用法:
    # 域自适应扰动（默认）
    python tools/perturb_image.py -i image.png -o perturbed.png

    # 目标车位位置扰动
    python tools/perturb_image.py -i target_slot.png -o out.png --target

    # 目标扰动：指定平移像素和旋转角度（默认 10px, ±5°）
    python tools/perturb_image.py -i target.png -o out.png --target --translate 10 --rotate 5

    # 目标扰动：用物理距离换算像素（0.5m / 0.05 resolution = 10px）
    python tools/perturb_image.py -i target.png -o out.png --target --range 0.5 --resolution 0.05
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageEnhance

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def generate_normalized_weights():
    weights = np.random.rand(3)
    weights /= np.sum(weights)
    return weights


def apply_grayscale_with_custom_weights(image_pil):
    image_np = np.array(image_pil)
    r_weights = generate_normalized_weights()
    g_weights = generate_normalized_weights()
    b_weights = generate_normalized_weights()
    r_channel = np.dot(image_np, r_weights)
    g_channel = np.dot(image_np, g_weights)
    b_channel = np.dot(image_np, b_weights)
    image_np = np.stack([r_channel, g_channel, b_channel], axis=-1)
    return Image.fromarray(np.uint8(image_np))


def domain_adaptation_with_noise(
    image_pil,
    noise_factor=0.05,
    temperature_factor=0.1,
    prob_brightness=0.5,
    prob_contrast=0.6,
    prob_color=0.5,
    prob_grayscale=0.2,
    prob_temperature=0.5,
    prob_noise=0.5,
    prob_flip=0.5,
    force_all=False,
    rng=None,
):
    """
    对图像施加域自适应扰动，与 src/reap_utils/camera_utils.py 中 ProcessImage.domain_adaptation_with_noise 一致。

    Args:
        image_pil: PIL Image (RGB)
        noise_factor: 高斯噪声强度
        temperature_factor: 色温扰动范围
        prob_*: 各扰动的应用概率
        force_all: 若为 True，强制应用所有扰动（忽略概率）
        rng: 可选 numpy RandomState 或 Generator 用于可复现
    """
    if rng is None:
        rng = np.random.default_rng()

    def _rand():
        return float(rng.random())

    def _uniform(a, b):
        return float(rng.uniform(a, b))

    if force_all or _rand() < prob_brightness:
        enhancer = ImageEnhance.Brightness(image_pil)
        image_pil = enhancer.enhance(_uniform(0.5, 2.0))

    if force_all or _rand() < prob_contrast:
        enhancer = ImageEnhance.Contrast(image_pil)
        image_pil = enhancer.enhance(_uniform(0.5, 2.0))

    if force_all or _rand() < prob_color:
        enhancer = ImageEnhance.Color(image_pil)
        image_pil = enhancer.enhance(_uniform(0.5, 2.0))

    if force_all or _rand() < prob_grayscale:
        image_pil = apply_grayscale_with_custom_weights(image_pil)

    if force_all or _rand() < prob_temperature:
        image_np = np.array(image_pil)
        temp_factor = _uniform(1 - temperature_factor, 1 + temperature_factor)
        image_np = np.clip(image_np * temp_factor, 0, 255).astype(np.uint8)
        image_pil = Image.fromarray(image_np)

    if force_all or _rand() < prob_noise:
        image_np = np.array(image_pil)
        row, col, ch = image_np.shape
        noise = rng.normal(0, noise_factor * 255, (row, col, ch))
        image_np = np.clip(image_np + noise, 0, 255).astype(np.uint8)
        image_pil = Image.fromarray(image_np)

    if force_all or _rand() < prob_flip:
        image_np = np.array(image_pil)
        image_np = image_np[..., ::-1]
        image_pil = Image.fromarray(image_np)

    return image_pil


def apply_target_position_perturbation(
    image,
    max_translate_px=10,
    max_rotate_deg=5,
    fill_value=255,
    interp="nearest",
    rng=None,
):
    """
    对目标车位 BEV 图像施加随机平移和旋转扰动。
    与 src/env/env.py 中 apply_random_affine_perturbation 一致。

    Args:
        image: numpy array (H, W) 或 (H, W, C)，或 PIL Image
        max_translate_px: 最大平移像素数（±）
        max_rotate_deg: 最大旋转角度（±°，度）
        fill_value: 填充值（目标图通常白底 255）
        interp: "nearest" 与 env 一致，边缘块状；"linear" 更平滑
        rng: 可选 numpy RandomGenerator

    Returns:
        PIL Image 或 numpy array（与输入类型一致）
    """
    if rng is None:
        rng = np.random.default_rng()

    is_pil = isinstance(image, Image.Image)
    if is_pil:
        img_np = np.array(image)
    else:
        img_np = np.asarray(image)

    h, w = img_np.shape[:2]
    center = (w / 2.0, h / 2.0)

    tx = float(rng.uniform(-max_translate_px, max_translate_px))
    ty = float(rng.uniform(-max_translate_px, max_translate_px))
    angle = float(rng.uniform(-max_rotate_deg, max_rotate_deg))

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty

    interp_flag = cv2.INTER_LINEAR if interp == "linear" else cv2.INTER_NEAREST
    border_val = (fill_value,) * img_np.shape[2] if img_np.ndim == 3 else fill_value
    out = cv2.warpAffine(
        img_np,
        M,
        (w, h),
        flags=interp_flag,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )

    if is_pil:
        return Image.fromarray(out)
    return out


def main():
    parser = argparse.ArgumentParser(description="对单张图片施加扰动（域自适应 或 目标车位位置）")
    parser.add_argument("--input", "-i", type=str, required=True, help="输入图片路径")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出图片路径（默认：输入名_perturbed.png）")
    parser.add_argument("--target", "-t", action="store_true",
                        help="目标车位位置扰动（平移+旋转），否则为域自适应扰动")
    # 域自适应参数
    parser.add_argument("--noise", type=float, default=0.05, help="[domain] 高斯噪声强度（默认 0.05）")
    parser.add_argument("--temp", "--temperature", dest="temp", type=float, default=0.1,
                        help="[domain] 色温扰动范围（默认 0.1）")
    parser.add_argument("--all", action="store_true",
                        help="[domain] 强制应用所有扰动")
    # 目标车位位置参数
    parser.add_argument("--translate", type=float, default=None,
                        help="[target] 最大平移像素数（默认 10，或由 --range/--resolution 计算）")
    parser.add_argument("--rotate", type=float, default=5,
                        help="[target] 最大旋转角度（±°，默认 5）")
    parser.add_argument("--range", type=float, default=0.5,
                        help="[target] 物理扰动距离 m，与 --resolution 一起换算为像素")
    parser.add_argument("--resolution", type=float, default=0.05,
                        help="[target] BEV 分辨率 m/pixel（默认 0.05）")
    parser.add_argument("--fill", type=float, default=255,
                        help="[target] 填充值，目标图白底用 255（默认 255）")
    parser.add_argument("--interp", type=str, choices=["nearest", "linear"], default="linear",
                        help="[target] 插值：nearest 与 env 一致但边缘块状，linear 更平滑（默认 linear）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（可选，用于复现）")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: 输入文件不存在: {args.input}")
        sys.exit(1)

    rng = np.random.default_rng(args.seed) if args.seed is not None else None

    if args.target:
        img = cv2.imread(args.input)
        if img is None:
            img = np.array(Image.open(args.input))
        max_translate = args.translate
        if max_translate is None:
            max_translate = int(args.range / args.resolution)
        out = apply_target_position_perturbation(
            img,
            max_translate_px=int(max_translate),
            max_rotate_deg=args.rotate,
            fill_value=int(args.fill),
            interp=args.interp,
            rng=rng,
        )
        if isinstance(out, np.ndarray):
            out = Image.fromarray(
                cv2.cvtColor(out, cv2.COLOR_BGR2RGB) if out.ndim == 3 else out
            )
    else:
        img = Image.open(args.input)
        if img.mode != "RGB":
            img = img.convert("RGB")
        out = domain_adaptation_with_noise(
            img,
            noise_factor=args.noise,
            temperature_factor=args.temp,
            force_all=args.all,
            rng=rng,
        )

    out_path = args.output or args.input.replace(".png", "_perturbed.png").replace(".jpg", "_perturbed.jpg")
    if out_path == args.input:
        out_path = args.input + "_perturbed.png"

    out.save(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

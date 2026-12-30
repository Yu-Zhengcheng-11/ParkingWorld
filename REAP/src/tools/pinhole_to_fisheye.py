from __future__ import annotations

"""
Create a fisheye-style view from a pinhole image.

Example:
    cd /path/to/ParkingWorld
    python3 REAP/src/tools/pinhole_to_fisheye.py

The script uses an inverse fisheye projection with a circular lens mask and
vignetting to create a compact fisheye-like image.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_size(text: str) -> tuple[int, int]:
    try:
        w_str, h_str = text.lower().split("x", 1)
        width = int(w_str)
        height = int(h_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("size must look like WIDTHxHEIGHT") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("size values must be positive")
    return width, height


def center_crop_for_aspect(image: np.ndarray, aspect: float, center_y: float) -> np.ndarray:
    height, width = image.shape[:2]
    crop_width = width
    crop_height = int(round(crop_width / aspect))
    if crop_height > height:
        crop_height = height
        crop_width = int(round(crop_height * aspect))

    cx = width // 2
    cy = int(round(height * center_y))
    x0 = int(np.clip(cx - crop_width // 2, 0, width - crop_width))
    y0 = int(np.clip(cy - crop_height // 2, 0, height - crop_height))
    return image[y0 : y0 + crop_height, x0 : x0 + crop_width]


def make_fisheye(
    image: np.ndarray,
    output_size: tuple[int, int],
    half_fov_deg: float,
    lens_scale: float,
    vignette_strength: float,
    blur_sigma: float,
    label: str,
) -> np.ndarray:
    out_w, out_h = output_size
    image = center_crop_for_aspect(image, out_w / out_h, center_y=0.55)
    src_h, src_w = image.shape[:2]

    yy, xx = np.indices((out_h, out_w), dtype=np.float32)
    cx = (out_w - 1) * 0.5
    cy = (out_h - 1) * 0.5

    radius = min(out_w, out_h) * 0.5 * lens_scale
    rx = radius
    ry = radius
    nx = (xx - cx) / rx
    ny = (yy - cy) / ry
    r = np.sqrt(nx * nx + ny * ny)
    phi = np.arctan2(ny, nx)

    half_fov = np.deg2rad(half_fov_deg)
    src_r = np.tan(np.minimum(r, 1.0) * half_fov) / np.tan(half_fov)
    src_x = (np.cos(phi) * src_r + 1.0) * 0.5 * (src_w - 1)
    src_y = (np.sin(phi) * src_r + 1.0) * 0.5 * (src_h - 1)

    valid = r <= 1.0
    src_x = np.where(valid, src_x, -1).astype(np.float32)
    src_y = np.where(valid, src_y, -1).astype(np.float32)

    fisheye = cv2.remap(
        image,
        src_x,
        src_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    lens_mask = np.clip(1.0 - (np.maximum(r - 0.965, 0.0) / 0.035), 0.0, 1.0)
    lens_mask = cv2.GaussianBlur(lens_mask, (0, 0), 1.2)
    vignette = np.clip(1.0 - vignette_strength * np.power(np.clip(r, 0.0, 1.0), 2.2), 0.0, 1.0)
    shading = (lens_mask * vignette).astype(np.float32)

    fisheye = fisheye.astype(np.float32) * shading[..., None]
    fisheye = np.clip(fisheye, 0, 255).astype(np.uint8)

    if blur_sigma > 0:
        fisheye = cv2.GaussianBlur(fisheye, (0, 0), blur_sigma)

    # Add a subtle lens rim, similar to camera monitor frames.
    rim = np.zeros((out_h, out_w), dtype=np.uint8)
    cv2.ellipse(
        rim,
        (int(cx), int(cy)),
        (int(rx), int(ry)),
        0,
        0,
        360,
        255,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    fisheye[rim > 0] = (fisheye[rim > 0] * 0.45).astype(np.uint8)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(out_h / 360.0 * 0.65, 0.45)
        thickness = max(int(round(out_h / 240.0)), 1)
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        org = ((out_w - tw) // 2, max(th + 10, int(out_h * 0.08)))
        cv2.putText(fisheye, label, org, font, font_scale, (245, 245, 245), thickness, cv2.LINE_AA)

    return fisheye


def build_arg_parser() -> argparse.ArgumentParser:
    default_input = Path(__file__).resolve().parents[3] / "RA-L" / "ieeeconf" / "images" / "pinhole.jpg"
    default_output = Path(__file__).resolve().parent / "pinhole_fisheye.jpg"

    parser = argparse.ArgumentParser(description="Convert a pinhole image to a fisheye-style image.")
    parser.add_argument("--input", default=str(default_input), help="Input pinhole image path.")
    parser.add_argument("--output", default=str(default_output), help="Output image path.")
    parser.add_argument(
        "--size",
        type=parse_size,
        default=None,
        help="Output size, e.g. 900x900. Default: keep input image size.",
    )
    parser.add_argument("--half-fov", type=float, default=78.0, help="Synthetic fisheye half-FOV in degrees.")
    parser.add_argument(
        "--lens-scale",
        type=float,
        default=1.35,
        help="Lens radius scale within the output frame. Values above 1.0 may extend past the image boundary.",
    )
    parser.add_argument("--vignette", type=float, default=0.5, help="Edge darkening strength.")
    parser.add_argument("--blur", type=float, default=0.35, help="Final Gaussian blur sigma.")
    parser.add_argument("--label", default="", help="Optional camera label. Default: disabled.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Input image not found or unreadable: {input_path}")

    output_size = args.size
    if output_size is None:
        input_h, input_w = image.shape[:2]
        output_size = (input_w, input_h)

    result = make_fisheye(
        image=image,
        output_size=output_size,
        half_fov_deg=args.half_fov,
        lens_scale=args.lens_scale,
        vignette_strength=args.vignette,
        blur_sigma=args.blur,
        label=args.label,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result):
        raise IOError(f"Failed to write output image: {output_path}")
    print(f"Saved fisheye image to {output_path}")


if __name__ == "__main__":
    main()

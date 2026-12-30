"""
Draw an elevation map with a right-side colorbar.

Example:
    cd /path/to/ParkingWorld
    /usr/bin/python3 REAP/src/tools/draw_elevation_map.py

    /usr/bin/python3 REAP/src/tools/draw_elevation_map.py \
        --input scene/qiyu_danshui/sim_toolkit/elevation_map.png \
        --info scene/qiyu_danshui/sim_toolkit/elevation_map_info.yaml \
        --output REAP/src/tools/qiyu_danshui_elevation_with_colorbar.png
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "scene" / "qiyu_miyuan" / "sim_toolkit" / "elevation_map.png"
DEFAULT_OUTPUT = Path(__file__).with_name("elevation_map_with_colorbar.png")


def read_thresholds(info_path):
    thresholds = {}
    with open(info_path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip()
            if key in ("low_threshold", "high_threshold"):
                thresholds[key] = float(value.strip())

    missing = {"low_threshold", "high_threshold"} - set(thresholds)
    if missing:
        raise ValueError(f"Missing keys in {info_path}: {', '.join(sorted(missing))}")
    return thresholds["low_threshold"], thresholds["high_threshold"]


def load_elevation_map(image_path, info_path, invert_sign=True, mask_zero=True):
    image = Image.open(image_path).convert("L")
    raw = np.asarray(image, dtype=np.uint8)
    normalized = raw.astype(np.float32) / 255.0
    low_threshold, high_threshold = read_thresholds(info_path)
    elevation = normalized * (high_threshold - low_threshold) + low_threshold
    if invert_sign:
        elevation = -elevation
        low_threshold, high_threshold = -high_threshold, -low_threshold
    if mask_zero:
        elevation = np.ma.masked_where(raw == 0, elevation)
    return elevation, low_threshold, high_threshold


def draw_elevation_map(
    input_path,
    info_path,
    output_path,
    cmap="turbo",
    dpi=260,
    invert_sign=True,
    mask_zero=True,
):
    elevation, low_threshold, high_threshold = load_elevation_map(
        input_path,
        info_path,
        invert_sign=invert_sign,
        mask_zero=mask_zero,
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=dpi)
    fig.patch.set_facecolor("white")
    colormap = plt.get_cmap(cmap).copy()
    colormap.set_bad("white")

    image = ax.imshow(
        elevation,
        cmap=colormap,
        vmin=low_threshold,
        vmax=high_threshold,
        interpolation="nearest",
    )
    ax.set_axis_off()

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.025)
    colorbar.set_label("Elevation (m)", rotation=90, labelpad=10)
    colorbar.ax.tick_params(labelsize=8, length=3)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Save an elevation-map visualization with a right-side colorbar.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help=f"Input grayscale elevation map. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--info",
        default=None,
        help="Elevation info YAML. Default: elevation_map_info.yaml next to input.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"Output image path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--cmap",
        default="turbo",
        help="Matplotlib colormap name. Default: turbo",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=260,
        help="Output image DPI. Default: 260",
    )
    parser.add_argument(
        "--keep-original-sign",
        action="store_true",
        help="Do not invert the elevation sign. By default, stored values are negated.",
    )
    parser.add_argument(
        "--show-zero-values",
        action="store_true",
        help="Show raw zero pixels instead of masking them as white no-data regions.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    input_path = Path(args.input)
    info_path = Path(args.info) if args.info else input_path.with_name("elevation_map_info.yaml")
    output_path = Path(args.output)

    draw_elevation_map(
        input_path=input_path,
        info_path=info_path,
        output_path=output_path,
        cmap=args.cmap,
        dpi=args.dpi,
        invert_sign=not args.keep_original_sign,
        mask_zero=not args.show_zero_values,
    )
    print(f"Saved elevation map with colorbar to {output_path}")


if __name__ == "__main__":
    main()

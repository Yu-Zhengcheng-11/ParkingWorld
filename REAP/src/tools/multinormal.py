"""
Draw a clean multimodal normal-mixture distribution and save it as an image.

The output intentionally contains no axes, ticks, labels, title, or grid.
Only the distribution curve and a light fill beneath it are rendered.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def normal_pdf(x, mean, std):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2.0 * np.pi))


def mixture_pdf(x):
    components = (
        (0.28, -2.7, 0.42),
        (0.20, -1.0, 0.62),
        (0.34, 1.35, 0.48),
        (0.18, 3.0, 0.72),
    )

    y = np.zeros_like(x)
    for weight, mean, std in components:
        y += weight * normal_pdf(x, mean, std)
    return y


def draw_multinormal(output_path, dpi=220):
    x = np.linspace(-4.4, 4.6, 1200)
    y = mixture_pdf(x)

    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.fill_between(x, y, 0, color="#9ecae1", alpha=0.34, linewidth=0)
    ax.plot(x, y, color="#1f4e79", linewidth=3.0)

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(0, y.max() * 1.08)
    ax.axis("off")

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Save a clean multimodal normal-mixture distribution image.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(Path(__file__).with_name("multinormal.png")),
        help="Output image path. Default: src/tools/multinormal.png",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="Output image DPI. Default: 220",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    draw_multinormal(args.output, dpi=args.dpi)
    print(f"Saved multinormal distribution to {args.output}")


if __name__ == "__main__":
    main()

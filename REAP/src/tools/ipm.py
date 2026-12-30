"""
Generate a surround-view IPM image from four camera images.

Example:
    cd /path/to/ParkingWorld/REAP
    python src/tools/ipm.py \
        --front front.png --left left.png --right right.png --back back.png \
        --output ipm.png
"""

import argparse
import os
import sys
from pathlib import Path

import cv2


CAMERA_NAMES = ("CAM_FRONT", "CAM_LEFT", "CAM_RIGHT", "CAM_BACK")


def _repo_paths():
    this_file = Path(__file__).resolve()
    src_dir = this_file.parents[1]
    repo_dir = src_dir.parent
    simulator_dir = src_dir / "simulator"
    return repo_dir, src_dir, simulator_dir


def _setup_import_path():
    _, src_dir, simulator_dir = _repo_paths()
    for path in (str(src_dir), str(simulator_dir)):
        if path not in sys.path:
            sys.path.insert(0, path)


def _default_camera_para():
    _, src_dir, _ = _repo_paths()
    return src_dir / "simulator" / "render_gs" / "camera_para_four.json"


def _read_image(path, camera_name):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"{camera_name} image not found or unreadable: {path}")
    return image


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Generate and save an IPM image from four camera images.",
    )
    parser.add_argument("--front", required=True, help="Path to CAM_FRONT image.")
    parser.add_argument("--left", required=True, help="Path to CAM_LEFT image.")
    parser.add_argument("--right", required=True, help="Path to CAM_RIGHT image.")
    parser.add_argument("--back", required=True, help="Path to CAM_BACK image.")
    parser.add_argument(
        "-o",
        "--output",
        default="ipm.png",
        help="Output IPM image path. Default: ipm.png",
    )
    parser.add_argument(
        "--camera_para",
        default=str(_default_camera_para()),
        help="Camera parameter JSON. Default: project camera_para_four.json",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=0.06,
        help="IPM resolution in meters per pixel. Default: 0.06",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    _setup_import_path()
    from config.config_utils import VehicleConfig
    from sim_utils.IPM import IPM

    image_dict = {
        "CAM_FRONT": _read_image(args.front, "CAM_FRONT"),
        "CAM_LEFT": _read_image(args.left, "CAM_LEFT"),
        "CAM_RIGHT": _read_image(args.right, "CAM_RIGHT"),
        "CAM_BACK": _read_image(args.back, "CAM_BACK"),
    }

    missing = [name for name in CAMERA_NAMES if name not in image_dict]
    if missing:
        raise ValueError(f"Missing camera images: {', '.join(missing)}")

    ipm = IPM(
        vehicle_cfg=VehicleConfig(),
        cam_info_path=args.camera_para,
        resolution=args.resolution,
    )
    ipm_image = ipm.get_ipm_image(image_dict)

    output_path = Path(args.output)
    if output_path.parent != Path("."):
        os.makedirs(output_path.parent, exist_ok=True)

    if not cv2.imwrite(str(output_path), ipm_image):
        raise IOError(f"Failed to write IPM image: {output_path}")

    print(f"Saved IPM image to {output_path}")


if __name__ == "__main__":
    main()

"""
HITL 训练前车位选择：生成网页端 BEV 叠加层所需数据，并校验用户提交的可训练车位列表。
"""

from __future__ import annotations

import base64
import os
from typing import Any, Dict, List, Tuple

import cv2
from shapely.geometry import Polygon

from src.env.env import Environment
from src.simulator.sim_toolkit_main import BEVGenerator


def build_slot_selection_payload_from_env(env: Environment) -> Dict[str, Any]:
    """为每个已加载场景生成语义 BEV（JPEG base64）及全部车位多边形（像素坐标）、尺寸是否过小标记。"""
    env.ensure_sim_toolkits_loaded()

    vehicle_cfg = env.env_cfg.simulator.vehicle
    min_ratio = float(getattr(env.env_cfg.simulator, "min_slot_vehicle_area_ratio", 1.0))
    vehicle_area = float(vehicle_cfg.length * vehicle_cfg.width)
    min_slot_area = min_ratio * vehicle_area if min_ratio > 1.0 else 0.0

    scenes_out: List[Dict[str, Any]] = []
    for scene_id, sim_toolkit in enumerate(env.sim_toolkit_obj_list):
        bev = sim_toolkit.bev_obj
        bev.generate_heatmap_img()
        img = bev.semantic_bev_image
        if img is None:
            raise RuntimeError(f"scene {scene_id}: semantic_bev_image is None")
        h, w = img.shape[:2]
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("JPEG encode failed for slot picker BEV")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        slots: List[Dict[str, Any]] = []
        for idx, label in enumerate(bev.label_2d_obj.label_info):
            if not BEVGenerator._is_slot(label):
                continue
            wl = bev.label_2d_obj.label_info_in_world[idx]
            poly_w = Polygon(wl["points"])
            too_small = min_slot_area > 0 and float(poly_w.area) < min_slot_area
            name = label.get("name", str(idx))
            px = label["points"]
            polygon = [[float(p[0]), float(p[1])] for p in px]
            slots.append(
                {
                    "slot_index": int(idx),
                    "name": name,
                    "polygon": polygon,
                    "too_small": bool(too_small),
                }
            )

        boundaries: List[Dict[str, Any]] = []
        for idx, label in enumerate(bev.label_2d_obj.label_info):
            if label.get("label") != "boundary":
                continue
            px = label.get("points")
            if not px or len(px) < 3:
                continue
            polygon = [[float(p[0]), float(p[1])] for p in px]
            boundaries.append({"boundary_index": int(idx), "polygon": polygon})

        scenes_out.append(
            {
                "scene_id": scene_id,
                "scene_name": os.path.basename(env.scene_path_list[scene_id].rstrip("/")),
                "scene_path": env.scene_path_list[scene_id],
                "image_b64": b64,
                "width": w,
                "height": h,
                "slots": slots,
                "boundaries": boundaries,
            }
        )

    return {
        "vehicle_area_m2": vehicle_area,
        "min_slot_vehicle_area_ratio": min_ratio,
        "scenes": scenes_out,
    }


def validate_trainable_slot_picks(
    payload: Dict[str, Any], picks: List[List[int]]
) -> List[Tuple[int, int]]:
    """校验用户提交的 (scene_id, slot_index) 列表：须存在于 payload 且非 too_small。"""
    valid_keys = set()
    for sc in payload["scenes"]:
        sid = int(sc["scene_id"])
        for sl in sc["slots"]:
            if sl["too_small"]:
                continue
            valid_keys.add((sid, int(sl["slot_index"])))

    out: List[Tuple[int, int]] = []
    seen = set()
    for p in picks:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            continue
        key = (int(p[0]), int(p[1]))
        if key in valid_keys and key not in seen:
            seen.add(key)
            out.append(key)
    return out

"""
Public Simulator Interface for ParkingWorld / REAP.

This module defines the interface contract between the REAP reinforcement
learning / HITL framework and a 3D Gaussian Splatting (3DGS) parking simulator
backend. Internal simulation, rendering, and map-processing implementations are
intentionally encapsulated and not included in this public release.

To integrate your own 3DGS simulator backend, subclass `SimToolkit` (and
optionally `BEVGenerator` / `SimToolkitInterface`) and implement the abstract
methods below. See `src/simulator/README.md` for details on the expected 3DGS
scene layout and observation formats.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

import numpy as np

from src.config.config_utils import (
    ActionConfig,
    BEVConfig,
    SimulatorConfig,
    VehicleConfig,
)


@dataclass
class SimToolkitConfig:
    """Configuration passed to the 3DGS simulator backend."""

    process_index: int = 0
    camera_para: str = ""
    scene_path: str = ""
    gaussian_project_dir: str = ""

    use_collision_detection: bool = True
    render_type: str = "2d"  # "2d" or "2.5d"
    tyre_threshold: float = -0.15

    thread_processing: bool = False
    render_frame_rate: int = 10
    use_camera: bool = True

    # Optional static/dynamic 3DGS object assets:
    #   static:  {"obj_id": {"ply": "/path/to/obj.ply", "pose": (x, y, yaw)}}
    #   dynamic: {"obj_id": "/path/to/obj.ply"}
    gaussian_ply_dict_static_obj: Dict[str, Any] = field(default_factory=dict)
    gaussian_ply_dict_dynamic_obj: Dict[str, str] = field(default_factory=dict)

    third_persp_camera_para: str = ""
    eval_third_person_ego_gs_ply: str = ""
    eval_third_person_slot_follow_ego: bool = False

    simulator: SimulatorConfig = field(
        default_factory=lambda: SimulatorConfig(
            gaussian_sh_degree=0,
            gaussian_white_background=True,
            vehicle=VehicleConfig(
                wheel_base=2.65,
                front_hang=0.94,
                rear_hang=0.925,
                width=1.86,
                tyre_base=1.60,
                tyre_radius=0.375,
                height=1.69,
            ),
        )
    )

    action: ActionConfig = field(
        default_factory=lambda: ActionConfig(
            max_speed_value=2.5,
            max_steer_degree=25,
        )
    )

    gaussian_background_dict: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.scene_path:
            ply_path = os.path.join(
                self.scene_path,
                "ret_3dgs_original",
                "point_cloud",
                "iteration_30000",
                "point_cloud.ply",
            )
            self.gaussian_background_dict = {"background": ply_path}


class SimToolkitInterface(ABC):
    """Abstract runtime state & visualization bridge exposed by `SimToolkit`."""

    gs_images: Optional[Dict[str, np.ndarray]] = None
    gs_depth_images: Optional[Dict[str, np.ndarray]] = None
    occ_image: Optional[np.ndarray] = None
    psd_image: Optional[np.ndarray] = None
    target_image: Optional[np.ndarray] = None
    semantic_image: Optional[np.ndarray] = None
    third_pers_image: Optional[np.ndarray] = None
    ipm_image: Optional[np.ndarray] = None
    third_pers_flag: bool = False

    @abstractmethod
    def get_pose_2d(self) -> Any:
        """Return the current ego 2D pose."""

    @abstractmethod
    def get_esdf_value(self) -> float:
        """Return the signed distance to the nearest obstacle (meters)."""

    @abstractmethod
    def get_global_map(self) -> np.ndarray:
        """Return the global bird's-eye visualization map."""


class BEVGenerator(ABC):
    """Abstract BEV / parking-slot metadata generator interface."""

    semantic_bev_image: Optional[np.ndarray] = None
    label_2d_obj: Any = None
    index2name: Dict[int, str] = {}
    target_index: Optional[int] = None

    @staticmethod
    def _is_slot(label: Dict[str, Any]) -> bool:
        """Return True if a semantic label entry represents a parking slot."""
        label_name = str(label.get("label", ""))
        return ("slot" in label_name) or ("mech" in label_name)

    @abstractmethod
    def generate_heatmap_img(
        self, exclude_slot_indices: Optional[Sequence[int]] = None
    ) -> None:
        """Generate semantic / PSD / target BEV heatmap images."""

    @abstractmethod
    def get_valid_slot_indices(self) -> List[int]:
        """Return the list of valid trainable/evaluable parking slot indices."""


class SimToolkit(ABC):
    """
    Abstract 3DGS Parking Simulator Interface.

    Subclasses must implement the lifecycle, stepping, observation, and
    geometric query methods below. Instantiating `SimToolkit` directly raises
    `NotImplementedError` because the proprietary simulator backend is omitted
    from this public release.
    """

    def __init__(
        self,
        sim_toolkit_cfg: SimToolkitConfig,
        interaction_select: bool = True,
        dataset_name: str = "expert",
        generate_tag: Tuple[str, ...] = (
            "CAM_FRONT",
            "CAM_LEFT",
            "CAM_RIGHT",
            "CAM_BACK",
            "occ",
            "psd",
            "target",
            "actions",
            "pose_2d",
        ),
    ) -> None:
        self.sim_toolkit_cfg = sim_toolkit_cfg
        self.interaction_select = interaction_select
        self.dataset_name = dataset_name
        self.generate_tag = generate_tag

        self.state2d: Any = None
        self.target_index: Optional[int] = None
        self.bev_obj: Optional[BEVGenerator] = None
        self.pcl_image_obj: Any = None
        self.occ_2d_obj: Any = None
        self.keyboard_thread_obj: Any = None
        self.sim_toolkit_interface_obj: Optional[SimToolkitInterface] = None

        if type(self) is SimToolkit:
            raise NotImplementedError(
                "SimToolkit is an abstract interface in this public release. "
                "Please provide a concrete 3DGS simulator backend implementing "
                "`SimToolkit` (see `src/simulator/README.md`)."
            )

    # ------------------------------------------------------------------
    # Lifecycle & stepping
    # ------------------------------------------------------------------
    @abstractmethod
    def reset_simulator(
        self,
        reset_mode: str,
        target_index: Optional[int] = None,
        set_planning_flag: bool = False,
    ) -> None:
        """Reset ego pose, target slot, and scene state for a new episode."""

    @abstractmethod
    def run(
        self,
        action: Optional[Sequence[float]] = None,
        fast_yield: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Advance the simulator by one control step `[speed, steer]` and yield
        an observation dictionary containing rendered 3DGS camera images and
        auxiliary BEV/state fields.
        """

    @abstractmethod
    def pend(self) -> None:
        """Pause background rendering/publishing threads when switching scenes."""

    @abstractmethod
    def release(self) -> None:
        """Release GPU/CPU resources held by the simulator."""

    # ------------------------------------------------------------------
    # Geometric & reward queries
    # ------------------------------------------------------------------
    @abstractmethod
    def get_collision(self) -> bool:
        """Return True if the ego vehicle collides with an obstacle."""

    @abstractmethod
    def get_overlap_with_target_slot(self) -> float:
        """Return the IoU / overlap ratio between ego footprint and target slot."""

    @abstractmethod
    def get_distance_and_angle_with_target_slot(self) -> Tuple[float, float]:
        """Return `(distance_meters, heading_diff_radians)` to target slot."""

    @abstractmethod
    def get_target_polygon_in_world(self) -> np.ndarray:
        """Return target slot polygon vertices in world coordinates `(N, 2)`."""

    @abstractmethod
    def get_target_polygon_in_ego(self) -> np.ndarray:
        """Return target slot polygon vertices in ego coordinates `(N, 2)`."""

    @abstractmethod
    def get_target_rad_in_world(self) -> float:
        """Return target slot heading in world frame (radians)."""

    @abstractmethod
    def get_target_rad_in_ego(self) -> float:
        """Return target slot heading relative to ego frame (radians)."""

    # ------------------------------------------------------------------
    # Auxiliary reference planner hooks
    # ------------------------------------------------------------------
    @abstractmethod
    def get_planning_ret(self) -> Any:
        """Return reference planner trajectory to the target slot."""

    @abstractmethod
    def get_planning_flag(self) -> bool:
        """Return whether reference planning is enabled."""

    @abstractmethod
    def set_planning_flag(self, flag: bool) -> None:
        """Enable or disable reference planning."""

"""
Template for `meta_config.py`.
Copy this file to `meta_config.py` and configure your local paths, or override
them via environment variables (`PARKING_PARENT_DIR`, `PARKING_REPLAY_MEMORY_PATH`,
`GAUSSIAN_PROJECT_DIR`).
"""

from dataclasses import dataclass
import os


@dataclass
class MetaConfig:
    parent_project_dir: str = "/path/to/ParkingWorld"
    project_name: str = "REAP"
    replay_memory_path: str = "/path/to/replay_memory"
    gaussian_project_dir: str = "/path/to/gaussian-splatting"

    project_dir: str = os.path.join(parent_project_dir, project_name)

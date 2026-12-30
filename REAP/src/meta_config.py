"""
Project path configuration.
Copy `meta_config_template.py` to `meta_config.py` (or set environment variables)
to configure local paths for scenes, replay memory, and 3DGS renderer.
"""

from dataclasses import dataclass
import os


_DEFAULT_REAP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT_PARENT_DIR = os.path.dirname(_DEFAULT_REAP_DIR)


@dataclass
class MetaConfig:
    parent_project_dir: str = os.environ.get("PARKING_PARENT_DIR", _DEFAULT_PARENT_DIR)
    project_name: str = os.environ.get("PARKING_PROJECT_NAME", "REAP")
    replay_memory_path: str = os.environ.get(
        "PARKING_REPLAY_MEMORY_PATH",
        os.path.join(_DEFAULT_PARENT_DIR, "replay_memory"),
    )
    gaussian_project_dir: str = os.environ.get(
        "GAUSSIAN_PROJECT_DIR",
        "/path/to/gaussian-splatting",
    )

    project_dir: str = os.path.join(parent_project_dir, project_name)

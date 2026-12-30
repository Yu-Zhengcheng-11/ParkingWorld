"""
ParkingWorld 3DGS Simulator Public Interface.

This package exposes only the public configuration and abstract interfaces
(`SimToolkitConfig`, `SimToolkit`, `BEVGenerator`) required by REAP's
training, evaluation, and HITL pipelines. Internal simulator implementation
details are intentionally omitted.
"""

from .sim_toolkit_main import (
    BEVGenerator,
    SimToolkit,
    SimToolkitConfig,
    SimToolkitInterface,
)

__all__ = [
    "SimToolkitConfig",
    "SimToolkit",
    "SimToolkitInterface",
    "BEVGenerator",
]

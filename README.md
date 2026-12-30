# ParkingWorld: End-to-End Autonomous Parking Reinforcement Learning from Corrective Experience in 3DGS Simulation

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://yu-zhengcheng-11.github.io/ParkingWorld/)
[![Release](https://img.shields.io/badge/Release-v1.0.0-green)](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0)

This repository contains the official public release for **ParkingWorld** (IEEE RA-L 2026).

## Repository Structure

```text
ParkingWorld/
├── index.html, styles.css, script.js, assets/   # Project webpage (GitHub Pages)
├── REAP/                                        # End-to-end RL / HITL training, evaluation & inference code
│   └── src/simulator/                           # Public 3DGS simulator interface & camera calibration files
└── catkin_parking_control_ws/                   # ROS (Noetic) control & real-vehicle deployment workspace
```

## 3DGS Simulator, Scenes & Pretrained Weights

- **Simulator Interface**: Internal simulator implementation code is encapsulated; `REAP/src/simulator/` exposes the public interface (`SimToolkit`, `SimToolkitConfig`, `BEVGenerator`, `SimToolkitInterface`) and camera calibration files (`render_gs/camera_para_*.json`). See [REAP/src/simulator/README.md](REAP/src/simulator/README.md) for integration details.
- **Pretrained Checkpoint** ([Download from Release v1.0.0](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0)):
  - `SAC.pt` — Corrective-RL trained end-to-end parking policy. Place under `<PARKING_PARENT_DIR>/pretrained_model/e2e/SAC.pt`.
- **3DGS Scenes** ([Download from Release v1.0.0](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0), containing `ret_3dgs_original/` only):
  - `xingzhenglou_3dgs.zip` -> extract to `<PARKING_PARENT_DIR>/scene/xingzhenglou/`
  - `huanjingxi_u_3dgs.zip` -> extract to `<PARKING_PARENT_DIR>/scene/huanjingxi_u/`

## Quick Start

1. **Configure Paths**: Edit `REAP/src/meta_config.py` (or set `PARKING_PARENT_DIR`, `PARKING_REPLAY_MEMORY_PATH`, `GAUSSIAN_PROJECT_DIR`).
2. **RL / HITL Setup**: Follow [REAP/readme.md](REAP/readme.md) to create the conda environment and build `REAP/ext`.
3. **ROS Control Workspace**:
   ```bash
   cd catkin_parking_control_ws
   catkin_make
   source devel/setup.bash
   ```

## Citation

```bibtex
@article{parkingworld2026,
  title   = {ParkingWorld: End-to-End Autonomous Parking Reinforcement Learning from Corrective Experience in 3DGS Simulation},
  author  = {Yu, Zhengcheng and Li, Changze and Liu, Haoran and Qin, Tong},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026}
}
```

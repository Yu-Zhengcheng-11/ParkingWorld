# 3DGS Simulator (Precompiled Binary Release) & Scene Specification

To protect proprietary simulator source code while allowing full closed-loop reproduction, `REAP/src/simulator/` provides:

- **Precompiled Cython `.so` binaries** for **Linux x86_64 + Python 3.8** (`*.cpython-38-x86_64-linux-gnu.so`) covering `sim_toolkit_main`, `render_gs`, `sim_utils`, `planner`, and `config`.
- **Public type stub / interface**: [sim_toolkit_main.pyi](sim_toolkit_main.pyi) documenting `SimToolkit`, `SimToolkitConfig`, `BEVGenerator`, and `SimToolkitInterface`.
- **Camera calibration & vehicle configs**: `render_gs/camera_para_*.json`, `render_gs/vehicle.json`.

## 1. Runtime Requirements

- **OS / Python**: Linux `x86_64`, Python `3.8` (recommended: Conda env from `REAP/environment_py38.yml`).
- **ROS**: ROS Noetic (`rospy`, with `roscore` running).
- **3DGS Renderer**: Official [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) cloned locally with its CUDA extensions installed (`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`), and its path set via `export GAUSSIAN_PROJECT_DIR=/path/to/gaussian-splatting` (or in `REAP/src/meta_config.py`).

## 2. Scene Directory Layout

Download the scene assets from [ParkingWorld Release v1.0.0](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0) and extract them under `<REPO_ROOT>/scene/`:

```bash
mkdir -p scene
unzip xingzhenglou_3dgs.zip -d scene/
unzip huanjingxi_u_3dgs.zip -d scene/
unzip sim_toolkit_maps.zip -d scene/
```

Expected directory structure:

```text
scene/
├── xingzhenglou/
│   ├── ret_3dgs_original/
│   │   ├── cameras.json
│   │   ├── cfg_args
│   │   └── point_cloud/iteration_30000/{point_cloud.ply, environment.ply}
│   └── sim_toolkit/
│       ├── elevation_map.png, elevation_map_info.yaml
│       ├── esdf.png, occupancy_map.png, occupancy_map_pro.png
│       ├── projected_image.png, projected_image.yaml
│       ├── label_output.json, raw_world2world_transform.json
└── huanjingxi_u/
    ├── ret_3dgs_original/
    │   └── ...
    └── sim_toolkit/
        └── ...
```

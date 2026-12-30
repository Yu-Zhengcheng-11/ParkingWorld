# ParkingWorld: End-to-End Autonomous Parking Reinforcement Learning from Corrective Experience in 3DGS Simulation

<p align="center">
  <a href="https://yu-zhengcheng-11.github.io/ParkingWorld/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="assets/paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red" alt="Paper PDF"></a>
  <a href="https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-green" alt="Release v1.0.0"></a>
</p>

This repository contains the official public release for **ParkingWorld** (IEEE RA-L 2026).

<p align="center">
  <img src="assets/system_overview.png" alt="ParkingWorld System Overview" width="100%">
  <br>
  <em>Overview of ParkingWorld: photorealistic 3DGS simulation, human-in-the-loop corrective experience, and end-to-end RL deployment.</em>
</p>

## Repository Structure

```text
ParkingWorld/
├── index.html, styles.css, script.js, assets/   # Project webpage (GitHub Pages)
├── REAP/                                        # End-to-end RL / HITL training, evaluation & inference code
│   ├── src/simulator/                           # Public 3DGS simulator interface & camera calibration files
│   └── src/train/                               # RL & Human-in-the-Loop (HITL) training + Web Dashboard
└── catkin_parking_control_ws/                   # ROS (Noetic) control & real-vehicle deployment workspace
```

## Framework Architecture

<p align="center">
  <img src="assets/system_detail.png" alt="ParkingWorld End-to-End RL Architecture" width="100%">
  <br>
  <em>End-to-end autonomous parking architecture with BEV perception, target representation, and corrective RL refinement.</em>
</p>

## 3DGS Simulator, Scenes & Pretrained Weights

- **Precompiled 3DGS Simulator (`REAP/src/simulator/`)**: Core simulator modules are distributed as precompiled **Linux `x86_64` / Python 3.8** `.so` binaries together with the public interface stub (`sim_toolkit_main.pyi`) and camera calibration files (`render_gs/camera_para_*.json`). See [REAP/src/simulator/README.md](REAP/src/simulator/README.md) for runtime requirements.
- **Pretrained Checkpoint** ([Download from Release v1.0.0](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0)):
  - `SAC.pt` — Corrective-RL trained end-to-end parking policy. Place under `<REPO_ROOT>/pretrained_model/e2e/SAC.pt`.
- **3DGS Scenes & Simulator Maps** ([Download from Release v1.0.0](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0)):
  - `xingzhenglou_3dgs.zip` + `huanjingxi_u_3dgs.zip` + `sim_toolkit_maps.zip` -> extract all three into `<REPO_ROOT>/scene/`.

<p align="center">
  <img src="assets/3dgs_simulator.png" alt="Interactive 3DGS Autonomous Parking Simulator" width="100%">
  <br>
  <em>Interactive 3DGS parking simulator with surround-view rendering, vehicle dynamics, collision checking, rollback recording, and HITL training.</em>
</p>

## Quick Start

1. **Install Conda Env & Extensions**:
   - Create a **Python 3.8** Conda environment from [REAP/environment_py38.yml](REAP/environment_py38.yml), install [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) CUDA submodules (`diff-gaussian-rasterization`, `simple-knn`, `fused-ssim`), and build `REAP/ext` (`cd REAP/ext && pip install -e .`).
   - Install **ROS Noetic** (`python3-rospy`) and start `roscore` in a separate terminal.
2. **Download Release Assets** ([v1.0.0](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0)):
   ```bash
   mkdir -p scene pretrained_model/e2e
   mv SAC.pt pretrained_model/e2e/
   unzip xingzhenglou_3dgs.zip -d scene/
   unzip huanjingxi_u_3dgs.zip -d scene/
   unzip sim_toolkit_maps.zip -d scene/
   ```
3. **Set 3DGS Path**:
   ```bash
   export GAUSSIAN_PROJECT_DIR=/path/to/gaussian-splatting
   ```
   (`REAP/src/meta_config.py` automatically resolves `scene/`, `pretrained_model/`, and `replay_memory/` relative to the repository root.)
4. **ROS Control Workspace** (for real-vehicle deployment):
   ```bash
   cd catkin_parking_control_ws
   catkin_make
   source devel/setup.bash
   ```

## Human-in-the-Loop (HITL) & Corrective Experience Interaction

The full HITL / Corrective-RL training loop and interactive web dashboard are implemented under `REAP/src/train/` (`train_hitl.py`, `collect_hitl_demo.py`, `hitl_scheduler.py`, `hitl_slot_picker.py`, `hitl_visualizer.py`, and `hitl_dashboard/`).

> **Note:** Ensure `roscore` is running and `GAUSSIAN_PROJECT_DIR` points to your local `gaussian-splatting` clone (Linux `x86_64` + Python `3.8`).

### 1. (Optional) Collect Initial Human Demonstrations

Collect successful human parking trajectories into the Human Buffer (`human_buffer_path/human/`):

```bash
cd REAP
python -m src.train.collect_hitl_demo --num_success 5
```

- Drive with `W` / `S` (forward / backward) and `A` / `D` (steer left / right).
- Successful episodes (`ARRIVED`) are saved automatically; failed episodes are discarded unless `--save_failed` is passed.

### 2. Launch HITL / Corrective-RL Training & Web Dashboard

Configure `REAP/src/config/configs_hitl.py` (checkpoint path, scene list, buffer paths), then run:

```bash
cd REAP
python -m src.train.train_hitl
```

Optional CLI flags:
- `--skip_slot_picker`: Skip browser-based BEV slot selection and sample slots randomly.
- `--selected_slot_num N`: Randomly sample `N` target slots across loaded scenes (used with `--skip_slot_picker`).
- `--demo_file /path/to/human_demos.pkl`: Import legacy pickle demonstrations into the Human Buffer.

### 3. Interactive Controls & Web Dashboard (`http://127.0.0.1:8765`)

After launching `train_hitl`, open **`http://127.0.0.1:8765`** in your browser:

1. **Pre-Training Slot Picker**:
   - Click parking slots on the semantic BEV map to toggle trainable (green) vs. excluded (red) slots across scenes.
   - Press **`Enter`** to confirm your selection and start training.
2. **Online Human Intervention (Keyboard)**:
   - The RL policy controls the vehicle by default.
   - **Double-press `P`** (within ~1.5s) to toggle between **RL** mode and **HUMAN** takeover mode.
   - In **HUMAN** mode, drive smoothly using **`W`** (forward), **`S`** (backward), **`A`** (steer left), **`D`** (steer right). Holding keys smoothly ramps speed/steer; releasing decays back to zero.
   - You can also adjust real-time speed/steering caps (`Spe Lim` / `Ste Lim`) from the dashboard sliders in HUMAN mode.
3. **Corrective Experience ("Error-Book" Rollback & Correction)**:
   - When the RL policy fails (collision / timeout / out-of-bounds), the dashboard's **Correction** panel activates via `/ws/correction`.
   - Choose **Record** (`r`) to roll back to the checkpoint and demonstrate the corrective trajectory (stored as paired failed-RL / successful-human experience), or **Discard** (`d`) to skip and proceed to the next episode.
   - During an active correction, `P P` toggle is locked until the correction completes.
4. **Live Telemetry**:
   - The dashboard streams real-time BEV frames (`/ws/bev`), buffer sizes (RL / Human / Correction buffers), episode reward & success rate curves, intervention ratio, and per-slot status (`/ws/status`).

### 4. Policy Evaluation & Results

```bash
cd REAP
python src/train/evaluate_model.py --num_episodes 200
```

<p align="center">
  <img src="assets/parking_trajectory_visualization.png" alt="Parking Trajectory Visualization" width="100%">
  <br>
  <em>Parking trajectory visualizations across reconstructed 3DGS parking scenes.</em>
</p>

## Real-Vehicle Deployment (`catkin_parking_control_ws`)

<p align="center">
  <img src="assets/real_car_control.png" alt="Real-Vehicle Deployment Framework" width="100%">
  <br>
  <em>Real-vehicle deployment pipeline connecting the end-to-end parking policy with the ROS low-level control workspace.</em>
</p>

## Citation

```bibtex
@article{parkingworld2026,
  title   = {ParkingWorld: End-to-End Autonomous Parking Reinforcement Learning from Corrective Experience in 3DGS Simulation},
  author  = {Yu, Zhengcheng and Li, Changze and Liu, Haoran and Qin, Tong},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026}
}
```

# ParkingWorld: End-to-End Autonomous Parking Reinforcement Learning from Corrective Experience in 3DGS Simulation

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://yu-zhengcheng-11.github.io/ParkingWorld/)
[![Release](https://img.shields.io/badge/Release-v1.0.0-green)](https://github.com/Yu-Zhengcheng-11/ParkingWorld/releases/tag/v1.0.0)

This repository contains the official public release for **ParkingWorld** (IEEE RA-L 2026).

## Repository Structure

```text
ParkingWorld/
├── index.html, styles.css, script.js, assets/   # Project webpage (GitHub Pages)
├── REAP/                                        # End-to-end RL / HITL training, evaluation & inference code
│   ├── src/simulator/                           # Public 3DGS simulator interface & camera calibration files
│   └── src/train/                               # RL & Human-in-the-Loop (HITL) training + Web Dashboard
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

1. **Configure Paths**: Copy `REAP/src/meta_config_template.py` to `REAP/src/meta_config.py` and configure local paths (or set `PARKING_PARENT_DIR`, `PARKING_REPLAY_MEMORY_PATH`, `GAUSSIAN_PROJECT_DIR`).
2. **RL / HITL Environment Setup**: Follow [REAP/readme.md](REAP/readme.md) to create the conda environment and build `REAP/ext`.
3. **ROS Control Workspace**:
   ```bash
   cd catkin_parking_control_ws
   catkin_make
   source devel/setup.bash
   ```

## Human-in-the-Loop (HITL) & Corrective Experience Interaction

The full HITL / Corrective-RL training loop and interactive web dashboard are implemented under `REAP/src/train/` (`train_hitl.py`, `collect_hitl_demo.py`, `hitl_scheduler.py`, `hitl_slot_picker.py`, `hitl_visualizer.py`, and `hitl_dashboard/`).

> **Note:** Running live simulation requires connecting a concrete backend implementing `REAP/src/simulator/sim_toolkit_main.py` (`SimToolkit`).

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

### 4. Policy Evaluation

```bash
cd REAP
python src/train/evaluate_model.py \
  --checkpoint /path/to/ParkingWorld/pretrained_model/e2e/SAC.pt \
  --num_episodes 200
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
